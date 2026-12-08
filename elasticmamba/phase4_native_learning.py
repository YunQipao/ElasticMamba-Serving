"""Fixed-native State student with output KD and optional post-Conv B/C supervision."""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from causal_conv1d import causal_conv1d_fn
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from .cuda_recovery import install as install_lora, iter_batches
from .cuda_screen import hash_file, logits_metrics
from .phase2_benchmark import state_gate
from .phase2_state import emit, prepare
from .phase3_profile import model_for
from .phase3_runtime import build_joint
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_screen import DISCOVERY, score
from .pilot_data import book_tokens, tokenizer_from


class TrainRows(nn.Module):
    def __init__(self, tensor, start, count):
        super().__init__()
        self.start = start
        self.stop = start + count
        self.rows = nn.Parameter(tensor[start:self.stop].detach().clone())

    def forward(self, original):
        return torch.cat((original[:self.start], self.rows, original[self.stop:]), dim=0)


def local_parameters(student):
    student.requires_grad_(False)
    params = []
    for block in student.backbone.layers:
        m = block.mixer
        for target, name, offset in ((m.in_proj, "weight", 2*m.d_ssm),
                                     (m.conv1d, "weight", m.d_ssm), (m.conv1d, "bias", m.d_ssm)):
            rows = TrainRows(getattr(target, name), offset, 2*m.d_state)
            parametrize.register_parametrization(target, name, rows)
            params.append(rows.rows)
    return params


def attach(model, features, *, teacher):
    hooks = []
    for i, block in enumerate(model.backbone.layers):
        mixer = block.mixer.mixer if teacher else block.mixer
        q = block.mixer.basis if teacher else None
        w, n = mixer.d_ssm, mixer.d_state

        def collect(module, inputs, raw, mixer=mixer, basis=q, width=w, rank=n, layer=i):
            projected = raw[..., 2*width:2*width+2*rank].transpose(1, 2).contiguous()
            weight = mixer.conv1d.weight[width:, 0].contiguous()
            bias = mixer.conv1d.bias[width:].contiguous()
            # Equivalent to these channel-wise Conv rows, including SiLU, before any teacher rotation.
            packed = causal_conv1d_fn(projected, weight, bias, activation=mixer.activation)
            packed = packed.transpose(1, 2).reshape(*raw.shape[:2], 2, rank)
            features[layer] = packed @ basis if basis is not None else packed

        hooks.append(mixer.in_proj.register_forward_hook(collect))
    return hooks


def merge(model):
    for module in model.modules():
        if parametrize.is_parametrized(module):
            for name in list(module.parametrizations.keys()):
                parametrize.remove_parametrizations(module, name, leave_parametrized=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "basis", "ghost", "tokenizer", "training-books", "discovery-books", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--rank", type=int, choices=(96,112), required=True)
    p.add_argument("--recipe", choices=("lora-kd", "bc-kd", "bc-feature-kd"), required=True)
    p.add_argument("--steps", type=int, default=512)
    args = p.parse_args()
    if args.steps % 128:
        raise ValueError("budget must include 128-step milestones")
    args.output.mkdir(parents=True, exist_ok=False)
    tok = tokenizer_from(args.tokenizer)
    train, train_hashes = book_tokens(args.training_books, tok, "train")
    docs, source = new_documents(tok,args.discovery_books,DISCOVERY,SEEDS["discovery"])
    pairs = list(memory_bank(tok, "discovery", 40))
    base, shape = prepare(args.model)
    qs = torch.load(args.basis, weights_only=True,map_location="cpu")["q_dt"]
    teacher = build_joint(base, qs, [args.rank]*len(qs)).requires_grad_(False)
    student = model_for(base, shape, qs, {}, args.ghost, None, f"Ghost{args.rank}")
    del base
    with torch.no_grad():
        emit(args.output, "initial", score(student, docs, pairs))
    torch.manual_seed(SEEDS["training"])
    params = install_lora(student) if args.recipe == "lora-kd" else local_parameters(student)
    opt = torch.optim.AdamW(params, lr=1e-4)
    teacher_features, student_features = {}, {}
    handles = []
    if args.recipe == "bc-feature-kd":
        handles = attach(teacher, teacher_features, teacher=True) + attach(student, student_features, teacher=False)
    emit(args.output, "metadata", {"rank": args.rank, "recipe": args.recipe, "train": train_hashes,
         "discovery": source, "weights": hash_file(args.model/"pytorch_model.bin"),
         "basis": hash_file(args.basis), "ghost": hash_file(args.ghost), "steps":args.steps,
         "active_parameter_bytes": sum(x.nbytes for x in params)})
    trained, teacher_seconds = 0., 0.
    batches = iter_batches(train, SEEDS["training"], 128, 4)
    try:
        for step, batch in enumerate(itertools.islice(batches,args.steps), 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            inputs, labels = batch[:, :-1], batch[:, 1:]
            with torch.no_grad():
                target = teacher(inputs).logits.log_softmax(-1)
            torch.cuda.synchronize()
            teacher_seconds += time.perf_counter() - start
            prediction = student(inputs).logits
            ce = F.cross_entropy(prediction.flatten(0,1),labels.reshape(-1))
            kd = F.kl_div(prediction.log_softmax(-1),target,reduction="sum",log_target=True)/labels.numel()
            loss = .75*ce + .25*kd
            if handles:
                loss = loss + .1 * torch.stack([
                    ((student_features[i]-value)**2).mean() / value.square().mean().clamp_min(1e-6)
                    for i,value in teacher_features.items()]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            student_features.clear()
            teacher_features.clear()
            torch.cuda.synchronize()
            trained += time.perf_counter() - start
            if step % 16 == 0 or step == 1:
                with (args.output/"curve.jsonl").open("a") as log:
                    print(json.dumps({"tokens":step*512,"loss":loss.item(),"norm":norm.item(),
                                      "train_s":trained,"teacher_s":teacher_seconds}),file=log)
            if step % 128 == 0:
                with torch.no_grad():
                    emit(args.output, f"at-{step*512}", score(student, docs, pairs))
    finally:
        for hook in handles:
            hook.remove()
    with torch.no_grad():
        ids = torch.arange(17, device="cuda")[None]
        expected = student(ids).logits
        merge(student)
        emit(args.output,"merged",{"merge":logits_metrics(student(ids).logits,expected),
             "implementation":state_gate(student,ids,12),"tokens":args.steps*512,
             "train_s":trained,"teacher_s":teacher_seconds,
             "deployed_weight_bytes":sum(p.nbytes for p in student.parameters())})
        torch.save(student.state_dict(),args.output/"private-trained.pt")


if __name__ == "__main__":
    main()
