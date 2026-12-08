"""Discovery language and recall, with independent gradient calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from .cuda_screen import build_native, cache_for, hash_file
from .inherited.scan_precision import enable
from .pilot_data import language_inputs, memory_inputs, tokenizer_from
from .planning import allocate
from .reference import Layout, Order


def score_from_grads(model, shape):
    shape_width = shape.width
    offset = 2*shape_width + 2*shape.state_dim
    rows = []
    for block in model.backbone.layers:
        m = block.mixer
        in_score = (m.in_proj.weight * m.in_proj.weight.grad).abs().sum(1)
        out_score = (m.out_proj.weight * m.out_proj.weight.grad).abs().sum(0)
        total = (in_score[:shape_width] + in_score[shape_width:2*shape_width] + out_score)
        head_score = total.reshape(shape.heads, shape.head_dim).sum(1) + in_score[offset:]
        for key in ("A_log", "D", "dt_bias"):
            p = getattr(m, key)
            if p.grad is not None:
                head_score = head_score + (p * p.grad).abs()
        rows.append(head_score.detach().cpu().numpy())
    result = np.stack(rows)
    if not np.isfinite(result).all() or not np.all(result.sum(1) > 0):
        raise ValueError("non-finite or zero calibration score")
    return result


def calibrate(model, shape, language, memory):
    model.zero_grad(set_to_none=True)
    for _, sample in language:
        x = sample.cuda()[None]
        logits = model(x, num_last_tokens=0).logits
        F.cross_entropy(logits[0, :-1], x[0, 1:]).div(len(language)).backward()
    lm = score_from_grads(model, shape)
    model.zero_grad(set_to_none=True)
    if not memory:
        return lm, None
    for _, prompt, choices, correct in memory:
        logits = model(prompt.cuda()[None], num_last_tokens=1).logits[0, 0]
        F.cross_entropy(logits[choices][None], torch.tensor([correct], device="cuda")).div(len(memory)).backward()
    recall = score_from_grads(model, shape)
    model.zero_grad(set_to_none=True)
    normalized = lm / lm.sum(1, keepdims=True) + recall / recall.sum(1, keepdims=True)
    return lm, normalized


@torch.inference_mode()
def evaluate(model, language, memory, *, native_prefill=False):
    def logits(token_ids, limit=0):
        cache = cache_for(model, len(token_ids), token_ids.shape[1]) if native_prefill else None
        return model(token_ids, inference_params=cache, num_last_tokens=limit).logits

    language_out = []
    for key, sample in language:
        x = sample.cuda()[None]
        prediction = logits(x)[0, :-1]
        nll = F.cross_entropy(prediction, x[0, 1:], reduction="sum").item()
        language_out.append({"id": key, "sum_nll": nll, "tokens": sample.numel()-1})
    memory_out = []
    for key, prompt, choice, correct in memory:
        prediction = logits(prompt.cuda()[None], 1)[0, 0, choice]
        memory_out.append({"id": key, "nll": -F.log_softmax(prediction, dim=0)[correct].item(),
                           "correct": bool(prediction.argmax().item() == correct), "prompt_tokens": prompt.numel()})
    return {"language": language_out, "memory": memory_out}


def order_plans(source, lm, joint, seed, budgets, methods):
    layers = len(lm)
    floor = max(1, min(budgets)-2)
    coordinates = (tuple(range(source.state_dim)),)
    for width in budgets:
        for name in methods:
            score = joint if name == "JointAnchor" else lm
            # Reset by method seed so all budgets take prefixes of the same order.
            if name.startswith("Random"):
                rng = np.random.default_rng(seed + int(name[-1]))
                ranking = np.stack([rng.permutation(source.heads) for _ in lm])
            else:
                ranking = np.argsort(-score, axis=1, kind="stable")
            heads = (width,) * layers
            anchors = ()
            if name.endswith("Anchor"):
                layer_importance = lm.sum(1)
                anchors = tuple(int(j) for j in np.argsort(-layer_importance, kind="stable")[:max(1, layers//8)])
                priorities = np.take_along_axis(score, ranking, axis=1)
                heads = allocate(priorities, width * layers, anchors, minimum=floor)
            yield f"{name}-{width}", [Layout(h, source.head_dim, 1, source.state_dim) for h in heads], [
                Order((tuple(row),), coordinates) for row in ranking], anchors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--books", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7895)
    ap.add_argument("--head-budget", type=int, nargs="+")
    methods = ("Random0", "Random1", "Random2", "Gradient", "GradientAnchor", "JointAnchor")
    ap.add_argument("--methods", choices=methods, nargs="+", default=methods)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    tok = tokenizer_from(args.tokenizer)
    cal, sha_c = language_inputs(args.books, tok, "calibration", 2, 128)
    discover, sha_d = language_inputs(args.books, tok, "discovery", 8, 128)
    cal_memory = list(memory_inputs(tok, "calibration", 8)) if "JointAnchor" in args.methods else []
    discover_memory = list(memory_inputs(tok, "discovery", 32))
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    mixer = base.backbone.layers[0].mixer
    source = Layout(mixer.nheads, mixer.headdim, mixer.ngroups, mixer.d_state)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps({
        "model": args.model.name, "weights_sha256": hash_file(args.model / "pytorch_model.bin"),
        "book_sha256": sha_c | sha_d, "tokenizer_sha256": hash_file(args.tokenizer),
        "memory_count_per_kind": 32, "seed": args.seed, "validation_role": "discovery",
    }, indent=2))
    result = evaluate(base, discover, discover_memory, native_prefill=True)
    (args.output / "Native.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Native discovery evaluation done", flush=True)
    lm, joint = calibrate(base, source, cal, cal_memory)
    checkpoint = {"language_scores": lm.tolist(), "joint_scores": joint.tolist() if joint is not None else None}
    (args.output / "calibration-scores.json").write_text(json.dumps(checkpoint, indent=2, allow_nan=False))
    print("Gradient calibration scores sealed", flush=True)
    budgets = args.head_budget or [round(source.heads*.9), round(source.heads*.83)]
    for name, shapes, orders, anchors in order_plans(source, lm, joint, args.seed, budgets, args.methods):
        print(name, flush=True)
        tier = build_native(base, source, shapes, orders)
        row = evaluate(tier, discover, discover_memory, native_prefill=True)
        row.update({"heads": [shape.heads for shape in shapes], "anchors": anchors,
                    "orders": [[list(map(int, group)) for group in order.heads] for order in orders]})
        (args.output / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        del tier


if __name__ == "__main__":
    main()
