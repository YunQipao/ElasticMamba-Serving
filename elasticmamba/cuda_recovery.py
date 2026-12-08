"""Fixed-tier FP32 projection LoRA for budgeted discovery recovery."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from torch import nn
from torch.nn.utils import parametrize

from .cuda_quality import evaluate
from .cuda_screen import build_native, hash_file
from .inherited.scan_precision import enable
from .pilot_data import book_tokens, language_inputs, memory_inputs, tokenizer_from
from .reference import Layout, Order


class LoRA(nn.Module):
    def __init__(self, weight, rank=8, alpha=16):
        super().__init__()
        self.up = nn.Parameter(weight.new_zeros(weight.size(0), rank))
        self.down = nn.Parameter(weight.new_empty(rank, weight.size(1)))
        nn.init.kaiming_uniform_(self.down, a=5**.5)
        self.scale = alpha / rank

    def forward(self, weight):
        return weight + self.scale * (self.up @ self.down)


def install(model):
    model.requires_grad_(False)
    adapters = []
    for block in model.backbone.layers:
        for linear in (block.mixer.in_proj, block.mixer.out_proj):
            adapter = LoRA(linear.weight)
            parametrize.register_parametrization(linear, "weight", adapter)
            adapters.extend(adapter.parameters())
    return adapters


def iter_batches(corpus, seed, length, batch):
    rng = np.random.default_rng(seed)
    chunks = [(book, off) for book, seq in corpus.items() for off in range(0, len(seq) - length, length)]
    while True:
        order = rng.permutation(len(chunks))
        for i in range(0, len(order) - batch + 1, batch):
            x = [corpus[b][s:s+length+1] for b, s in (chunks[j] for j in order[i:i+batch])]
            yield torch.as_tensor(np.stack(x), device="cuda")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--strategy", type=Path)
    p.add_argument("--mode", required=True, choices=["lm", "kd", "staged"])
    p.add_argument("--checkpoints", nargs="+", type=int, default=[262144])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage-tokens", type=int, default=524288,
                   help="pure KD budget before alternating four KD and one recall update")
    p.add_argument("--holdout-books", type=Path)
    p.add_argument("--holdout-index", type=Path)
    p.add_argument("--seed", type=int, default=90113)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--length", type=int, default=256)
    args = p.parse_args()
    if bool(args.holdout_books) != bool(args.holdout_index):
        raise ValueError("both holdout paths are required together")
    update_tokens = args.batch * args.length
    if args.checkpoints != sorted(set(args.checkpoints)) or any(n <= 0 or n % update_tokens for n in args.checkpoints):
        raise ValueError("checkpoints must be increasing multiples of the tokens per update")
    if args.mode != "lm" and args.strategy is None:
        raise ValueError("KD requires a student strategy")
    if args.mode == "staged" and (args.stage_tokens <= 0 or args.stage_tokens % update_tokens
                                  or args.stage_tokens >= args.checkpoints[-1]):
        raise ValueError("staged recovery requires a checkpoint budget after the initial KD stage")
    from .cuda_mix import cap_labels, memory_batches
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    tok = tokenizer_from(args.tokenizer)
    corpus, training_hashes = book_tokens(args.books, tok, "train")
    validation, validation_hashes = language_inputs(args.books, tok, "discovery", 8, 128)
    recall = list(memory_inputs(tok, "discovery", 32))
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    model = base
    if args.strategy is not None:
        chosen = json.loads(args.strategy.read_text())
        mixer = base.backbone.layers[0].mixer
        source = Layout(mixer.nheads, mixer.headdim, mixer.ngroups, mixer.d_state)
        layouts = [Layout(h, source.head_dim, 1, source.state_dim) for h in chosen["heads"]]
        orders = [Order(tuple(tuple(g) for g in row), (tuple(range(source.state_dim)),)) for row in chosen["orders"]]
        model = build_native(base, source, layouts, orders)
    teacher = base if args.mode != "lm" else None
    if base is not model and teacher is None:
        del base
    # No dropout: validate zero-delta installation on a short fixed input before adapting.
    x = validation[0][1][:16].cuda()[None]
    with torch.no_grad():
        expected = model(x).logits
        adapters = install(model)
        torch.testing.assert_close(model(x).logits, expected, rtol=0., atol=0.)
    del expected
    optimizer = torch.optim.AdamW(adapters, lr=1e-4)
    batches = iter_batches(corpus, args.seed, args.length, args.batch)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps({
        "model": args.model.name, "mode": args.mode, "seed": args.seed, "rank": 8, "alpha": 16,
        "stage_tokens": args.stage_tokens if args.mode == "staged" else None,
        "optimizer": "AdamW", "learning_rate": 1e-4, "batch": args.batch, "sequence": args.length,
        "tokens_per_update": update_tokens, "validation_role": "discovery",
        "train_book_sha256": training_hashes, "discovery_book_sha256": validation_hashes,
        "tokenizer_sha256": hash_file(args.tokenizer),
        "basis_strategy_sha256": hash_file(args.strategy) if args.strategy else None,
        "weights_sha256": hash_file(args.model / "pytorch_model.bin"),
        "adapter_bytes": sum(p.nbytes for p in adapters),
    }, indent=2))
    tokens = step = 0
    counts = {"language_tokens": 0, "memory_tokens": 0, "teacher_tokens": 0,
              "teacher_seconds": 0.}
    pending = iter(args.checkpoints)
    milestone = next(pending)
    if args.mode == "staged":
        recall_batches = memory_batches(tok, args.seed, args.batch)
    trained_seconds = 0.
    with (args.output / "learning-curve.jsonl").open("x") as log:
        while tokens < args.checkpoints[-1]:
            step += 1
            torch.cuda.synchronize()
            start = time.perf_counter()
            memory_update = args.mode == "staged" and tokens >= args.stage_tokens and step % 5 == 0
            if memory_update:
                inputs, labels = next(recall_batches)
                labels = cap_labels(labels, milestone - tokens)
                active_tokens = int((labels != -100).sum())
            else:
                ids = next(batches)
                inputs, labels = ids[:, :-1], ids[:, 1:]
                if tokens + update_tokens > milestone:
                    labels = cap_labels(labels, milestone - tokens)
                active_tokens = min(update_tokens, milestone - tokens)
            prediction = model(inputs).logits
            loss = F.cross_entropy(prediction.flatten(0, 1), labels.reshape(-1), ignore_index=-100)
            if teacher is not None and not memory_update:
                torch.cuda.synchronize()
                teacher_start = time.perf_counter()
                with torch.no_grad():
                    target = F.log_softmax(teacher(inputs).logits, dim=-1)
                torch.cuda.synchronize()
                counts["teacher_seconds"] += time.perf_counter() - teacher_start
                counts["teacher_tokens"] += inputs.numel()
                kd = F.kl_div(F.log_softmax(prediction, dim=-1), target, log_target=True,
                              reduction="none").sum(-1)
                loss = .75 * loss + .25 * (kd.masked_select(labels != -100).sum() / active_tokens)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(adapters, 1.0, error_if_nonfinite=True)
            if step == 1 and grad.item() <= 0:
                raise ValueError("adapter gradients are zero")
            optimizer.step()
            torch.cuda.synchronize()
            trained_seconds += time.perf_counter() - start
            tokens += active_tokens
            counts["memory_tokens" if memory_update else "language_tokens"] += active_tokens
            if step == 1 or step % 32 == 0 or tokens == milestone:
                log.write(json.dumps({"predicted_tokens": tokens, **counts, "loss": loss.item(), "grad_norm": grad.item(),
                                      "training_seconds": trained_seconds}, allow_nan=False) + "\n")
                log.flush()
            if tokens == milestone:
                value = evaluate(model, validation, recall)
                value.update({"predicted_tokens": tokens, "training_seconds": trained_seconds, **counts})
                milestone = next(pending, None)
                (args.output / f"validation-{tokens}.json").write_text(json.dumps(value, indent=2, allow_nan=False))
                torch.save([param.detach().cpu() for param in adapters], args.output / f"adapters-{tokens}.pt")
                print(f"Reached {tokens} predicted tokens after {trained_seconds:.2f} training seconds", flush=True)

    if args.holdout_books:
        from .phase2_state import documents, emit, evaluate as evaluate_holdout, recall as holdout_recall

        docs, provenance = documents(tok, args.holdout_books, args.holdout_index)
        held = evaluate_holdout(model, docs, list(holdout_recall(tok)), cached=True)
        held.update({"document_provenance": provenance, "tokens": tokens, "seed": args.seed,
                     "scope": "frozen evaluation bank, held out from plan selection and training"})
        emit(args.output, "holdout-final", held)


if __name__ == "__main__":
    main()
