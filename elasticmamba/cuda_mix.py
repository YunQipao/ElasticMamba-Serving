"""Ordinary next-token LoRA on language and separate synthetic memory data."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from .cuda_quality import evaluate
from .cuda_recovery import install, iter_batches
from .cuda_screen import build_native, hash_file
from .inherited.scan_precision import enable
from .pilot_data import book_tokens, language_inputs, memory_inputs, tokenizer_from
from .reference import Layout, Order


def memory_batches(tokenizer, seed, batch):
    rows = [torch.cat((x, x.new_tensor([choices[target]])))
            for _, x, choices, target in memory_inputs(tokenizer, "train", 512)]
    rng = np.random.default_rng(seed)
    while True:
        indices = rng.permutation(len(rows))
        for start in range(0, len(indices), batch):
            samples = [rows[i] for i in indices[start:start+batch]]
            inputs = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True, padding_value=0).cuda()
            labels = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True, padding_value=-100).cuda()
            yield inputs[:, :-1], labels[:, 1:]


def cap_labels(labels, budget):
    active = labels != -100
    excess = active.flatten().cumsum(0).reshape(labels.shape) > budget
    return labels.masked_fill(excess, -100)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--strategy", type=Path, required=True)
    p.add_argument("--mode", choices=["fixed-total", "fixed-language"], required=True)
    p.add_argument("--budget", type=int, default=262144)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=90113)
    args = p.parse_args()
    if args.budget < 512:
        raise ValueError("budget must allow a complete language batch")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    tok = tokenizer_from(args.tokenizer)
    corpus, training_hash = book_tokens(args.books, tok, "train")
    validation, validation_hash = language_inputs(args.books, tok, "discovery", 8, 128)
    recall = list(memory_inputs(tok, "discovery", 32))
    selected = json.loads(args.strategy.read_text())
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    original = base.backbone.layers[0].mixer
    source = Layout(original.nheads, original.headdim, original.ngroups, original.d_state)
    layouts = [Layout(h, source.head_dim, 1, source.state_dim) for h in selected["heads"]]
    orders = [Order(tuple(tuple(g) for g in row), (tuple(range(source.state_dim)),)) for row in selected["orders"]]
    model = build_native(base, source, layouts, orders)
    del base
    probe = validation[0][1][:16].cuda()[None]
    with torch.no_grad():
        original_logits = model(probe).logits
        adapters = install(model)
        torch.testing.assert_close(model(probe).logits, original_logits, rtol=0., atol=0.)
    del original_logits
    optimizer = torch.optim.AdamW(adapters, lr=1e-4)
    natural = iter_batches(corpus, args.seed, length=128, batch=4)
    synthetic = memory_batches(tok, args.seed, batch=4)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps({
        "model": args.model.name, "mode": args.mode, "budget": args.budget,
        "weights_sha256": hash_file(args.model / "pytorch_model.bin"), "strategy_sha256": hash_file(args.strategy),
        "tokenizer_sha256": hash_file(args.tokenizer), "train_book_sha256": training_hash,
        "discovery_book_sha256": validation_hash, "seed": args.seed, "rank": 8, "alpha": 16,
        "optimizer": "AdamW, lr=1e-4", "memory_mix": "one memory update per four language updates",
        "objective": "next-token CE over all nonpadding positions",
    }, indent=2))
    counts = {"language": 0, "memory": 0, "processed": 0}
    elapsed = 0.
    with (args.output / "learning-curve.jsonl").open("x") as stream:
        for step in itertools.count(1):
            scope = sum(counts[k] for k in ("language", "memory")) if args.mode == "fixed-total" else counts["language"]
            if scope == args.budget:
                break
            torch.cuda.synchronize()
            start = time.perf_counter()
            memory = step % 5 == 0
            if memory:
                inputs, labels = next(synthetic)
            else:
                ids = next(natural)
                inputs, labels = ids[:, :-1], ids[:, 1:]
            if args.mode == "fixed-total" or not memory:
                labels = cap_labels(labels, args.budget - scope)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs).logits
            loss = F.cross_entropy(prediction.flatten(0, 1), labels.reshape(-1), ignore_index=-100)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(adapters, 1., error_if_nonfinite=True)
            if step == 1 and grad.item() <= 0:
                raise ValueError("adapter gradients are zero")
            optimizer.step()
            counts["memory" if memory else "language"] += int((labels != -100).sum())
            counts["processed"] += inputs.numel()
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            if step == 1 or step % 32 == 0:
                stream.write(json.dumps({"step": step, **counts, "loss": loss.item(),
                                         "training_seconds": elapsed}, allow_nan=False) + "\n")
                stream.flush()
    result = evaluate(model, validation, recall, native_prefill=True)
    result.update({"token_counts": counts, "training_seconds": elapsed})
    (args.output / "validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    torch.save([param.detach().cpu() for param in adapters], args.output / "adapters.pt")
    print(json.dumps({"mode": args.mode, "token_counts": counts, "training_seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
