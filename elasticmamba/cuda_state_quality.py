"""Independent discovery screening of inherited Mamba2 State baselines."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from torch import nn

from .checkpoint_gate import passes
from .cuda_quality import evaluate
from .cuda_screen import build_native, hash_file, logits_metrics
from .inherited.scan_precision import enable
from .pilot_data import language_inputs, memory_inputs, tokenizer_from
from .planning import allocate
from .reference import Layout, Order


class SubspacePrefill(nn.Module):
    """Project B and C after Conv. SSM scan receives the actual reduced rank."""

    def __init__(self, mixer, q):
        super().__init__()
        self.mixer = mixer
        self.register_buffer("basis", q.contiguous())

    def forward(self, x, inference_params=None, **kwargs):
        if inference_params is not None:
            raise ValueError("the discovery mixer supports empty-state prefill only")
        m = self.mixer
        w, n = m.d_ssm, m.d_state
        gate, conv, dt = m.in_proj(x).split([w, w + 2*n, m.nheads], dim=-1)
        conv = causal_conv1d_fn(conv.transpose(1, 2), m.conv1d.weight[:, 0],
                                m.conv1d.bias, activation=m.activation).transpose(1, 2)
        stream, b, c = conv.split([w, n, n], -1)
        stream = stream.reshape(*x.shape[:2], m.nheads, m.headdim).contiguous()
        b = (b @ self.basis).unsqueeze(-2).contiguous()
        c = (c @ self.basis).unsqueeze(-2).contiguous()
        y = mamba_chunk_scan_combined(stream, dt.contiguous(), -m.A_log.float().exp(),
                                      b, c, chunk_size=m.chunk_size, D=m.D,
                                      dt_bias=m.dt_bias, dt_softplus=True)
        return m.out_proj(m.norm(y.flatten(-2), gate))


def wrap_subspaces(model, bases, ranks):
    result = copy.deepcopy(model)
    for block, q, rank in zip(result.backbone.layers, bases, ranks):
        block.mixer = SubspacePrefill(block.mixer, q[:, :rank].cuda())
    return result


def ordered_coordinates(mapping, size):
    by_rank = [(int(key), row["coordinates"]) for key, row in mapping.items()]
    layers = len(by_rank[0][1])
    orders = []
    for layer in range(layers):
        ordered, kept = [], set()
        for rank, rows in sorted(by_rank):
            current = set(rows[layer])
            if len(current) != rank or not kept.issubset(current) or not current.issubset(range(size)):
                raise ValueError("inherited GHOST2 coordinate ranks are not nested")
            ordered.extend(sorted(current - kept))
            kept = current
        ordered.extend(sorted(set(range(size)) - kept))
        orders.append(tuple(ordered))
    return orders


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--ghost", type=Path, required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--protected", type=Path, required=True)
    p.add_argument("--compute-plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    tok = tokenizer_from(args.tokenizer)
    docs, shas = language_inputs(args.books, tok, "discovery", 8, 128)
    memory = list(memory_inputs(tok, "discovery", 32))
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    m = base.backbone.layers[0].mixer
    source = Layout(m.nheads, m.headdim, m.ngroups, m.d_state)
    count = len(base.backbone.layers)
    ghost = ordered_coordinates(json.loads(args.ghost.read_text()), source.state_dim)
    if len(ghost) != count:
        raise ValueError("state mapping model mismatch")
    inherited = torch.load(args.basis, map_location="cpu", weights_only=True)
    bases = [q.float() for q in inherited["q_dt"]]
    protected = json.loads(args.protected.read_text())["protected_layers"]
    spectra = [np.asarray(s)**2 for s in inherited["singular_values_dt"]]
    allocated = allocate(spectra, count*112, anchors=protected, minimum=2)
    compute = json.loads(args.compute_plan.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"book_sha256": shas, "weights_sha256": hash_file(args.model / "pytorch_model.bin"),
                "ghost_sha256": hash_file(args.ghost), "basis_sha256": hash_file(args.basis),
                "protection_sha256": hash_file(args.protected), "compute_plan_sha256": hash_file(args.compute_plan),
                "protected_layers": protected, "scope": "empty-state FP32 prefill quality discovery"}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    fixed = [
        ("Ghost112", [source.heads]*count, 112, [tuple(range(source.heads))]*count),
        ("Ghost96", [source.heads]*count, 96, [tuple(range(source.heads))]*count),
        ("BalancedGhost112", compute["heads"], 112, [tuple(row[0]) for row in compute["orders"]]),
    ]
    for name, heads, rank, group_orders in fixed:
        orders = [Order((h,), (c,)) for h, c in zip(group_orders, ghost)]
        model = build_native(base, source, [Layout(h, source.head_dim, 1, rank) for h in heads], orders)
        row = evaluate(model, docs, memory)
        row.update({"heads": heads, "ranks": [rank]*count})
        (args.output / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        del model
        print(f"Completed {name}", flush=True)

    args_gate = docs[0][1][:16].cuda()[None]
    full_rotation = wrap_subspaces(base, bases, [source.state_dim]*count)
    gate = logits_metrics(full_rotation(args_gate).logits, base(args_gate).logits)
    (args.output / "gate.json").write_text(json.dumps(gate, indent=2, allow_nan=False))
    del full_rotation
    if not passes(gate):
        raise ValueError("full-rank basis failed FP32 numerical gate")
    for name, ranks in (("BASS112", [112]*count), ("BASS96", [96]*count), ("SPARProtected112", allocated)):
        model = wrap_subspaces(base, bases, ranks)
        out = evaluate(model, docs, memory)
        out["ranks"] = ranks
        (args.output / f"{name}.json").write_text(json.dumps(out, indent=2, allow_nan=False))
        del model
        print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
