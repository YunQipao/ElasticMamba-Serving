"""Compare the physical Residual and calibrated Head width controls with Packed Full."""
import argparse
import json
import sys
from pathlib import Path

import torch

from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import benchmark, build_native, compare_values, hash_file, request
from .phase2_benchmark import state_gate
from .phase2_state import emit, prepare
from .phase4_residual import slice_residual
from .reference import Layout, Order


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "head-plan", "packed-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer

    base, shape = prepare(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    emit(args.output, "metadata", {
        "weights": hash_file(args.model / "pytorch_model.bin"),
        "basis": hash_file(args.basis), "head_plan": hash_file(args.head_plan),
        "packed_source": hash_file(args.packed_source / "phase3b0r_packed.py"),
        "scope": "fixed width discovery shapes, no formal quality claim",
    })
    prefill = 128
    probe = torch.arange(17, device="cuda")[None]
    ids = torch.arange(256, device="cuda")[None]
    order = torch.load(args.basis, weights_only=True, map_location="cuda")["magnitude"][:704]
    width = base.backbone.embedding.weight.shape[1]
    residual = slice_residual(base, torch.eye(width, device="cuda")[:, order],
                              tied=True, diagonal=True)
    plan = json.loads(args.head_plan.read_text())
    layouts = [Layout(h, shape.head_dim, 1, shape.state_dim) for h in plan["heads"]]
    state = (tuple(range(shape.state_dim)),)
    orders = [Order(tuple(tuple(x) for x in row), state) for row in plan["orders"]]
    narrow = build_native(base, shape, layouts, orders)
    for name, native in (("Full", base), ("Magnitude704", residual), ("GradientAnchor20", narrow)):
        model = packed_variant(native, PackedMixer)
        native_gate = state_gate(native, probe, 12)
        packed_gate = compare_values(request(model, probe, 12), request(native, probe, 12))
        cases = {}
        if native_gate["pass"] and packed_gate["pass"]:
            for batch in (1, 16):
                cases[str(batch)] = benchmark(model, ids.expand(batch, -1).contiguous(), prefill, 3)
        emit(args.output, name, {"native_gate": native_gate, "packed_gate": packed_gate,
                                "packed_weight_bytes": packed_bytes(model), "cases": cases})
        del model


if __name__ == "__main__":
    main()
