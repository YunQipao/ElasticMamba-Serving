"""Run the inherited PackedMixer as a fixed request-level control."""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from torch import nn

from .cuda_screen import (benchmark, build_native, compare_values, hash_file, request,
                          shape_and_order)
from .inherited.scan_precision import enable
from .reference import Layout


class PackedLayer(nn.Module):
    def __init__(self, old_mixer, imported):
        super().__init__()
        self.layer_idx = old_mixer.layer_idx
        self.tier = imported(old_mixer, list(range(old_mixer.nheads)), False)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        prototype = self.tier.in_weight.new_empty(batch_size, 1, 1)
        return self.tier.allocate(prototype)

    def forward(self, hidden, inference_params=None, **kwargs):
        if inference_params is None:
            raise ValueError("packed comparison uses a fixed cache session")
        pair = inference_params.key_value_memory_dict[self.layer_idx]
        step = self.tier.step if inference_params.seqlen_offset else self.tier.prefill
        return step(hidden, *pair)


def packed_variant(native, installed):
    model = copy.deepcopy(native)
    for layer in model.backbone.layers:
        layer.mixer = PackedLayer(layer.mixer, installed)
    return model


def packed_bytes(model):
    buffers = [b for layer in model.backbone.layers for b in layer.mixer.tier.buffers()]
    result = {}
    for tensor in (*model.parameters(), *buffers):
        storage = tensor.untyped_storage()
        result[storage.data_ptr()] = storage.nbytes()
    return sum(result.values())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--reps", type=int, default=9)
    args = parser.parse_args()
    sys.path.insert(0, str(args.sources))
    from phase3b0r_packed import PackedMixer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    cfg = json.loads((args.model / "config.json").read_text())
    shape, orders, token_ids = shape_and_order(base.backbone.layers, args, cfg["vocab_size"])
    tokens = token_ids.cuda()
    args.output.mkdir(parents=True, exist_ok=False)
    third_party = {name: hash_file(args.sources / name) for name in (
        "phase3b0r_packed.py", "phase3b0_block.py", "phase3a_dynamic.py", "mamba2_permutation_utils.py")}
    meta = {"model": args.model.name, "batch": args.batch, "prefill": args.prefill, "decode": args.decode,
            "seed": args.seed, "source_sha256": third_party, "weights_sha256": hash_file(args.model / "pytorch_model.bin")}
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2))
    for label, heads in (("PackedFull", shape.heads), ("Packed75", round(shape.heads*.75))):
        native = base if heads == shape.heads else build_native(
            base, shape, Layout(heads, shape.head_dim, shape.groups, shape.state_dim), orders)
        model = packed_variant(native, PackedMixer)
        row = {"tier": label}
        a = request(model, tokens[:2, :13], 8)
        b = request(native, tokens[:2, :13], 8)
        row["gate"] = compare_values(a, b)
        del a, b
        if row["gate"]["pass"]:
            item = benchmark(model, tokens, args.prefill, args.reps)
            item["weight_bytes"] = packed_bytes(model)
            row["benchmark"] = item
        (args.output / f"{label}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        print(f"Finished {label}, pass={row['gate']['pass']}", flush=True)
        del model
        if native is not base:
            del native


if __name__ == "__main__":
    main()
