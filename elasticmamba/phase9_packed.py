"""Gate and time same-recipe native112 and adapted Full with the same Packed kernel."""
import argparse
import gc
import json
from pathlib import Path
import sys

import torch

from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import benchmark, build_native, compare_values, request
from .phase2_state import prepare
from .phase5_evaluation import emit
from .phase7_native_gate import compare_reference
from .phase7_native_language import sha256
from .phase9_native import Models
from .reference import Layout, Order


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "adapter", "quality", "packed-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ghost", type=Path)
    parser.add_argument("--layout", choices=("native112", "full-adapt"), required=True)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--seed", type=int, default=94091)
    args = parser.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer

    digest = sha256(args.adapter)
    signature = json.loads(args.quality.read_text())
    if signature["checkpoint_sha256"] != digest or signature["layout"] != args.layout:
        raise ValueError("quality and timing must use the same adapter and layout")
    base, source = prepare(args.model)
    models = Models(args.model, args.ghost, args.basis, "cuda")
    reference, _ = models.build(args.layout, train=True)
    values = torch.load(args.adapter, weights_only=True, map_location="cuda")
    if set(values) != set(dict(reference.named_parameters())):
        raise ValueError("adapter parameter keys do not match the layout")
    adapter_bytes = sum(value.nbytes for value in values.values())
    reference.load_state_dict(values, strict=False)
    for layer in reference.layers:
        layer.merge_bc()
    native = base
    if args.layout == "native112":
        target = Layout(source.heads, source.head_dim, source.groups, 112)
        original_order = Order((tuple(range(source.heads)),), (tuple(range(source.state_dim)),))
        native = build_native(base, source, target, [original_order] * len(reference.layers))
    for target, source_layer in zip(native.backbone.layers, reference.layers):
        target.mixer.in_proj.weight.copy_(source_layer.w_in)
        target.mixer.conv1d.weight.copy_(source_layer.w_conv)
        target.mixer.conv1d.bias.copy_(source_layer.conv_bias)

    packed = packed_variant(native, PackedMixer)
    generator = torch.Generator().manual_seed(args.seed)
    sample = torch.randint(1009, (2, 37), generator=generator).cuda()
    gates = []
    for length, split in ((17, 12), (37, 29)):
        ids = sample[:, :length]
        gates.append({"length": length, "split": split,
                      "native_reference": compare_reference(native, reference, ids, split),
                      "packed_native": compare_values(request(packed, ids, split), request(native, ids, split))})
    row = {"precision": "FP32", "layout": args.layout, "checkpoint_sha256": digest,
           "passed": all(g["native_reference"]["pass"] and g["packed_native"]["pass"] for g in gates),
           "gates": gates, "adapter_bytes_before_merge": adapter_bytes, "retained_adapter_bytes": 0,
           "packed_weight_bytes": packed_bytes(packed)}
    emit(args.output, row)
    if args.batch and row["passed"]:
        del models, base, native, reference, values
        gc.collect()
        torch.cuda.empty_cache()
        tokens = torch.randint(packed.config.vocab_size, (args.batch, 256), generator=generator).cuda()
        row["batch"] = args.batch
        row["prefill_tokens"] = row["decode_tokens"] = 128
        row["benchmark"] = benchmark(packed, tokens, 128, 3)
        emit(args.output, row)


if __name__ == "__main__":
    main()
