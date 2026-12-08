"""Measure cold tier construction and hot fixed-request switching."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from .checkpoint_gate import passes
from .cuda_screen import build_native, cache_for, hash_file, logits_metrics
from .cuda_shared import build_shared, unique_weight_bytes
from .inherited.scan_precision import enable
from .reference import Layout, Order


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    head = base.backbone.layers[0].mixer.nheads
    layout = Layout(head, base.backbone.layers[0].mixer.headdim, 1, 128)
    gen = np.random.default_rng(20261208)
    orders = [Order((tuple(gen.permutation(head)),), (tuple(range(128)),)) for _ in base.backbone.layers]
    ids = torch.from_numpy(gen.integers(0, base.backbone.embedding.num_embeddings, size=(2, 128))).cuda()
    shapes = {"Compute90": Layout(round(head*.90), layout.head_dim, 1, 128),
              "Compute83": Layout(round(head*.83), layout.head_dim, 1, 128)}

    def timestamp():
        torch.cuda.synchronize()
        return time.perf_counter()

    def first_output(model, tokens):
        request = cache_for(model, len(tokens), tokens.shape[1])
        return model(tokens, inference_params=request, num_last_tokens=1).logits

    full = build_native(base, layout, layout, orders)
    physical = {key: build_native(base, layout, target, orders) for key, target in shapes.items()}
    shared = {key: build_shared(full, layout, target) for key, target in shapes.items()}
    short = ids[:, :8].contiguous()
    gates = {key: logits_metrics(first_output(model, short), first_output(physical[key], short))
             for key, model in shared.items()}
    result = {"model": args.model.name, "weights_sha256": hash_file(args.model / "pytorch_model.bin"),
              "gates": gates, "batch": 2, "prefill": 128,
              "independent_two_weights_bytes": unique_weight_bytes(*physical.values()),
              "native_plus_two_weights_bytes": unique_weight_bytes(base, *physical.values()),
              "one_full_plus_shared_tiers_bytes": unique_weight_bytes(full, *shared.values()),
              "cold": {}, "hot": {}}

    # Compare a repeated same-tier request to alternating requests. Each starts
    # with an independently allocated zero cache; no prior recurrent state is read.
    if all(map(passes, gates.values())):
        for key in shapes:
            cold = []
            for _ in range(3):
                start = timestamp()
                prepared = build_shared(full, layout, shapes[key])
                built = timestamp()
                first_output(prepared, ids)
                end = timestamp()
                cold.append({"materialize_ms": 1000*(built-start),
                             "materialize_to_first_logits_ms": 1000*(end-start)})
                del prepared
            result["cold"][key] = cold
        for name, tiers in (("independent", physical), ("shared", shared)):
            for key in shapes:
                first_output(tiers[key], ids)
            measurements = {"same": [], "alternating": []}
            for i in range(18):
                for policy, key in (("same", "Compute90"),
                                    ("alternating", "Compute90" if i%2 == 0 else "Compute83")):
                    start = timestamp()
                    selected = tiers[key]
                    picked = time.perf_counter()
                    first_output(selected, ids)
                    end = timestamp()
                    measurements[policy].append({"tier": key, "host_selection_us": 1e6*(picked-start),
                                                  "request_to_first_logits_ms": 1000*(end-start)})
            result["hot"][name] = measurements
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "switch.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Finished switching screen", flush=True)


if __name__ == "__main__":
    main()
