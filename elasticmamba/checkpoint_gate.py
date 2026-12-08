"""Evaluate physical tiers against native-layout dense FP32 on public checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .language import LanguageModel, rms
from .reference import Layout, Order, Tier, Weights, build


def from_checkpoint(path, config):
    settings = config["ssm_cfg"]
    if (settings != {"layer": "Mamba2"} or not config["tie_embeddings"]
            or not config["rms_norm"] or config["attn_layer_idx"]):
        raise ValueError("expected a standard tied, pure Mamba2 checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    embedding = checkpoint["backbone.embedding.weight"].float()
    if not torch.equal(embedding, checkpoint["lm_head.weight"].float()):
        raise ValueError("expected tied embedding and readout")
    weights, prenorm = [], []
    for i in range(config["n_layer"]):
        base = f"backbone.layers.{i}."
        mixer = base + "mixer."

        def get(name):
            return checkpoint[mixer + name].float().numpy()

        weights.append(Weights(get("in_proj.weight"), get("conv1d.weight")[:, 0].copy(),
                               get("conv1d.bias"), get("A_log"), get("dt_bias"), get("D"),
                               get("norm.weight"), get("out_proj.weight")))
        prenorm.append(checkpoint[base + "norm.weight"].float())
    shape = Layout(config["d_model"] // 32, 64, 1, 128)
    return shape, weights, prenorm, embedding, checkpoint["backbone.norm_f.weight"].float()


def fp32_distance(a, b):
    delta = (a - b).double()
    norm = torch.linalg.vector_norm(b.double()).item()
    return {
        "max_abs": delta.abs().max().item(),
        "relative_l2": torch.linalg.vector_norm(delta).item() / (norm or 1.),
        "allclose": bool(torch.allclose(a, b, atol=.002, rtol=.0002)),
    }


def mixer_forward(x, w, shape, active_heads, active_coordinates):
    """Dense causal convolution and explicit scan. Masks are in native order."""
    heads, width, n = shape.heads, shape.width, shape.state_dim
    w = {name: torch.from_numpy(value) for name, value in vars(w).items() if isinstance(value, np.ndarray)}
    z, raw, step = F.linear(x, w["input_proj"]).split([width, width + 2*n, heads], -1)
    raw = raw.transpose(1, 2).contiguous()
    conv = F.conv1d(raw, w["conv"][:, None], w["conv_bias"],
                    padding=w["conv"].shape[-1] - 1, groups=raw.shape[1])
    stream, b, c = F.silu(conv[:, :, :x.shape[1]].transpose(1, 2)).split([width, n, n], -1)
    stream = stream.unflatten(-1, (heads, shape.head_dim))
    head_mask = torch.zeros(heads, 1)
    head_mask[active_heads] = 1
    state_mask = torch.zeros(n)
    state_mask[active_coordinates] = 1
    stream = stream * head_mask
    b = b * state_mask
    step = F.softplus(step + w["dt_bias"])
    decay = torch.exp(-step * w["log_a"].exp())
    state = x.new_zeros(x.shape[0], heads, shape.head_dim, n)
    y = []
    for t in range(x.shape[1]):
        state = state * decay[:, t, :, None, None]
        state = state + (step[:, t, :, None] * stream[:, t])[..., None] * b[:, t, None, None, :]
        readout = torch.einsum("bhpn,bn->bhp", state, c[:, t])
        y.append(readout + stream[:, t] * w["skip"][:, None])
    y = torch.stack(y, dim=1).flatten(-2) * F.silu(z)
    denom = y.square().sum(-1, keepdim=True) / (len(active_heads) * shape.head_dim)
    result = F.linear(y * torch.rsqrt(denom + 1e-5) * w["norm"], w["output_proj"])
    return result, F.pad(raw, (w["conv"].shape[-1] - raw.shape[-1], 0)), state


def bytes_of(weights, embedding, prenorm, final):
    scalar_bytes = sum(a.nbytes for w in weights for a in vars(w).values() if isinstance(a, np.ndarray))
    return scalar_bytes + sum(t.nbytes for t in [embedding, final, *prenorm])


def passes(metrics):
    return metrics["allclose"] and metrics["relative_l2"] <= 2e-5


@torch.inference_mode()
def compare(checkpoint, config, seed):
    source, weights, prenorm, embed, final = from_checkpoint(checkpoint, config)
    rng = np.random.default_rng(seed)
    orders = [Order((tuple(rng.permutation(source.heads)),), (tuple(rng.permutation(source.state_dim)),))
              for _ in weights]
    inputs = rng.integers(0, config["vocab_size"], size=(2, 13))
    candidates = (
        ("Full", source.heads, 128),
        ("Compute90", round(source.heads * .90), 128),
        ("Compute83", round(source.heads * .83), 128),
        ("Compute75", round(source.heads * .75), 128),
        ("Memory87", source.heads, 112),
        ("Memory75", source.heads, 96),
        ("Balanced", round(source.heads * .90), 112),
    )
    for name, heads, state_dim in candidates:
        shape = Layout(heads, source.head_dim, 1, state_dim)
        physical = [build(w, source, shape, order) for w, order in zip(weights, orders)]
        model = LanguageModel(tuple(Tier(shape, w) for w in physical), tuple(prenorm), embed, final)
        tokens = torch.from_numpy(inputs)
        request = model.start(len(inputs))
        pref = request.prefill(tokens[:, :8])
        prefix_caches = tuple((layer.cache.conv.copy(), layer.cache.ssm.copy()) for layer in request.layers)
        steps = torch.stack([request.decode(token) for token in tokens[:, 8:].T], dim=1)
        conv_bytes, ssm_bytes = request.cache_bytes()
        expected = embed[tokens]
        layers = []
        for i, (source_w, norm, order, layer) in enumerate(zip(weights, prenorm, orders, request.layers)):
            take_h, take_s = order.indices(source, shape)
            dense_input = rms(expected, norm)
            y, conv, ssm = mixer_forward(dense_input, source_w, source, take_h, take_s)
            _, pre_conv, pre_ssm = mixer_forward(dense_input[:, :8], source_w, source, take_h, take_s)
            expected = expected + y
            channels = (take_h[:, None] * source.head_dim + np.arange(source.head_dim)).ravel()
            conv_take = np.r_[channels, source.width + take_s, source.width + source.state_dim + take_s]
            layers.append({
                "layer": i,
                "prefill_conv": fp32_distance(torch.from_numpy(prefix_caches[i][0]), pre_conv[:, conv_take]),
                "prefill_ssm": fp32_distance(torch.from_numpy(prefix_caches[i][1]), pre_ssm[:, take_h][..., take_s]),
                "decode_conv": fp32_distance(torch.from_numpy(layer.cache.conv), conv[:, conv_take]),
                "decode_ssm": fp32_distance(torch.from_numpy(layer.cache.ssm), ssm[:, take_h][..., take_s]),
            })
        logical_logits = F.linear(rms(expected, final), embed)
        tier_logits = torch.cat((pref, steps), dim=1)
        prefill = fp32_distance(tier_logits[:, :8], logical_logits[:, :8])
        decode = fp32_distance(tier_logits[:, 8:], logical_logits[:, 8:])
        yield {
            "tier": name, "heads": heads, "state_dim": state_dim, "prefill_logits": prefill, "decode_logits": decode,
            "layers": layers, "weight_bytes": bytes_of(physical, embed, prenorm, final),
            "conv_bytes_batch_2": conv_bytes, "ssm_bytes_batch_2": ssm_bytes,
            "passed": all(map(passes, [prefill, decode] + [metric for layer in layers for key, metric in layer.items() if key != "layer"])),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text())
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    rows = list(compare(args.checkpoint, config, args.seed))
    record = {"revision": args.revision, "weights_sha256": digest.hexdigest(),
              "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
              "seed": args.seed, "numpy": np.__version__, "torch": str(torch.__version__),
              "architecture": config, "rows": rows}
    with args.output.open("x") as output:
        json.dump(record, output, indent=2, allow_nan=False)
        output.write("\n")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
