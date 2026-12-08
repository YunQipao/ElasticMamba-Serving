"""Matched one-layer Head/State ablations under common calibration and validation."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .cuda_quality import score_from_grads
from .cuda_screen import build_native, hash_file
from .phase2_state import emit, evaluate, prepare
from .pilot_data import language_inputs, memory_inputs, tokenizer_from
from .reference import Layout, Order


def rankings(model, source, docs, memory):
    model.zero_grad(set_to_none=True)
    for _, x in docs:
        x = x.cuda()[None]
        lm = model(x).logits[:, :-1]
        F.cross_entropy(lm.flatten(0, 1), x[:, 1:].flatten()).div(len(docs)).backward()
    language = scores(model, source)
    model.zero_grad(set_to_none=True)
    for _, x, choices, gold in memory:
        result = model(x.cuda()[None], num_last_tokens=1).logits[0, 0, choices]
        label = torch.tensor([gold], device="cuda")
        F.cross_entropy(result[None], label).div(len(memory)).backward()
    recall = scores(model, source)
    model.zero_grad(set_to_none=True)
    return [np.argsort(-(a / a.sum(1, keepdims=True) + b / b.sum(1, keepdims=True)),
                       axis=1, kind="stable") for a, b in zip(language, recall)]


def scores(model, layout):
    heads = score_from_grads(model, layout)
    state = []
    width, rank = layout.width, layout.state_dim
    for block in model.backbone.layers:
        m = block.mixer
        inputs = (m.in_proj.weight * m.in_proj.weight.grad).abs().sum(1)[2*width:2*width+2*rank]
        conv = (m.conv1d.weight * m.conv1d.weight.grad).abs().flatten(1).sum(1)[width:width+2*rank]
        vector = (inputs + conv).detach().cpu().numpy().reshape(2, rank).sum(0)
        state.append(vector)
    return heads, np.stack(state)


def perturb(block, source, target, order):
    container = nn.Module()
    container.backbone = nn.Module()
    container.backbone.layers = nn.ModuleList([block])
    return build_native(container, source, target, [order]).backbone.layers[0].mixer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "books", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    tok = tokenizer_from(args.tokenizer)
    model, source = prepare(args.model)
    calibration, train_hashes = language_inputs(args.books, tok, "calibration", 2, 128)
    validation, valid_hashes = language_inputs(args.books, tok, "discovery", 4, 128)
    cal_memory = list(memory_inputs(tok, "calibration", 8))
    memory = list(memory_inputs(tok, "discovery", 16))
    heads, state = rankings(model, source, calibration, cal_memory)
    identity_h = tuple(range(source.heads))
    identity_n = tuple(range(source.state_dim))
    args.output.mkdir(parents=True, exist_ok=False)
    emit(args.output, "metadata", {"weights": hash_file(args.model / "pytorch_model.bin"),
         "tokenizer": hash_file(args.tokenizer), "calibration": train_hashes, "validation": valid_hashes,
         "heads": heads.tolist(), "state": state.tolist(), "scope": "discovery single-layer intervention"})
    emit(args.output, "Full", evaluate(model, validation, memory, cached=True))
    for i, block in enumerate(model.backbone.layers):
        original = block.mixer
        perturbations = (
            ("head", Layout(round(source.heads * .75), source.head_dim, 1, source.state_dim),
             Order((tuple(heads[i]),), (identity_n,))),
            ("state", Layout(source.heads, source.head_dim, 1, 96),
             Order((identity_h,), (tuple(state[i]),))),
        )
        for axis, target, order in perturbations:
            block.mixer = perturb(block, source, target, order)
            try:
                result = evaluate(model, validation, memory, cached=True)
                emit(args.output, f"{axis}-{i:02d}", result)
            finally:
                block.mixer = original
        print(f"Completed layer {i}", flush=True)


if __name__ == "__main__":
    main()
