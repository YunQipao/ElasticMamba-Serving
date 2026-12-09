"""Matched forward-only post-history baseline using realized query mode contributions."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import cached_forward
from .phase7_data import bank
from .phase7_query import clock, compact


def coordinate_energy(state, trace):
    x, b, c, decay = trace
    x = x[0].transpose(0, 1)
    b, c = b[0], c[0]
    cumulative = decay[0].T.cumsum(-1)
    score = state.new_zeros(b.shape[-1])
    for t in range(max(0, len(b) - 4), len(b)):
        coeff = (cumulative[:, t, None] - cumulative[:, :t + 1]).exp()
        from_history = state[0] * cumulative[:, t].exp()[:, None, None]
        from_suffix = (x[:, :t + 1] * coeff[..., None]).transpose(-1, -2) @ b[:t + 1]
        score += ((from_history + from_suffix) * c[t]).square().sum((0, 1))
    return score


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--families", type=int, required=True)
    a = parser.parse_args()
    torch.set_num_threads(4)
    tok = Tokenizer.from_file(str(a.tokenizer))
    weights, count = checkpoint(a.model, a.device)
    model = ReferenceMamba(weights, count)
    eye = torch.eye(128, device=a.device)
    rows = []
    for family in bank(tok, "confirmation", a.families, mixed=True):
        _, history = cached_forward(model, family.prefix[None].to(a.device))
        for query in (family.query, family.alternatives[-1]):
            ids = query.tokens[None].to(a.device)
            choices = torch.tensor(query.choices, device=a.device)
            start = clock(a.device)
            trace = {}
            logits, _ = cached_forward(model, ids, history, choices=choices, capture_trace=trace)
            scores = [coordinate_energy(h.state, trace[i]) for i, h in enumerate(history)]
            probe = clock(a.device) - start
            row = {"family": family.key, "far": query.far, "full_correct": int(logits.argmax()) == query.gold,
                   "probe_s": probe, "candidates": {}}
            for rank in (96, 112):
                start = clock(a.device)
                bases = [eye[:, score.topk(rank).indices].contiguous() for score in scores]
                basis_s = clock(a.device) - start
                start = clock(a.device)
                compressed = compact(history, bases)
                map_s = clock(a.device) - start
                start = clock(a.device)
                result, _ = cached_forward(model, ids, compressed, bases=bases, choices=choices)
                row["candidates"][f"visible-energy-boundary-{rank}"] = {
                    "correct": int(result.argmax()) == query.gold, "basis_s": basis_s, "map_s": map_s,
                    "replay_s": clock(a.device) - start, "visible_probe_s": probe,
                    "basis_bytes": sum(q.nbytes for q in bases),
                    "cache_bytes": sum(x.conv.nbytes + x.state.nbytes for x in compressed),
                }
            rows.append(row)
    emit(a.output / "scores.json", rows)


if __name__ == "__main__":
    main()
