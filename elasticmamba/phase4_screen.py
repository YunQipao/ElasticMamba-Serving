"""Prespecified 130M structured-state and residual discoveries."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_screen import benchmark, compare_values, hash_file, request
from .phase2_benchmark import state_gate
from .phase2_state import emit, evaluate, prepare
from .phase3_profile import model_for, timed_sections
from .phase3_runtime import build_joint
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_residual import residual_bases, slice_residual
from .phase4_state import block_basis, gather_statistics, grouped_model
from .pilot_data import tokenizer_from

CAL = [113, 12, 105, 996, 600, 20203]
DISCOVERY = [2148, 36034, 45109, 2852, 27827, 8800, 1399, 829, 730, 2814, 67098, 10007]


def footprint(model):
    unique = {}
    for x in (*model.parameters(), *model.buffers()):
        storage = x.untyped_storage()
        unique[storage.data_ptr()] = storage.nbytes()
    return sum(unique.values())


def score(model, docs, pairs):
    row = evaluate(model, docs, pairs, cached=True)
    row["weight_and_buffer_bytes"] = footprint(model)
    return row


def phase_state(args, base, shape, dense, plans, cal, prompts, docs, pairs):
    write, ordinary, future, count = gather_statistics(base, cal, prompts)
    emit(args.output, "state-calibration", count)
    derived = {}
    for name, size, observations in (
        ("Block8LM", 8, ordinary), ("Block16LM", 16, ordinary), ("Block32LM", 32, ordinary),
        ("Block64LM", 64, ordinary), ("Block16Future", 16, future),
        ("Block32Future", 32, future), ("DenseLM", 128, ordinary), ("DenseFuture", 128, future),
    ):
        derived[name] = block_basis(write, observations, size)
    # Freeze once so an independent continuation can use these exact full bases for every rank.
    torch.save({key: [v.cpu() for v in basis] for key, basis in derived.items()}, args.output / "bases.pt")
    graph_ids = torch.arange(256, device="cuda")[None]
    probe = graph_ids[:, :17]
    for spec in ("PackedFull", "BASS112Joint", "SPAR112Native128", "Ghost112", "BASS96",
                 "Ghost96", "BASS64", "Ghost64", "Block8LM96", "Block16LM128",
                 "Block16LM112", "Block16LM96", "Block16LM64", "Block32LM96",
                 "Block64LM96", "Block16Future96", "Block16Future64", "Block32Future96",
                 "DenseLM96", "DenseFuture96"):
        name = spec.rstrip("0123456789")
        layout = derived.get(name)
        digits = spec[len(name):]
        if layout is not None:
            rank = int(digits)
            model = grouped_model(base, layout, rank)
        elif spec in ("BASS96", "BASS64"):
            rank = int(digits)
            model = build_joint(base, dense, [rank]*len(dense))
        else:
            model = model_for(base, shape, dense, plans, args.ghost, args.packed_source, spec)
        if spec == "PackedFull":
            results = {"weight_and_buffer_bytes": footprint(model)}
            gate = compare_values(request(model, probe, 12), request(base, probe, 12))
        else:
            results = score(model, docs, pairs)
            if layout is not None:
                q = [torch.block_diag(*[b[:, :rank // len(x)] for b in x]) for x in layout]
                reference = build_joint(base, q, [rank]*len(q))
                gate = compare_values(request(model, probe, 12), request(reference, probe, 12))
                if rank == 128:
                    a, b, h, f = request(model, probe, 12)
                    u, v, ph, pf = request(base, probe, 12)
                    project = lambda cache: [(conv, state @ basis) for (conv, state), basis in zip(cache, q)]
                    results["native_full_gate"] = compare_values((a, b, h, f), (u, v, project(ph), project(pf)))
            elif spec == "SPAR112Native128":
                ranks = plans["SPAR112"]
                reference = build_joint(base, dense, ranks)
                a, b, h, f = request(model, probe, 12)
                def project(cache):
                    return [(conv, state @ q.cuda() if rank == 128 else state)
                            for (conv, state), q, rank in zip(cache, dense, ranks)]
                gate = compare_values((a, b, project(h), project(f)), request(reference, probe, 12))
            else:
                gate = state_gate(model, probe, 12)
        results["gate"] = gate
        if gate["pass"] and spec in ("PackedFull", "BASS112Joint", "SPAR112Native128",
                                     "Ghost112", "Block16LM112", "Block16Future96", "Block16Future64"):
            results["screen_graph"] = benchmark(model, graph_ids, 128, 3)
            if spec in ("PackedFull", "BASS112Joint", "Block16LM112", "Block16Future64"):
                results["profile"] = timed_sections(model, graph_ids, 128)
        emit(args.output, spec, results)
        print(spec, gate["pass"], flush=True)
        del model
        torch.cuda.empty_cache()


def phase_residual(args, base, shape, cal, docs, pairs):
    q, ranked = residual_bases(base, cal)
    width = q.shape[0]
    ids = torch.arange(256, device="cuda")[None]
    probe = ids[:, :17]
    reference = request(base, probe, 12)
    order = torch.randperm(width, device="cpu", generator=torch.Generator().manual_seed(420815)).cuda()
    identity = torch.eye(width, device="cuda")
    plans = {
        "PermutationFull": (identity[:, order], True, True, False),
        "PCAFullUntied": (q, False, False, False),
        "PCAFullTiedDense": (q, True, False, False),
        "PCAFullTiedDiagonalNegative": (q, True, False, True),
        "Random704": (identity[:, order[:704]], True, True, False),
        "Magnitude704": (identity[:, ranked[:704]], True, True, False),
        "PCA704": (q[:, :704], True, False, False),
        "Magnitude640": (identity[:, ranked[:640]], True, True, False),
        "PCA640": (q[:, :640], True, False, False),
        "PCA576": (q[:, :576], True, False, False),
    }
    torch.save({"pca": q.cpu(), "magnitude": ranked.cpu(), "random": order.cpu()}, args.output / "residual-bases.pt")
    for name, (basis, tied, diagonal, bad) in plans.items():
        model = slice_residual(base, basis, tied=tied, diagonal=diagonal, bad_final=bad)
        r = {"width": basis.shape[-1], "tied": tied, "weight_and_buffer_bytes": footprint(model),
             "cache_dimensions": [shape.heads, shape.head_dim, shape.state_dim]}
        full = r["width"] == width
        r["gate"] = compare_values(request(model, probe, 12), reference) if full else state_gate(model, probe, 12)
        if not full:
            r.update(score(model, docs, pairs))
        if r["gate"]["pass"] and name in ("PermutationFull", "Magnitude704", "PCA704", "PCA640"):
            r["screen_graph"] = benchmark(model, ids, 128, 3)
        emit(args.output, name, r)
        print(name, r["gate"]["pass"], flush=True)
        del model
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "books", "basis", "ghost", "plans", "packed-source", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--axis", choices=("state", "residual"), required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tok = tokenizer_from(args.tokenizer)
    cal, cal_sources = new_documents(tok, args.books, CAL, SEEDS["calibration"])
    docs, doc_sources = new_documents(tok, args.books, DISCOVERY, SEEDS["discovery"])
    pairs = list(memory_bank(tok, "discovery", 40))
    base, shape = prepare(args.model)
    dense = torch.load(args.basis, map_location="cpu", weights_only=True)["q_dt"]
    emit(args.output, "metadata", {"weights": hash_file(args.model/"pytorch_model.bin"),
         "tokenizer": hash_file(args.tokenizer), "basis": hash_file(args.basis),
         "ghost": hash_file(args.ghost), "seeds": SEEDS, "calibration": cal_sources, "discovery": doc_sources})
    emit(args.output, "Full", score(base, docs, pairs))
    if args.axis == "state":
        phase_state(args, base, shape, dense, json.loads(args.plans.read_text()), cal,
                    list(memory_bank(tok, "calibration", 8)), docs, pairs)
    else:
        phase_residual(args, base, shape, cal, docs, pairs)


if __name__ == "__main__":
    main()
