"""Verify nested resident storage, new-bank comparisons and matched Head controls."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_lambada import evaluate as evaluate_lambada, prepare as select_lambada
from .cuda_screen import build_native, cache_for, hash_file
from .phase2_benchmark import state_gate
from .phase2_state import emit, prepare
from .phase3_runtime import build_joint
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_screen import DISCOVERY, footprint, score
from .phase4_state import grouped_model
from .pilot_data import tokenizer_from
from .reference import Layout, Order


def nested_ledger(base, layout):
    tiers = [grouped_model(base, layout, rank) for rank in (128, 112, 96, 64)]
    results = {}
    full = tiers[0]
    for rank, model in zip((128, 112, 96, 64), tiers):
        same_params = all(a.data_ptr()==b.data_ptr() for a,b in zip(full.parameters(),model.parameters(),strict=True))
        layers = [m.mixer for m in model.backbone.layers]
        full_layers = [m.mixer for m in full.backbone.layers]
        same_basis = all(m.basis.data_ptr() == f.basis.data_ptr() for m,f in zip(layers,full_layers,strict=True))
        max_err = max((m.basis.transpose(-1,-2) @ m.basis -
                       torch.eye(m.basis.shape[1],device="cuda")).abs().max().item() for m in layers)
        cache = cache_for(model, 1, 256)
        conv, state = [sum(pair[i].untyped_storage().nbytes() for pair in cache.key_value_memory_dict.values())
                       for i in range(2)]
        results[str(rank)] = {"shared_weights": same_params, "shared_basis":same_basis,
                              "block_prefix":layers[0].columns, "max_abs_orthogonal_error":max_err,
                              "conv_bytes":conv,"ssm_bytes":state,"one_tier_bytes":footprint(model)}
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","tokenizer","books","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    for key in ("bank","bases","baseline","head-plans","arrow","legacy","fused-ledger"):
        p.add_argument(f"--{key}",type=Path)
    p.add_argument("--exclude",type=Path,nargs="*",default=[])
    p.add_argument("--tiers",nargs="*",default=[])
    p.add_argument("--families",type=int,default=512)
    a = p.parse_args()
    base, shape = prepare(a.model)
    tok = tokenizer_from(a.tokenizer)
    a.output.mkdir(parents=True,exist_ok=False)
    role = "confirmation" if a.bank else "discovery"
    book_ids = json.loads(a.bank.read_text())["books"] if a.bank else DISCOVERY
    docs, sources = new_documents(tok,a.books,book_ids,SEEDS[role])
    prompts = list(memory_bank(tok,role,a.families))
    emit(a.output,"metadata",{"weights":hash_file(a.model/"pytorch_model.bin"),
         "tokenizer":hash_file(a.tokenizer),"sources":sources,"seed": SEEDS[role],
         "families":a.families,"basis":hash_file(a.bases) if a.bases else None,
         "bank":hash_file(a.bank) if a.bank else None})
    emit(a.output,"Full",score(base,docs,prompts))
    if a.head_plans:
        for plan_path in a.head_plans.glob("*.json"):
            if plan_path.stem not in ("Gradient-20","GradientAnchor-20","JointAnchor-20"):
                continue
            plan=json.loads(plan_path.read_text())
            layouts=[Layout(h,shape.head_dim,1,shape.state_dim) for h in plan["heads"]]
            orders=[Order(tuple(tuple(x) for x in row),(tuple(range(shape.state_dim)),)) for row in plan["orders"]]
            m=build_native(base,shape,layouts,orders)
            row=score(m,docs,prompts)
            row["plan_sha256"]=hash_file(plan_path)
            row["gate"]=state_gate(m,torch.arange(17,device="cuda")[None],12)
            emit(a.output,plan_path.stem,row)
            del m
    if a.bases:
        matrices=torch.load(a.bases,weights_only=True,map_location="cuda")
        emit(a.output,"nesting",nested_ledger(base,matrices["Block16LM"]))
        baseline=torch.load(a.baseline,weights_only=True,map_location="cpu")["q_dt"]
    lambada=None
    if a.arrow:
        exclude={row.get("document_sha256",row.get("sha256")) for path in a.exclude
                 for row in json.loads(path.read_text())}
        rows,_=select_lambada(a.arrow,tok,a.legacy,421665,512)
        lambada=[row for row in rows if row[1] not in exclude][:128]
        if len(lambada)!=128:
            raise ValueError("insufficient excluded LAMBADA holdout")
        emit(a.output,"LAMBADA-identity",{"sha256":hash_file(a.arrow),"exclude_count":len(exclude)})
        emit(a.output,"LAMBADA-Full",evaluate_lambada(base,lambada))
    for name in a.tiers:
        family=name.rstrip("0123456789")
        rank=int(name[len(family):])
        if family=="BASS":
            m=build_joint(base,baseline,[rank]*len(baseline))
        else:
            m=grouped_model(base,matrices[family],rank)
            if a.fused_ledger:
                proof = a.fused_ledger / f"{name}-fused.json"
                if proof.exists() and json.loads(proof.read_text())["gate"]["pass"]:
                    from .phase4_fused_projection import fused_model
                    m=fused_model(base,matrices[family],rank)
        if lambada is not None:
            emit(a.output,"LAMBADA-"+name,evaluate_lambada(m,lambada))
        row=score(m,docs,prompts)
        row["engine"]=type(m.backbone.layers[0].mixer).__name__
        emit(a.output,name,row)
        print(name,flush=True)
        del m


if __name__ == "__main__":
    main()
