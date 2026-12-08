"""Gated, same-basis test of the grouped projection implementation."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_screen import benchmark, compare_values, hash_file, request
from .phase2_state import emit, prepare
from .phase3_profile import model_for, timed_sections
from .phase4_fused_projection import fused_model
from .phase4_state import grouped_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","bases","dense","plans","packed-source","output"):
        p.add_argument(f"--{k}",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    src,s=prepare(args.model)
    matrices=torch.load(args.bases,weights_only=True,map_location="cuda")
    dense=torch.load(args.dense,weights_only=True,map_location="cpu")["q_dt"]
    plans=json.loads(args.plans.read_text())
    emit(args.output,"metadata",{"weights":hash_file(args.model/"pytorch_model.bin"),"bases":hash_file(args.bases)})
    shape_ids=torch.arange(256, device="cuda")[None].expand(16,-1).contiguous()
    for title in ("PackedFull","SPAR112Native128","Block16LM112","Block32Future96","Block16Future64"):
        controls=("control","fused") if title.startswith("Block") else ("control",)
        for kind in controls:
            if title.startswith("Block"):
                family=title.rstrip("0123456789")
                rank=int(title[len(family):])
                q=matrices[family]
                reference=grouped_model(src,q,rank)
                model=fused_model(src,q,rank) if kind=="fused" else reference
            else:
                model=model_for(src,s,dense,plans,None,args.packed_source,title)
                reference=src if title=="PackedFull" else model
            probe=shape_ids[:2,:17]
            gate=compare_values(request(model,probe,12),request(reference,probe,12))
            row={"gate":gate,"cases":{}}
            emit(args.output,f"{title}-{kind}",row)
            if gate["pass"]:
                for batch in (1,16):
                    ids=shape_ids[:batch]
                    row["cases"][str(batch)]={"benchmark":benchmark(model,ids,128,3)}
                    if batch==1:
                        row["cases"][str(batch)]["profile"]=timed_sections(model,ids,128)
                    emit(args.output,f"{title}-{kind}",row)
            print(title,kind,gate["pass"],flush=True)
            del model, reference
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
