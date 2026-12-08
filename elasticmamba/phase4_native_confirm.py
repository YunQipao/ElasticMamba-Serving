"""Independent evaluation and gated shape timing of a merged native State student."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_screen import benchmark, hash_file
from .phase2_benchmark import state_gate
from .phase2_state import emit, prepare
from .phase3_profile import model_for
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_screen import score
from .pilot_data import tokenizer_from


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","ghost","tokenizer","books","bank","student","packed-source","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--rank",type=int,default=112)
    p.add_argument("--timing-only",action="store_true")
    p.add_argument("--role",choices=("confirmation","million_confirmation"),default="confirmation")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base,shape=prepare(a.model)
    emit(a.output,"metadata",{"student":hash_file(a.student),"book_plan":hash_file(a.bank),
         "weights":hash_file(a.model/"pytorch_model.bin"),"ghost":hash_file(a.ghost),"rank":a.rank})
    model=model_for(base,shape,None,{},a.ghost,None,f"Ghost{a.rank}")
    docs=[]
    recall=[]
    if not a.timing_only:
        tok=tokenizer_from(a.tokenizer)
        ids=json.loads(a.bank.read_text())["books"]
        docs, sources=new_documents(tok,a.books,ids,SEEDS[a.role])
        emit(a.output,"documents",sources)
        recall=list(memory_bank(tok,a.role,512))
        emit(a.output,"Full",score(base,docs,recall))
        emit(a.output,"Untrained",score(model,docs,recall))
    model.load_state_dict(torch.load(a.student,weights_only=True,map_location="cpu"))
    if not a.timing_only:
        emit(a.output,"Trained",score(model,docs,recall))
    probe=torch.arange(17,device="cuda")[None]
    row={"gate":state_gate(model,probe,12),"runs":{},"scope":"same checkpoint mechanism screen"}
    if row["gate"]["pass"]:
        packed=model_for(base,shape,None,{},None,a.packed_source,"PackedFull")
        for b in (1,16):
            tokens=torch.arange(256,device="cuda")[None].expand(b,-1).contiguous()
            row["runs"][str(b)]={"student":benchmark(model,tokens,128,3),
                                 "packed_full":benchmark(packed,tokens,128,3)}
    emit(a.output,"implementation",row)


if __name__=="__main__":
    main()
