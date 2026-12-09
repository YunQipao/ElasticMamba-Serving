"""Evaluate fresh real-context questions excluding Phase 5 scored IDs."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_confirmation import qa_score,squad_cases
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","ghost","native","squad","exclude-qa","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="mps")
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    orders=coordinates(a.ghost,112)
    exclude={x["id"] for x in json.loads(a.exclude_qa.read_text())["real_qa"]}
    qa=[row for row in squad_cases(tok,a.squad,480) if row[0] not in exclude][:48]
    if len(qa)!=48 or not exclude:
        raise RuntimeError("fresh QA requires a nonempty historical exclusion list and 48 unseen questions")
    emit(a.output/"metadata.json",{"excluded_ids":len(exclude),"heldout_count":len(qa)})
    candidates=[("Full",None),("Ghost112",None)]
    candidates.extend((p.stem,p) for p in sorted(a.native.glob("*.pt")))
    for name,path in candidates:
        model=ReferenceMamba(weights,count,None if name=="Full" else orders)
        if path:
            for layer in model.layers:
                layer.adapt_bc()
            status=model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=False)
            if status.unexpected_keys or any(".adapted." in k for k in status.missing_keys):
                raise ValueError(status)
            for layer in model.layers:
                layer.merge_bc()
        emit(a.output/f"{name}.json",qa_score(model,qa,a.device))
        print(name,flush=True)


if __name__=="__main__":
    main()
