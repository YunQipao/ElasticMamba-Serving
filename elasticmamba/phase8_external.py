"""Capability-gated QuAC transfer for the format interaction."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_native_language import sha256
from .phase8_data import examples, natural, padded_batch
from .phase8_geometry import family_rows
from .phase8_summary import cluster


@torch.inference_mode()
def score(model,tok,families,device):
    records=[]
    prompts=[next(examples(tok,f,"real")) for f in families]
    for i in range(0,len(prompts),8):
        ids,end,choices,gold=padded_batch(prompts[i:i+8],device)
        logits=model(ids,positions=end,choices=choices)
        records.extend((logits.argmax(-1)==gold).tolist())
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","quac","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="mps")
    p.add_argument("--requested",type=int,default=72)
    p.add_argument("--confirm",type=int,default=32)
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    candidates=natural(tok,a.quac,a.quac,[],"external",a.requested)
    # Separate complete sections by article into the screen and transfer roles.
    dev=[f for f in candidates if int(f.cluster[-1],16)%2==0]
    test=[f for f in candidates if int(f.cluster[-1],16)%2==1][:a.confirm]
    assert dev and test and not ({f.cluster for f in dev}&{f.cluster for f in test})
    weights,n=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,n)
    record=score(model,tok,dev,a.device)
    rng=np.random.default_rng(84307)
    ability=cluster([(f.cluster,int(ok)) for f,ok in zip(dev,record)],rng)
    emit(a.output/"capability.json",{"items":len(dev),"correct":sum(record),"interval":ability,
        "reserved_test":len(test),"source_sha256":sha256(a.quac),
        "scope":"four candidates, answer span first token, not official span accuracy",
        "pass":ability["lower"]>.25})
    if ability["lower"]<=.25:
        return
    checks=score(model,tok,test,a.device)
    emit(a.output/"transfer-ability.json",{"items":len(test),"correct":sum(checks),
        "interval":cluster([(f.cluster,int(ok)) for f,ok in zip(test,checks)],rng)})
    masks = [rng.choice(128,32,replace=False).tolist() for _ in range(2)]
    rows=[]
    t=time.perf_counter()
    for i,f in enumerate(test):
        rows.extend(family_rows(model,tok,f,a.device,("table","narrative","real"),masks,(False,)))
        if (i+1)%12==0:
            print(i+1,flush=True)
    emit(a.output/"real.json",rows)
    emit(a.output/"metadata.json",{"families":len(test),"wall_s":time.perf_counter()-t})


if __name__=="__main__":
    main()
