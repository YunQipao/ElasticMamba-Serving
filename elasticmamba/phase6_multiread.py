"""Small new-student check with controlled conditioning on the first correct answer."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint
from .phase6_counterfactual import indexed
from .phase6_data import bank


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","ghost","students","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    order=coordinates(a.ghost,112)
    cases=list(bank(tok,"multiread",16))
    names=["Full","Ghost112",*(f"{m}-{s}" for m in ("paired","contrast") for s in (63709,63809))]
    rows={}
    newline=torch.tensor(tok.encode("\n",add_special_tokens=False).ids)
    for name in names:
        model=ReferenceMamba(weights,count,None if name=="Full" else order)
        if name not in ("Full","Ghost112"):
            for layer in model.layers:
                layer.adapt_bc()
            delta=torch.load(a.students/(name+".pt"),map_location="cpu",weights_only=True)
            info=model.load_state_dict(delta,strict=False)
            if info.unexpected_keys or any("adapted" in k for k in info.missing_keys):
                raise ValueError(info)
            for layer in model.layers:
                layer.merge_bc()
        records=[]
        for start in range(0,len(cases),8):
            examples=[]
            for c in cases[start:start+8]:
                first,target=c.unchanged_query,c.query
                assert first.gold not in (target.gold,c.flipped)
                via=torch.cat((first.tokens,torch.tensor([first.choices[first.gold]]),newline,target.tokens))
                for label,suffix in (("direct",target.tokens),("after-correct",via)):
                    for h,answer in ((c.prefix,target.gold),(c.altered,c.flipped)):
                        examples.append((c.key,label,torch.cat((h,suffix)),target.choices,answer))
            ids,stop,opts=indexed([r[2] for r in examples],[r[3] for r in examples],a.device)
            top=model(ids,positions=stop,choices=opts).argmax(1).tolist()
            for i in range(0,len(examples),2):
                records.append({"family":examples[i][0],"condition":examples[i][1],
                                "pair_correct":top[i:i+2]==[examples[i][4],examples[i+1][4]]})
        rows[name]=records
        print(name,flush=True)
    emit(a.output/"results.json",rows)
    emit(a.output/"summary.json",{k:{c:sum(r["pair_correct"] for r in v if r["condition"]==c)
                  for c in ("direct","after-correct")} for k,v in rows.items()})


if __name__=="__main__":
    main()
