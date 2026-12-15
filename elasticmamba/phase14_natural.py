"""Evaluate the frozen natural completion library at the source. Numeric export only."""
import hashlib
import json
import time

import torch

from .phase13_transfer import setup, save
from .phase14_pairs import model


@torch.inference_mode()
def main():
    started=time.monotonic()
    a=setup()
    m,q=model(a)
    data=json.loads(a.fixture.read_text())
    bank=data['cases']
    digest=hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest()
    assert digest==data['info']['manifest']=='62c08c63580f43dc11c30e149d0d525216dd0f43170a55572ff32bba41612e1e'
    work=[]
    out=[]
    for i,r in enumerate(bank):
        out.append(dict(i=i,later=r['later'],length=len(r['orig']),scores=[None]*4,em=[0]*4))
        for j,name in enumerate(['orig','swap','other','empty']):
            work.append((r.get(name,[])+r['cue'],i,j))
    def logits(xs):
        width=max(map(len,xs))
        seq=torch.tensor([x+[0]*(width-len(x)) for x in xs],device=a.device)
        end=torch.tensor([len(x)-1 for x in xs],device=a.device)
        return m(seq,bases=q,positions=end)
    more=[]
    work.sort(key=lambda r:len(r[0]))
    for k in range(0,len(work),8):
        batch=work[k:k+8]
        z=logits([x for x,i,j in batch])
        y=torch.tensor([[w[0] for w in bank[i]['options']] for x,i,j in batch],device=a.device)
        best=z.argmax(-1).tolist()
        for (x,i,j),dist,pred in zip(batch,z.log_softmax(-1).gather(1,y).tolist(),best):
            out[i]['scores'][j]=dist
            if pred==bank[i]['options'][int(j==1)][0]:
                out[i]['em'][j]=1
                more.append((x+[pred],i,j))
    for k in range(0,len(more),8):
        batch=more[k:k+8]
        z=logits([x for x,i,j in batch])
        for (x,i,j),pred in zip(batch,z.argmax(-1).tolist()):
            first=a.tok.decode([pred],skip_special_tokens=False)[:1]
            if first.isdigit():
                out[i]['em'][j]=2
    save(a,started,dict(rows=out,manifest=digest))


if __name__=='__main__':
    main()
