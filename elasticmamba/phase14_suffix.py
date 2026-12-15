"""Independent control for moving the competitor without crossing the target."""
import json
import time
from collections import Counter

import torch

from .phase14_pairs import CachedTokenizer, make_case, model, twin, score
from .phase13_transfer import setup, save


def move(r):
    first=r['keys'][0][0]
    last=r['keys'][-1][0]
    def reorder(s):
        return s[:first]+s[first+22:last]+s[first:first+22]+s[last:]
    result=[]
    for k in ['neutral','early','late']:
        for s in [r[k],twin(r,r[k])]:
            x=reorder(s)
            assert len(x)-(r['end']-22)==54
            assert x[r['j']-22:r['end']-22]==s[r['j']:r['end']]
            result.append(x)
    assert Counter(result[2])==Counter(result[4])
    return result


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    plan=json.loads(a.fixture.read_text())
    rows=[]
    for task in plan['tasks']:
        batch=[]
        for i in range(plan['n']):
            r=make_case(tok,task,i,plan['seed'])
            batch.extend((s+r['Q'],[r['a'],r['b']]) for s in move(r))
        results=score(m,q,batch,a.device)
        rows.extend(dict(i=i,task=task,scores=results[6*i:6*i+6]) for i in range(plan['n']))
        print(task,len(rows),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows,seed=plan['seed']))


if __name__=='__main__':
    main()
