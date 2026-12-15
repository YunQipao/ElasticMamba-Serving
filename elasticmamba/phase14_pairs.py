"""Matched memory diagnostics. Model inputs, generated strings and IDs stay on the execution host."""
from collections import Counter
from functools import lru_cache
import json
import random
import time

import torch

from .phase13_transfer import setup, build, save, LEX
from .phase13_position import fixed
from .phase13_transfer import make


class CachedTokenizer:
    def __init__(self, tok):
        self.tok = tok

    @lru_cache(maxsize=8192)
    def encode(self, s, add_special_tokens=False):
        return self.tok.encode(s, add_special_tokens=add_special_tokens)


def make_case(tok, task, i, seed, gap=32):
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    r = fixed(tok, task, i, seed=seed, gap=gap, disjoint=True, style='dev')
    n = len(r['a'])
    opts = [enc(' '+x.replace('_',' ')) for x in LEX[task][1].split()]
    rng = random.Random(f'values-{task}-{seed}-{i}')
    c,d = rng.sample([x for x in opts if len(x)==n and x not in (r['a'],r['b'])],2)
    header = len(enc('Records:\n'))
    loc = []
    keys = []
    for k in range(4):
        v = make(tok,task,4*i+700+k,1,32,seed=seed,style='dev')
        st = header+22*k if k<3 else r['end']+len(enc('.'))
        j = st+len(v['Q'])
        assert r['A'][st:j+n] == v['Q']+v['a']
        keys.append((st,j))
        loc.append(j)
    r.update(loc=loc,keys=keys,c=c,d=d)
    for name, values in [('neutral',[c,d,d,c]),('early',[r['b'],d,d,c]),
                         ('late',[c,d,d,r['b']])]:
        x = r['A'].copy()
        for j,y in zip(loc,values):
            x[j:j+n]=y
        assert x[r['j']:r['end']]==r['a']
        r[name]=x
    assert Counter(r['early'])==Counter(r['late'])
    return r


def twin(r,x):
    return x[:r['j']]+r['b']+x[r['end']:]


def model(a):
    m,q=build(a)
    if a.role.endswith('_protected'):
        ranks=json.loads(a.fixture.read_text())['ranks']
        q=[x[row,:rank].contiguous() for x,row,rank in zip(a.builder.bases,a.builder.order,ranks)]
        assert a.builder.cache_elements(ranks,'bass')==a.builder.cache_elements([64]*len(q),'native')
    return m,q


@torch.inference_mode()
def score(m,q,items,device='cuda',batch=48):
    # Deduplicate identical contexts through the last prediction, including single-token pairs.
    unique={}
    requests=[]
    for prompt,choices in items:
        row=[]
        for cand in choices:
            k=(tuple(prompt+cand[:-1]),len(cand))
            row.append((unique.setdefault(k,len(unique)),cand))
        requests.append(row)
    keys=list(unique)
    uses=[[] for _ in keys]
    for i,row in enumerate(requests):
        for j,(ix,cand) in enumerate(row):
            uses[ix].append((i,j,cand))
    out=[[None]*len(r) for r in requests]
    order=sorted(range(len(keys)),key=lambda k:(keys[k][1],len(keys[k][0])))
    for start in range(0,len(order),batch):
        ids=order[start:start+batch]
        maximum=max(len(keys[k][0]) for k in ids)
        nt=max(keys[k][1] for k in ids)
        xx=[]; pos=[]; asks=[]; positions=[]; target=[]; ptr=[]
        for b,k in enumerate(ids):
            seq,n=keys[k]
            xx.append(seq+(0,)*(maximum-len(seq)))
            pos.append(list(range(len(seq)-n,len(seq)))+[0]*(nt-n))
            for i,j,cand in uses[k]:
                ptr.append((i,j,len(asks),n))
                asks.extend([b]*n)
                positions.extend(range(n))
                target.extend(cand)
        def ten(x):
            return torch.tensor(x,device=device)
        z=m(ten(xx),bases=q,positions=ten(pos))
        vals=z.log_softmax(-1)[ten(asks),ten(positions),ten(target)].tolist()
        for i,j,k,n in ptr:
            out[i][j]=sum(vals[k:k+n])/n
        del z
    return out


def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    plan=json.loads(a.fixture.read_text())
    result=[]
    for task in plan['tasks']:
        for start_i in range(0,plan['n'],32):
            items=[]; rows=[]
            for i in range(start_i,min(start_i+32,plan['n'])):
                r=make_case(tok,task,i,plan['seed'])
                rows.append(dict(i=i,task=task,n=len(r['a']),gap=r['gap'],start=r['j']))
                for cond in ['neutral','early','late']:
                    x=r[cond]
                    for h in [x,twin(r,x)]:
                        items.append((h+r['Q'],[r['a'],r['b']]))
            values=score(m,q,items,a.device)
            for j,row in enumerate(rows):
                row['scores']=values[j*6:j*6+6]
                result.append(row)
        print(task,len(result),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=result,seed=plan['seed']))


if __name__=='__main__':
    main()
