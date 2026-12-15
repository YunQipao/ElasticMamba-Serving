"""Post-screen diagnostics only, no change to the primary decision."""
import hashlib
import time
import torch
from .phase13_position import fixed
from .phase13_transfer import setup, build, save, evaluate
from .phase9_eval import read_fixture, token_probabilities


def natural_cases(a):
    cases=read_fixture(a.fixture)['eval']['validation']
    used=set()
    for v in sorted(cases,key=lambda x:hashlib.sha256(('diag'+x['id']).encode()).digest()):
        if v['cluster'] in used or v['counterfactual_gold'] is None:
            continue
        g,r=v['gold'],v['counterfactual_gold']
        used.add(v['cluster'])
        yield v['histories'],v['suffix'],v['choices'][g],v['choices'][r]
        if len(used)==48:
            break


@torch.inference_mode()
def main():
    t=time.monotonic()
    a=setup()
    m,q=build(a)
    rows=[]
    for task in ['color','number']:
        for wrapper in [False,True]:
            examples=[fixed(a.tok,task,i,seed=135701,paraphrase=wrapper,disjoint=True) for i in range(32)]
            for r in evaluate(m,q,examples,['A','B'],a.device):
                rows.append(dict(wrap=int(wrapper),**r))
    pairs=[]
    lengths=[]
    for h,s,u,v in natural_cases(a):
        lengths.append([len(h['correct']),len(h['counterfactual']),len(u),len(v)])
        for key in ['correct','counterfactual','unrelated','none']:
            pairs.extend([(h[key]+s,answer) for answer in (u,v)])
    scores=token_probabilities(m,pairs,a.device,q,batch=8)
    av=[sum(p)/len(p) for p in scores]
    natural=[av[i:i+8] for i in range(0,len(av),8)]
    assert len(natural)==len(lengths)>0
    save(a,t,dict(rows=rows,natural=natural,lengths=lengths))


if __name__=='__main__':
    main()
