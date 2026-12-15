"""Same suffix except for a single distractor value. Both answer histories remain paired."""
import time
import torch
from .phase13_position import fixed
from .phase13_transfer import setup, build, save, evaluate, make


def examples(tok,task,i):
    seed=135901
    row=fixed(tok,task,i,seed=seed,disjoint=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    off=len(enc('Records:\n'))
    base=make(tok,task,i,1,32,seed=seed)
    alt=base['R'][base['j']:base['end']]
    assert alt!=row['a'] and alt!=row['b']
    for k in range(4):
        v=make(tok,task,4*i+700+k,1,32,seed=seed)
        at=(off+22*k if k<3 else row['end']+len(enc('.')))+len(v['Q'])
        for h in 'AB':
            assert row[h][at:at+len(alt)]==v['a']
            row[h][at:at+len(alt)]=alt
    idx=int(row['random_sign']>0)
    assert at>=row['end']
    for h,z in zip('AB','XY'):
        row[z]=row[h].copy()
        row[z][at:at+len(alt)]=(row['a'],row['b'])[idx]
    assert row['X'][row['end']:]==row['Y'][row['end']:]
    return row


@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    m,q=build(a)
    rows=[]
    for task in ['number','color']:
        items=[examples(a.tok,task,i) for i in range(192)]
        rows.extend(evaluate(m,q,items,list('ABXY'),a.device,batch=8))
        print(task,time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows))


if __name__=='__main__':
    main()
