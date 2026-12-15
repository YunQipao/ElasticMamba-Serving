"""Move an unrelated wrong option between two records, exactly conserving token counts."""
from collections import Counter
import random
import time
import torch
from .phase13_position import fixed
from .phase13_transfer import setup, make, LEX, build, evaluate, save


def exchange(tok, task, i):
    seed=135951
    row=fixed(tok,task,i,seed=seed,disjoint=True,style='dev')
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    size=len(row['a'])
    options=[enc(' '+w.replace('_',' ')) for w in LEX[task][1].split()]
    c,d=random.Random(f'exchange-{i}-{task}').sample(
        [v for v in options if len(v)==size and v not in [row['a'],row['b']]],2)
    offset=len(enc('Records:\n'))
    positions=[]
    for k in range(4):
        v=make(tok,task,4*i+700+k,1,32,seed=seed,style='dev')
        at=(offset+22*k if k<3 else row['end']+len(enc('.')))+len(v['Q'])
        assert row['A'][at:at+size]==v['a']
        positions.append(at)
    for name,values in [('neutral',[c,d,d,c]),('early',[row['b'],d,d,c]),('late',[c,d,d,row['b']])]:
        x=row['A'].copy()
        for j,y in zip(positions,values):
            x[j:j+size]=y
        row[name]=x
        assert x[row['j']:row['end']]==row['a']
    assert Counter(row['early'])==Counter(row['late'])
    return row


@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    m,q=build(a)
    rows=[]
    for task in ['color','number','relation']:
        items=[exchange(a.tok,task,i) for i in range(128)]
        rows.extend(evaluate(m,q,items,['neutral','early','late'],a.device,batch=8))
        print(task,time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows))


if __name__=='__main__':
    main()
