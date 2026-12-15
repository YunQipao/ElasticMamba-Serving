"""Within-family comparator for three equal displacements through a fixed history."""
from collections import Counter
import random
import time

import torch

from .phase13_transfer import setup, save, make
from .phase14_pairs import CachedTokenizer, model, score


def sweep(tok,task,i,seed):
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    def case(idx):
        return make(tok,task,idx,1,32,seed=seed,style='dev')
    r=case(i)
    r['c']=r['R'][r['j']:r['end']]
    assert r['c'] not in (r['a'],r['b']) and len(r['c'])==len(r['a'])
    keys=[case(4*i+700+j)['Q'] for j in range(4)]
    random.Random(f'order.{seed}.{task}.{i}').shuffle(keys)
    pad=enc(' The clerk checked the page and put it aside. The entry was recorded in the next file.'*3)
    def block(k,v):
        assert len(k)<=16 and len(v)<=4
        s=pad[:16-len(k)]+k+v+enc('.')
        return s+pad[:22-len(s)]
    seqs=[]
    head=enc('Records:\n')
    loc=len(head)+3*22+16
    for slot in range(4):
        v=[block(k,r['b'] if j==slot else r['c']) for j,k in enumerate(keys)]
        s=head+v[0]+pad[:22]+v[1]+block(r['Q'],r['a'])+v[2]+pad[:22]+v[3]
        b=loc+44*slot-66
        assert s[b:b+len(r['b'])]==r['b'] and s[loc:loc+len(r['a'])]==r['a']
        seqs.append(s+r['Q'])
    assert all(Counter(s)==Counter(seqs[0]) for s in seqs)
    return seqs,[r['a'],r['b']]


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    rows=[]
    for t in ['color','number','relation']:
        items=[]
        for i in range(256):
            seqs,y=sweep(tok,t,i,148101)
            items.extend((s,y) for s in seqs)
        out=score(m,q,items,a.device)
        rows.extend(dict(task=t,i=i,scores=out[4*i:4*i+4]) for i in range(256))
        print(t,len(rows),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows,seed=148101))


if __name__=='__main__':
    main()
