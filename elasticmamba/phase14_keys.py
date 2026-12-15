"""Cross first-name similarity with competitor location. Keep the answer cue intact."""
from collections import Counter
import random
import time
import torch
from .phase13_transfer import setup, save, LEX
from .phase14_pairs import CachedTokenizer, make_case, model, score


def crossed(tok,task,i,seed):
    r=make_case(tok,task,i,seed)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    field=LEX[task][0]
    cue=enc('\nThe '+field+' for')
    names=[enc(' '+x) for x in ['Alice','Bob','John','Frank','Mary','David']]
    assert all(len(x)==1 for x in names)
    random.Random(f'key.{seed}.{task}.{i}').shuffle(names)
    def key(idx,name):
        return cue+names[name]+enc(' '+str(seed*100000+idx*40)+' was')
    q=key(i,4)
    other=next(key(j,5) for j in range(2000,4000) if len(key(j,5))==len(q))
    pad=enc(' The other information remained unchanged in the report.'*5)
    generic=enc('\nThe requested '+field+' was')
    assert len(generic)<=len(q)
    block=pad[:len(q)-len(generic)]+generic
    result={}
    for location,attr in [('E','early'),('L','late')]:
        def record(k,name):
            y=r[attr][r['loc'][k]:r['loc'][k]+len(r['a'])]
            seq=key(4*i+700+k,name)+y+enc('.')
            return seq+pad[:22-len(seq)]
        def doc(first,last):
            doc=enc('Records:\n')+record(0,first)+record(1,1)+record(2,2)+q+r['a']
            return doc+enc('.')+record(3,last)+pad[:9]
        result[location+'first']=doc(4,3)+q
        result[location+'last']=doc(3,4)+q
        x=doc(0,3)
        for label,u,v in [('both',q,q),('post',pad[:len(q)],q),('other',other,q),('pre',q,block)]:
            result[location+label]=u+x+v
    assert len({len(x) for k,x in result.items() if k[1:] in ('pre','post','both','other')})==1
    for k in ['Efirst','Elast','Lfirst','Llast']:
        assert Counter(result[k])==Counter(result['Efirst'])
    for keyname in ['pre','post','both','other']:
        assert Counter(result['E'+keyname])==Counter(result['L'+keyname])
    return result,[r['a'],r['b']]


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    seed=147101
    rows=[]
    for task in ['color','number','relation']:
        items=[];ptr=[]
        for i in range(96):
            batch,y=crossed(tok,task,i,seed)
            row=dict(i=i,task=task,scores={})
            rows.append(row)
            for label,x in batch.items():
                ptr.append((row,label))
                items.append((x,y))
        for (r,label),v in zip(ptr,score(m,q,items,a.device)):
            r['scores'][label]=v
        print(task,len(rows),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows,seed=seed))


if __name__=='__main__':
    main()
