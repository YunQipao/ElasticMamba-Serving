"""Separate intervention panel. All same-length comparisons are asserted in token space."""
from collections import Counter
import time

import torch
from .phase13_transfer import setup, save
from .phase14_pairs import CachedTokenizer, make_case, model, score, twin


def variants(tok,r,unrelated):
    enc=lambda s: tok.encode(s,add_special_tokens=False).ids
    pad=enc(' The report continued with the same details as before.'*24)
    l,e,q=r['late'],r['early'],r['Q']
    start,stop=r['keys'][-1]
    def replace(x,k,block):
        lo,hi=r['keys'][k]
        assert len(block)==hi-lo
        return x[:lo]+block+x[hi:]
    # Similar-key and update arms require the same exact key length.
    # When tokenization differs, exclude those arms for this family.
    results=dict(early=e+q,late=l+q,neutral=r['neutral']+q,empty=q,
                 unrelated=unrelated['neutral']+q,lateTwin=twin(r,l)+q,
                 beforeRival=l[:start]+pad[:64]+l[start:]+q,afterRival=l+pad[:64]+q)
    assert Counter(results['beforeRival'])==Counter(results['afterRival'])
    if stop-start==len(q):
        original=l[start:stop]
        ix=[i for i,(x,y) in enumerate(zip(original,q)) if x!=y]
        if len(ix)>1:
            near=list(q)
            near[ix[-1]]=original[ix[-1]]
            if near!=q and near!=original:
                results['similar']=replace(l,-1,near)+q
                results['sham']=replace(l,-1,original[:ix[0]]+[q[ix[0]]]+original[ix[0]+1:])+q
    j,k=r['keys'][1]
    if k-j==len(q):
        results['update']=replace(l,1,q)+q
    # Both slots exist in every arm. No candidate answer appears in either query.
    suffix=enc('\nThe requested value was')
    dummy=pad[:len(q)]
    sham=unrelated['Q']
    lengths=set()
    for t,x in [('E',e),('L',l)]:
        for name,u,v in [('pre',q,dummy),('post',dummy,q),('both',q,q),('none',dummy,dummy)]:
            seq=u+x+v+suffix
            lengths.add(len(seq))
            results[t+name]=seq
        if len(sham)==len(q):
            results[t+'other']=sham+x+q+suffix
    assert len(lengths)==1
    return results


@torch.inference_mode()
def main():
    started=time.monotonic()
    a=setup()
    m,bases=model(a)
    tok=CachedTokenizer(a.tok)
    rows=[]
    for task in ['color','number','relation','entity','random']:
        items=[];pairs=[]
        for i in range(24):
            r=make_case(tok,task,i,143201)
            other=make_case(tok,task,i+100,143201)
            if task in ('random','entity'):
                v={k:r[k]+r['Q'] for k in ('early','late','neutral')}
                v['empty']=r['Q']
                v['lateTwin']=twin(r,r['late'])+r['Q']
                v['unrelated']=other['neutral']+r['Q']
            else:
                v=variants(tok,r,other)
            row=dict(task=task,i=i,n=len(r['a']),scores={})
            for key,seq in v.items():
                items.append((seq,[r['a'],r['b']]))
                pairs.append((row,key))
            # A third value picked independently of position, from the same token-length pool.
            items.append((r['late']+r['Q'],[r['a'],r['c']]))
            pairs.append((row,'third'))
            rows.append(row)
        for (r,key),p in zip(pairs,score(m,bases,items,a.device)):
            r['scores'][key]=p
        print(task,len(items),time.monotonic()-started,flush=True)
    save(a,started,dict(rows=rows,seed=143201))


if __name__=='__main__':
    main()
