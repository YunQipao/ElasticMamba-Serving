"""Paired binding screens. No prompt, answer text or input ID leaves the execution host."""
from collections import Counter
from functools import lru_cache
import json
import random
import time

import torch
from .phase13_transfer import setup, save, build
from .phase14_pairs import CachedTokenizer, score


def encode(tok,s):
    return tok.encode(s,add_special_tokens=False).ids


@lru_cache(maxsize=32)
def tables(tok):
    def bucket(vals):
        groups={}
        for v in vals:
            x=encode(tok,' '+v)
            groups.setdefault(len(x),[]).append(x)
        return max(groups.values(),key=len)
    names=bucket('Alice Tom Claire Paul Robert Helen Joe Frank Jane Bob Mike Kate Peter James Rachel Henry David George Sarah Mark Laura Lisa John Eric Tim Anne Mary Edward Anthony William Jack Sam Max Grace Anna Chris Nick Jerry Andrew Adam Julia'.split())
    ids=bucket([str(x) for x in range(101,1000)])
    color=bucket('red green white black blue yellow brown purple orange gold pink gray silver dark grey navy cyan'.split())
    code=bucket([str(x) for x in range(1011,9999,7)])
    assert min(map(len,[names,ids,color,code]))>=10 and len(code[0])>=2
    return names,ids,color,code


def family(tok,field,index,seed,style='base',count=4,gap=6,variant=0):
    """Use the same random draws for all variants. q order is A1 B1 A2 B2."""
    rng=random.Random(f'{seed}-{field}-{index}')
    names,ids,colors,codes=tables(tok)
    enc=lambda s:encode(tok,s)
    ns=rng.sample(names,10)
    idn=rng.sample(ids,10)
    vals=rng.sample(colors if field=='color' else codes,10)
    noun='color' if field=='color' else 'code'
    if style=='similar':
        prefix=enc(' deep') if field=='color' else enc(' 41')
        vals=[prefix+v for v in vals]
    if style=='same':
        ns[1]=ns[0]
    keys=[u+v for u,v in zip(ns,idn)]
    order=list(range(count))
    rng.shuffle(order)
    if style=='reverse':
        order=order[::-1]
    start=enc('\nThe '+noun+' for')
    end=enc(' was')
    if variant:
        start=enc('\nRecord for')
        end=enc(' lists the '+noun+':')
    if style in ('directed','inverse'):
        start=enc('\nThe manager of')
        end=enc(' was')
        vals=rng.sample([x for x in names if x not in ns],10)
    def q(j):
        return start+keys[j]+end
    gaptext=enc(' The clerk checked another entry and turned to the next page.'*32)
    leading=enc('Office register.\n')
    if style=='update':
        leading+=q(0)+vals[6]+enc('.')+q(1)+vals[7]+enc('.')+enc('\nRevised register. Use the latest values.')
    history=[]
    locations=[]
    dot=enc('.')
    for flip in (0,1):
        x=leading.copy()
        pos={}
        for k in order:
            if style=='multi':
                x+=enc('\nThe room for')+keys[k]+end+idn[(k+4)%10]+dot
            b=len(x)+len(start)
            x+=q(k)
            pos[k]=[b,len(x)]
            x+=vals[k^flip if k<2 else k]+dot
        x+=gaptext[:gap]
        history.append(x)
        locations.append(pos)
    assert Counter(history[0])==Counter(history[1]) and locations[0]==locations[1]
    assert len(set(map(tuple,keys)))==len(keys) and len(set(map(tuple,vals)))==len(vals)
    assert len(vals[0])==len(vals[1])
    return dict(h=history,q=[q(0),q(1)],loc=locations[0],key=keys,order=order,v=vals,
                start=start,end=end,ns=ns,idn=idn,first=order.index(0)<order.index(1))


def questions(tok,r,style,extra=False):
    items=[]
    v=r['v'];q=r['q']
    for i,h in enumerate(r['h']):
        for j in range(2):
            x=h+q[j]
            if style=='first':
                x=q[j]+h+encode(tok,'\nThe requested value was')
            elif style=='repeat':
                x=q[j]+h+q[j]
            elif style=='sequential':
                x=h+q[1-j]+v[(1-j)^i]+encode(tok,'.')+q[j]
            if style=='inverse':
                x=h+encode(tok,'\nThe employee managed by')+v[j]+encode(tok,' was')
                items.append((x,r['key'][:2]+(r['key'][8:10] if extra else [])))
                continue
            items.append((x,v[:2]+(v[8:10] if extra else [])))
    # Membership: observed value versus absent value, queried without an entity.
    # Identification: observed key versus absent key, no attribute included.
    for j in range(2):
        items.append((r['h'][0]+r['start']+r['end'],[v[j],v[j+8]]))
    for j in range(2):
        items.append((r['h'][0]+r['start'],[r['key'][j],r['key'][j+8]]))
    return items


@torch.inference_mode()
def greedy(m,q,items,device,batch=32,archive=None):
    """Free argmax for target length. Distinct from teacher-forced ranking."""
    result=[]
    for lo in range(0,len(items),batch):
        b=items[lo:lo+batch]
        prompts=[list(z[0]) for z in b]
        n=len(b[0][1][0])
        assert all(len(z[1][0])==n for z in b)
        ids=[[] for _ in b]
        for step in range(n):
            mx=max(map(len,prompts))
            x=torch.tensor([v+[0]*(mx-len(v)) for v in prompts],device=device)
            pos=torch.tensor([len(v)-1 for v in prompts],device=device)
            y=m(x,bases=q,positions=pos).argmax(-1).tolist()
            for i,c in enumerate(y):
                prompts[i].append(c)
                ids[i].append(c)
        if archive is not None:archive.append(ids)
        for j,(_,choices) in enumerate(b):
            result.append(choices.index(ids[j]) if ids[j] in choices else -1)
    return result


def load(a):
    if a.layout=='postbass':
        return a.builder.teacher,[v[:,:a.steps].contiguous() for v in a.builder.bases]
    return build(a)


@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    tok=CachedTokenizer(a.tok)
    m,q=load(a)
    plan=json.loads(a.fixture.read_text())
    rows=[]
    private=[]
    for cell in plan['cells']:
        field,style,count,gap,var,n=cell
        items=[]
        options=[]
        records=[]
        for i in range(n):
            r=family(tok,field,i,plan['seed'] if style!='cal' else 151102,style,count,gap,var)
            tests=questions(tok,r,style,plan.get('four',False))
            if i<plan.get('open',0):
                options.extend(tests[:4])
            items.extend(tests)
            records.append(dict(i=i,task=field,kind=style,load=count,gap=gap,var=var,
                                first=r['first'],length=len(r['v'][0])))
            private.append([cell[:5],i,r['h'],r['q'],r['v']])
        scores=score(m,q,items,a.device,batch=48)
        free=greedy(m,q,options,a.device,archive=private) if options else []
        for i,row in enumerate(records):
            row.update(scores=scores[8*i:8*i+8],greedy=free[4*i:4*i+4])
            rows.append(row)
        print(field,style,count,gap,n,round(time.monotonic()-start,2),flush=True)
    with a.output.with_suffix('.inputs').open('x') as f:
        json.dump(private,f)
    save(a,start,dict(seed=plan['seed'],rows=rows))


if __name__=='__main__':
    main()
