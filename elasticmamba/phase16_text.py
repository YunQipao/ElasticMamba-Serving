"""Historical text screens with the same one-token engine. No text exports."""
import json
import time
from pathlib import Path
import torch
from .phase16_core import Engine, decode
from .phase15_binding import setup, load, save, CachedTokenizer, family
from .phase7_cache import cached_forward
from .phase7_native_language import sha256


def cases(bank,data,tok):
    for name in ['drop','finance']:
        for j,r in enumerate(bank[name]['cases'][:8]):
            for flip,h in enumerate(r['h']):
                for i,q in enumerate(r['q']):
                    for v in (0,1):
                        yield name,j,h+q,r['v'][v],v==(i^flip)
    for j,(_,_,p,y) in enumerate(data['lambada'][:32]):
        yield 'lambada',j,p,y,True
    for j in range(8):
        r=family(tok,'color',j,162801,'directed',4,32,1)
        for flip,h in enumerate(r['h']):
            for i,q in enumerate(r['q']):
                for v in (0,1):
                    yield 'relation',j,h+q,r['v'][v],v==(i^flip)


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    path=Path(a.fixture)
    data=json.loads(path.read_bytes())
    bankfile=Path(a.history)
    bank=json.loads(bankfile.read_bytes())
    batch=16
    ten=lambda x: torch.tensor(x,device=a.device)
    ids=ten([s[2][:96] for s in data['language_eval'][:batch]])
    _,initial=cached_forward(m,ids[:,:32],bases=q)
    pairs=list(cases(bank,data,tok))
    rows=[]
    raw={}
    assert len(pairs)%batch==0
    eos=a.tok.token_to_id('<|endoftext|>')
    assert isinstance(eos,int)
    for kind in (['f32','f16','b16','i8'] if a.role.endswith('full') else ['f32','f16']):
        e=Engine(m,q,initial,kind)
        row=dict(k=kind,cost=e.cost)
        # Compare to the FP32 path for exactly the same tokens.
        losses=[]
        traces=[]
        if kind=='f32':
            reference={}
        for i in range(32,95):
            y=e(ids[:,i])
            losses.append(-y.log_softmax(-1).gather(1,ids[:,i+1,None]))
            if i in (32,47,63,94):
                if kind=='f32':
                    reference[i]=[y.clone()]+[e.buf[j][2][:,:,:4].clone() for j in range(48)]
                else:
                    def rel(u,v):return float((u-v).norm()/v.norm())
                    traces.append(dict(n=i-31,logit=rel(y,reference[i][0]),
                                       drift=[rel(decode(v[2:])[:,:,:4],r) for v,r in zip(e.buf,reference[i][1:])]))
        row['nll']=torch.cat(losses,1).tolist()
        row['traces']=traces
        e.reset(initial)
        v=ids[:,32]
        gen=[]
        for j in range(96):
            v=e(v).argmax(-1)
            gen.append(v)
        raw[kind]=torch.stack(gen,1).tolist()
        row['free']=[]
        for seq in raw[kind]:
            n=seq.index(eos)+1 if eos in seq else len(seq)
            grams=list(zip(seq[:n-2],seq[1:n-1],seq[2:n]))
            row['free'].append([n,int(eos in seq),1-len(set(grams))/max(len(grams),1) if grams else 0])
        row['scores']=[]
        for lo in range(0,len(pairs),batch):
            group=pairs[lo:lo+batch]
            # Right padding is never scored. Initial segment ends at shortest prompt minus one.
            l=min(len(r[2]) for r in group)-1
            assert l>0
            _,s=cached_forward(m,ten([z[2][:l] for z in group]),bases=q)
            e.reset(s)
            del s
            seq=[z[2][l:]+z[3] for z in group]
            mx=max(map(len,seq))
            x=ten([s+[0]*(mx-len(s)) for s in seq])
            ls=[]
            acc=[]
            for j in range(mx-1):
                y=e(x[:,j])
                ls.append(y.log_softmax(-1).gather(1,x[:,j+1,None]))
                acc.append(y.argmax(1)==x[:,j+1])
            scores=torch.cat(ls,1).tolist()
            hits=torch.stack(acc,1).tolist()
            for t1,(name,j,ctx,v,right) in enumerate(group):
                base=len(ctx)-l-1
                row['scores'].append([name,j,len(v),sum(scores[t1][base:base+len(v)])/len(v),
                                      int(all(hits[t1][base:base+len(v)])),int(right)])
        print(kind,len(row['scores']),time.monotonic()-t,flush=True)
        rows.append(row)
        del e
        torch.cuda.empty_cache()
    with a.output.with_suffix('.inputs').open('x') as f:json.dump(raw,f)
    save(a,t,dict(rows=rows,bank=sha256(bankfile),data=sha256(path),reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
