"""Self-conditioned continuation, with an unrelated first key and a length-matched sham."""
import time
import torch
from .phase15_binding import setup, save, CachedTokenizer, family, encode
from .phase17_engine import build, Session


def turns(e, tok, field, seed, n):
    dot=encode(tok,'.')
    fill=encode(tok,' A copy of the record was kept on the desk.'*24)
    rows=[]
    step=len(e.x)//8
    assert len(e.x)==step*8 and n%step==0
    to=lambda v:torch.tensor(v,dtype=torch.long,device='cuda')
    for j in range(0,n,step):
        items=[]
        for i in range(j,j+step):
            v=family(tok,field,i,seed,'base',4,6,1)
            first=2+i%2
            cue=v['start']+v['key'][first]+v['end']
            assert v['v'][first] not in v['v'][:2]
            for h in v['h']:
                for q in v['q']:
                    for label in v['v'][:2]:
                        items.append((h,fill[:32]+cue,v['v'][first],dot+q,label))
        h,a,x,b,y=[to(r) for r in zip(*items)]
        steps=a.size(1)+x.size(1)+b.size(1)+y.size(1)-1
        assert x.size(1)==y.size(1)
        common=dict(i=j,pre=h.size(1),steps=steps)
        for real in (False,True):
            e.reset(h)
            score=[]
            if real:
                for col in a.T:
                    logits=e(col)
                first_out=[]
                for _ in range(x.size(1)):
                    code=logits.argmax(-1)
                    first_out.append(code)
                    logits=e(code)
                first_out=torch.stack(first_out,1).view(step,2,4,-1)
                assert torch.equal(first_out,first_out[:,:,:1].expand_as(first_out))
                hit=(first_out[:,:,0]==x.view(step,2,4,-1)[:,:,0]).all(-1).tolist()
            else:
                blank=to(fill[:a.size(1)+x.size(1)])
                assert len(blank)==a.size(1)+x.size(1)
                for col in blank:
                    e(col.expand(len(e.x)))
                hit=[]
            for col in b.T:
                logits=e(col)
            for t,col in enumerate(y.T):
                score.append(logits.log_softmax(-1).gather(1,col[:,None]))
                if t+1<y.size(1):
                    logits=e(col)
            rows.append(dict(**common,field=field+('Turn' if real else 'Sham'),first=hit,
                             s=torch.stack(score).mean(0).view(-1,4,2).tolist()))
    return rows


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    m,info=build(a)
    assert all(g['pass'] for g in info['gates'])
    kinds={'Pfull':['f32','f16','rp','sq48','i4'],'Pnative':['i8','sq88g'],'Pbass':['i8']}
    tok=CachedTokenizer(a.tok)
    seed,n=171701,32
    rows=[]
    for k in kinds[a.role.split('_')[1]]:
        e=Session(m,k,32)
        gate=e.gate(steps=33)
        assert gate['finite'] and not gate['neq'] and not gate['restart']
        obs=[]
        for field in ('color','number'):
            obs.extend(turns(e,tok,field,seed,n))
            print(k,field,'done',flush=True)
        rows.append(dict(kind=k,cost=e.cost,gate=gate,rows=obs))
        del e
        torch.cuda.empty_cache()
    save(a,tic,dict(**info,rows=rows,seed=seed,n=n,reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
