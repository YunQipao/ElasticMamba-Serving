"""Local write-window interventions at the recurrent output, before D/gate/norm."""
import time
import torch
from .phase13_position import fixed
from .phase13_transfer import setup, build, save, pack, scores
from .checkpoint_gate import passes, fp32_distance


def contrast(x, start, query, t):
    # Every row uses its own read trajectory. Swapping only the four writes uses
    # the other history with the same candidate prefix in the same physical model.
    w = slice(start,start+4)
    h = slice(query,t+1)
    g = x.log_a.double().cumsum(1)
    d = (g[:,h,None]-g[:,None,w]).exp().to(x.x.dtype)
    b,c,u = x.b[:,w],x.c[:,h],x.x[:,w]
    def read(b,u):
        return torch.einsum('btjh,btj,bjhp->bthp', d, c@b.transpose(-1,-2), u)
    # Half-way to the companion history under the receiver's read path.
    delta = .5*(read(b.roll(2,0),u.roll(2,0))-read(b,u))
    last = delta[:,-1]
    stat = torch.stack([(b.norm(dim=-1)*u.flatten(2).norm(dim=-1)).mean(),
                        d[:,-1].mean(), (c[:,-1:]@b.transpose(-1,-2)).abs().mean(),
                        last.flatten(1).norm(dim=-1).mean(), delta.flatten(1).norm(dim=-1).mean()])
    return delta,stat


def probe(m,q,row,device,all_depths=False):
    ids,pos,y=pack([row],['A','B'],device)
    q0=len(row['A'])
    t=q0+len(row['Q'])-1
    taps=[len(m.layers)*k//4-1 for k in range(1,5)]
    if all_depths:
        taps=list(range(len(m.layers)))
    store={}
    def record(x,k):
        store[k]=contrast(x,row['j'],q0,t)
    ref=m(ids,bases=q,positions=pos,observed={k:lambda x,k=k:record(x,k) for k in taps})
    def inject(x,k):
        dx=store[k][0]
        result=torch.zeros_like(x.x)
        result[4:8,t]=dx[:,-1]
        result[8:12,q0:t+1]=dx
        z=torch.randn_like(dx)
        length=lambda a:a.square().sum((-1,-2),keepdim=True).sqrt()
        result[12:,q0:t+1]=z*(length(dx)/length(z).clamp_min(1e-20))
        return result
    z=m(ids.repeat(4,1),bases=q,positions=pos.repeat(4,1),
        intervene={k:lambda x,k=k:inject(x,k) for k in taps})
    gate=fp32_distance(z[:4],ref)
    p=scores(z,y.repeat(4,1),4)
    return dict(i=row['i'],task=row['task'],gap=row['gap'],gate=gate,valid=passes(gate),
                trace=torch.stack([store[k][1] for k in taps]).tolist(),
                logp=p.tolist())


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=build(a)
    out=[]
    dense=a.mode=='all_depths'
    for task in ('color','number'):
        for gap,on,wrap in [(32,1,0),(128,1,0),(32,0,0),(32,1,1)]:
            if dense and (gap!=32 or not on or wrap):
                continue
            for i in range(16):
                r=fixed(a.tok,task,i,gap,on,on,seed=135601,paraphrase=wrap,disjoint=True)
                out.append(dict(on=on,wrap=wrap,**probe(m,q,r,a.device,dense)))
            print(task,gap,on,wrap,sum(r['valid'] for r in out),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=out))


if __name__=='__main__':
    main()
