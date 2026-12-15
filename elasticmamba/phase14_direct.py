"""D4 full recomputation after split-call reference gate failures."""
import time
import torch

from .phase14_rescue import directions, histories, masks, patches
from .phase14_pairs import CachedTokenizer, make_case, model
from .phase13_transfer import setup, save
from .checkpoint_gate import passes, fp32_distance


def exact(m,q,r,groups,device,*,focused=False,reference=None):
    prompt=torch.tensor(histories(r),device=device)
    y=prompt.new_tensor([r['a'],r['b']])
    width=12 if focused else 24
    n=y.shape[1]
    t=prompt.shape[1]-1
    nb=2 if n>1 else 1
    pos=torch.arange(t,t+n,device=device).expand(width*nb,-1)
    def batch(rows):
        return torch.cat([rows.repeat_interleave(nb,0),y[:nb,:-1].repeat(width,1)],1)
    ids=batch(prompt.repeat(width//6,1))
    d={}
    def capture(tr,k):
        # Ignore the teacher-forced answer suffix for the local frozen direction.
        from .phase5_reference import Trace
        s=Trace(*(x[:6*nb:nb,:t+1] for x in (tr.x,tr.b,tr.c,tr.log_a,tr.u,tr.z)))
        d[k]=directions(s,r)
    ref=m(ids,bases=q,positions=pos,observed={k:lambda tr,k=k:capture(tr,k)
                                              for k in range(len(m.layers))})
    edits,tags,norms,unit=patches(torch.stack(list(d.values())),groups)
    if focused:
        names=['all.total.'+k for k in ('rival','unrelated','noise')]
        v=edits[[tags.index(k) for k in names]]
        assert unit>0
        calibrated=v if reference is None else v*(reference/unit)
        edits=torch.cat([edits[:3],v,calibrated])
        tags=tags[:3]+names+['common.'+k for k in ('rival','unrelated','noise')]
    gate=[]
    sc=[]
    for lo in range(0,len(edits),width-3):
        chunk=edits[lo:lo+width-3]
        delta=edits.new_zeros(width,*edits.shape[1:])
        delta[3:3+len(chunk)]=chunk
        rows=prompt[:1].expand(width,-1).clone()
        rows[:3]=prompt[:3]
        if not lo:
            rows[3:6]=prompt[:3]
        delta=delta.repeat_interleave(nb,0)
        def inject(tr,k):
            z=torch.zeros_like(tr.x)
            z[:,t]=delta[:,k]
            return z
        z=m(batch(rows),bases=q,positions=pos,intervene={
            k:lambda tr,k=k:inject(tr,k) for k in range(len(m.layers))})
        gate.extend(fp32_distance(x,y0) for x,y0 in zip(z[:3*nb],ref[:3*nb]))
        z=z.reshape(width,nb,n,-1)[3:3+len(chunk)]
        sc.append(z.log_softmax(-1).expand(-1,2,-1,-1).gather(
            -1,y[None,:,:,None].expand(len(chunk),-1,-1,-1)).squeeze(-1).mean(-1))
    return dict(i=r['i'],task=r['task'],passed=all(map(passes,gate)),checks=len(gate),
                rel=max(x['relative_l2'] for x in gate),absolute=max(x['max_abs'] for x in gate),
                unit=float(unit),norms=norms.tolist(),energy=edits.flatten(1).square().sum(1).tolist(),
                scores=torch.cat(sc).tolist()),tags


@torch.inference_mode()
def main():
    from .phase14_rescue import probe
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    torch.manual_seed(144202)
    cal=torch.stack([probe(m,q,make_case(tok,t,i,144101),None,a.device)
                     for t in ('color','number') for i in range(8)]).mean(0)
    groups=masks(len(m.layers),sorted(cal.topk(4).indices.tolist()))
    print('cal',groups['cal4'],flush=True)
    out=[]
    for task,n in [('color',48),('number',48),('relation',16)]:
        for i in range(n):
            row,tags=exact(m,q,make_case(tok,task,i,144201),groups,a.device)
            out.append(row)
            if i%8==7:
                print(task,i+1,sum(r['passed'] for r in out),time.monotonic()-start,flush=True)
    save(a,start,dict(seed=144201,cal=cal.tolist(),groups=groups,labels=tags,rows=out))


if __name__=='__main__':
    main()
