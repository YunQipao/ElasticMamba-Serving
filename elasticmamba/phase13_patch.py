"""Within-checkpoint boundary patches and fixed-trajectory transported-state interventions."""
import time, random
import torch
from .phase7_cache import Cache, cached_forward
from .phase13_transfer import setup, build, make, save
from .checkpoint_gate import fp32_distance, passes


def patch(model,bases,r,device):
    n=len(model.layers)
    rng=random.Random(78131+r['i'])
    layers=set(rng.sample(range(n),n//3))
    x=torch.tensor([r[h] for h in 'ABU'],device=device)
    cut=r['end']
    _,written=cached_forward(model,x[:,:cut],bases=bases)
    trace={}
    _,pre=cached_forward(model,x[:,cut:],written,bases=bases,capture_trace=trace)
    # Condition on A's actual suffix dynamics, remove just its inherited state contrast.
    # Remaining difference includes changed writes, transitions, convolution and upstream layers.
    groups=['A','B','ssm','conv','early','mid','late','random','noise','U','carry','remainder']
    def variants(caches,write=False):
        result=[]; norms=[]
        for i,l in enumerate(caches):
            a,b,u=l.state
            ca,cb,cu=l.conv
            delta=b-a
            factor=trace[i][3][0].sum(0).exp()[:,None,None]
            transported=factor*(written[i].state[1]-written[i].state[0])
            noise=torch.randn_like(delta)
            noise=noise*(delta.norm()/noise.norm().clamp_min(1e-20))
            group=i*3//n
            mats=[a,b,b,a]+[b if group==g else a for g in range(3)]+[b if i in layers else a,a+noise,u]
            convs=[ca,cb,ca,cb]+[cb if group==g else ca for g in range(3)]+[cb if i in layers else ca,ca,cu]
            if not write:
                mats.extend([a+transported,b-transported]);convs.extend([ca,cb])
                norms.append(torch.stack([(written[i].state[1]-written[i].state[0]).norm(),
                    delta.norm(),transported.norm(),(delta-transported).norm(),factor.mean(),
                    (noise.norm()-delta.norm()).abs()/delta.norm().clamp_min(1e-12)]))
            result.append(Cache(torch.stack(convs),torch.stack(mats)))
        return result,norms
    post,norms=variants(pre)
    ww,_=variants(written,True)
    _,wp=cached_forward(model,x[:1,cut:].expand(10,-1),ww,bases=bases)
    combined=[Cache(torch.cat([l.conv,m.conv]),torch.cat([l.state,m.state])) for l,m in zip(post,wp)]
    k=len(combined[0].state)
    q=torch.tensor([r['Q']],device=device).expand(k,-1)
    out,qcache=cached_forward(model,q,combined,bases=bases)
    ref,_=cached_forward(model,torch.cat([x[:2],q[:2]],1),bases=bases)
    check=fp32_distance(out[:2],ref)
    donor=fp32_distance(out[12:14],out[:2])
    # First token then teacher-force the preceding token for two-token alternatives.
    scores=out.log_softmax(-1)[:,[r['a'][0],r['b'][0]]]
    if len(r['a'])==2:
        options=torch.tensor([r['a'],r['b']],device=device).repeat(k,1)
        cache=[Cache(l.conv.repeat_interleave(2,0),l.state.repeat_interleave(2,0)) for l in qcache]
        out2,_=cached_forward(model,options[:,:1],cache,bases=bases)
        scores=(scores+out2.log_softmax(-1).gather(-1,options[:,1:]).view(k,2))*.5
    assert len(r['a'])<=2
    margins=(scores[:,0]-scores[:,1]).tolist()
    return dict(i=r['i'],task=r['task'],gap=r['gap'],load=r['load'],
                pre=dict(zip(groups,margins[:12])),write=dict(zip(groups,margins[12:])),
                norms=torch.stack(norms).reshape(3,-1,6).mean(1).tolist(),
                gate=check,donor=donor,valid=passes(check) and passes(donor))


@torch.inference_mode()
def main():
    start=time.monotonic();a=setup();model,bases=build(a)
    rows=[]
    for task in ('color','number'):
        for gap in (32,128):
            for i in range(8):
                rows.append(patch(model,bases,make(a.tok,task,i,4,gap),a.device))
            print(task,gap,sum(r['valid'] for r in rows),time.monotonic()-start,flush=True)
    save(a,start,dict(rows=rows))
if __name__=='__main__':main()
