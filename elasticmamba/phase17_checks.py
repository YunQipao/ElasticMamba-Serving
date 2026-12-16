"""Deliberate cast against explicit unpack/update/repack, plus batch row independence."""
import time
import torch
from .phase15_binding import setup,save
from .phase17_engine import build,Session,quantize,unpack,select,cache_for
from .cuda_screen import snapshot
from .checkpoint_gate import fp32_distance,passes


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,info=build(a)
    checks={}
    x=torch.randint(1009,(4,49),device='cuda')
    x[1,:25]=x[0,:25]
    x[3]=x[0]
    for k in ['i4','i8','e4','i2']:
        s=torch.randn(4,32,64,128,device='cuda')
        enc=quantize(s,k)
        z=unpack(k,*enc)
        if k in ('i4','i8'):
            target=(s/enc[1]).round().clamp(-7 if k=='i4' else -127,7 if k=='i4' else 127)*enc[1]
        elif k=='i2':
            target=((s-enc[2].float())/enc[1].float()).round().clamp(0,3)*enc[1].float()+enc[2].float()
        else:
            target=s.to(torch.float8_e4m3fn).float()
        checks[k]=bool(torch.equal(z,target))
    rows=[]
    for k in ['f32','f16','bf','i4','i8','sq48','sq88g','rp']:
        e=Session(m,k,4)
        g=e.gate()
        e.reset(x[:,:25])
        outputs=[e(v).clone() for v in x[:,25:].T]
        orig=snapshot(e.cache)
        # Diverge sibling one after a shared prefix, using a fresh reset.
        x2=x.clone()
        x2[1,25:]=123
        e.reset(x2[:,:25])
        changed=[e(v).clone() for v in x2[:,25:].T]
        same=all(torch.equal(u[[0,2,3]],v[[0,2,3]]) for u,v in zip(outputs,changed))
        assert not torch.equal(outputs[-1][1],changed[-1][1])
        dup=all(torch.equal(y[0],y[3]) for y in outputs)
        diffs=[]
        if k in ['f32','f16','bf']:
            select(m,'f32')
            c=cache_for(m,4,49)
            m(x[:,:25].contiguous(),inference_params=c,num_last_tokens=1)
            c.seqlen_offset=25
            dtype={'f32':torch.float32,'f16':torch.float16,'bf':torch.bfloat16}[k]
            def cast():
                for conv,state in c.key_value_memory_dict.values():
                    state.copy_(state.to(dtype))
            cast()
            for u,v in zip(outputs,x[:,25:].T):
                y=m(v[:,None].contiguous(),inference_params=c,num_last_tokens=1).logits[:,0]
                diffs.append(fp32_distance(y,u))
                cast()
            for f,r in zip(orig,snapshot(c)):
                for u,v in zip(f,r):
                    diffs.append(fp32_distance(u.float(),v.float()))
        rows.append(dict(k=k,gate=g,independent=same,duplicate=dup,n=len(diffs),
                         failed=sum(not passes(u) for u in diffs),maximum=max([u['relative_l2'] for u in diffs] or [0.])))
        print(rows[-1],flush=True)
        del e,orig
    save(a,t,dict(**info,rows=rows,codec=checks))


if __name__=='__main__':
    main()
