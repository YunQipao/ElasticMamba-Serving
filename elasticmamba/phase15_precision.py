"""One static cache boundary only. The computation on both sides remains FP32."""
import torch,time,json
from .phase15_binding import setup,save,load,CachedTokenizer,family
from .phase7_cache import Cache,cached_forward
from .checkpoint_gate import fp32_distance,passes

def stored(m,cache,reduce=False):
    saved=[];decoded=[]
    for layer,c in zip(m.layers,cache):
        w=layer.width
        x=c.conv[:,:w].clone(memory_format=torch.contiguous_format)
        b=c.conv[:,w:].contiguous().to(torch.float16 if reduce else torch.float32)
        state=c.state.contiguous().to(b.dtype)
        saved.extend([x,b,state])
        decoded.append(Cache(torch.cat((x,b.float()),1),state.float()))
    n=sum(x.untyped_storage().nbytes() for x in saved)
    assert n==sum(x.numel()*x.element_size() for x in saved)
    return decoded,n//len(x)

def same(a,b):
    return all(torch.equal(x.conv,y.conv) and torch.equal(x.state,y.state) for x,y in zip(a,b))

def clone(c):
    return [Cache(x.conv.clone(),x.state.clone()) for x in c]

@torch.inference_mode()
def main():
    a=setup();start=time.monotonic()
    m,q=load(a);tok=CachedTokenizer(a.tok)
    rows=[]
    for task in ['color','number']:
        for j in range(0,24,4):
            r=[family(tok,task,i,152201,'base',4,6,1) for i in range(j,j+4)]
            def to(x):return torch.tensor(x,device=a.device)
            h=to([x for rec in r for x in rec['h']])
            _,state=cached_forward(m,h,bases=q)
            pristine=clone(state)
            compact,n=stored(m,state,a.role.endswith('full'))
            _,raw=stored(m,state)
            gates=[]
            scores=[]
            for k in [0,1,0]:
                cue=to([rec['q'][k] for rec in r for _ in range(2)])
                inp=torch.cat((h,cue),1)
                y,one=cached_forward(m,inp,bases=q)
                z,split=cached_forward(m,cue,clone(state),bases=q)
                direct=m(inp,positions=inp.new_full((len(inp),),inp.shape[1]-1),bases=q)
                gates.append(fp32_distance(y,direct));gates.append(fp32_distance(z,direct))
                for u,v in zip(split,one):
                    gates.append(fp32_distance(u.conv,v.conv))
                    gates.append(fp32_distance(u.state,v.state))
                # Both alternatives are scored to completion, on independent branches.
                actual=[]
                for base in [state,compact]:
                    vals=[]
                    for alt in (0,1):
                        tgt=to([rec['v'][alt] for rec in r for _ in range(2)])
                        logits,branch=cached_forward(m,cue,clone(base),bases=q)
                        parts=[]
                        for i in range(tgt.size(1)):
                            if i:logits,branch=cached_forward(m,tgt[:,i-1:i],branch,bases=q)
                            parts.append(logits.log_softmax(-1).gather(-1,tgt[:,i:i+1]))
                        vals.append(torch.cat(parts,1).mean(-1))
                    actual.append(torch.stack(vals,-1))
                scores.append(torch.stack(actual))
            assert same(pristine,state) and torch.equal(scores[0],scores[2])
            s=torch.stack(scores[:2],2).reshape(2,len(r),4,2).transpose(0,1)
            rows.append(dict(task=task,i=j,n=len(r),stored=n,raw=raw,scores=s.tolist(),
                   comparisons=len(gates),failed=sum(not passes(z) for z in gates),
                   max_abs=max(z['max_abs'] for z in gates),rel=max(z['relative_l2'] for z in gates),
                   branch_isolated=True))
            print(task,j,rows[-1]['failed'],n,flush=True)
    save(a,start,dict(rows=rows,seed=152201))

if __name__=='__main__':main()
