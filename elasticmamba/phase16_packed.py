"""Cost screen using the existing Phase 12 Packed executor and its four-slot Conv ring."""
import sys
import gc
import time
import torch
from .phase15_binding import setup,load,save,CachedTokenizer
from .phase12_packed import prepare,Layout,Order,build_native,packed_variant,projected_tier,compare_reference
from .phase16_run import inputs,sizes
from .phase16_profile import external
from .phase7_native_language import sha256
from .cuda_screen import benchmark,cache_for,request,compare_values


def mixed(base):
    class Mixed(base):
        def allocate(self,hidden):
            conv,state=super().allocate(hidden)
            return (conv[:,:self.width].clone(memory_format=torch.contiguous_format),
                    conv[:,self.width:].contiguous().half(),state.half())

        def _apply_step(self,fn,hidden,x,bc,state):
            conv=torch.cat([x,bc.float()],1)
            result=fn(hidden,conv,state)
            x.copy_(conv[:,:self.width])
            bc.copy_(conv[:,self.width:])
            return result

        def prefill(self,hidden,x,bc,state):
            return self._apply_step(super().prefill,hidden,x,bc,state)

        def step(self,hidden,x,bc,state):
            return self._apply_step(super().step,hidden,x,bc,state)
    return Mixed


def only_state(base):
    class Compact(base):
        def allocate(self,hidden):
            conv,state=super().allocate(hidden)
            return conv,state.half()
    return Compact


def quality(model,tok):
    rows=[]
    for field in ['color','number']:
        for j in range(0,8,2):
            h,x,tgt=inputs(tok,field,162201,j,2,32,'base')
            cache=cache_for(model,len(h),h.size(1)+x.size(1)+2)
            model(h,inference_params=cache,num_last_tokens=1)
            cache.seqlen_offset=h.size(1)
            vals=[]
            for i,col in enumerate(torch.cat([x,tgt[:,:-1]],1).T):
                logits=model(col[:,None].contiguous(),inference_params=cache,num_last_tokens=1).logits[:,0]
                if i>=x.size(1)-1:
                    idx=i-x.size(1)+1
                    vals.append(logits.log_softmax(-1).gather(1,tgt[:,idx:idx+1]))
            s=torch.cat(vals,1).mean(1).reshape(-1,4,2)
            rows.append(dict(field=field,lo=j,s=s.tolist()))
            del cache
    return rows


@torch.inference_mode()
def main():
    t=time.monotonic()
    a=setup()
    sys.path.insert(0,str(a.history))
    from phase3b0r_packed import PackedMixer
    m,q=load(a)
    del a.builder
    tok=CachedTokenizer(a.tok)
    base,source=prepare(a.model)
    shapes=[Layout(source.heads,source.head_dim,source.groups,l.rank) for l in m.layers]
    order=Order((tuple(range(source.heads)),),(tuple(range(source.state_dim)),))
    model=base if m.layers[0].rank==128 else build_native(base,source,shapes,[order]*len(shapes))
    for i,(target,l) in enumerate(zip(model.backbone.layers,m.layers)):
        target.mixer.in_proj.weight.copy_(l.w_in)
        target.mixer.conv1d.weight.copy_(l.w_conv)
        target.mixer.conv1d.bias.copy_(l.conv_bias)
        if q is not None:target.mixer.register_buffer('phase10_basis',q[i])
    del base
    fp=packed_variant(model,PackedMixer if q is None else projected_tier(PackedMixer))
    sample=torch.randint(1009,(2,37),generator=torch.Generator().manual_seed(10451)).cuda()
    gates=[]
    for n,split in [(17,12),(37,29)]:
        z=sample[:,:n]
        g=compare_reference(fp,m,q,z,split)
        gates.append(g)
        if q is None:gates.append(compare_values(request(fp,z,split),request(model,z,split)))
    ok=all(x['pass'] for x in gates)
    print('FP32',ok,flush=True)
    candidate=mixed(PackedMixer) if a.mode in ('mixed','halftimed') else None
    if a.mode=="stateonly":candidate=only_state(PackedMixer)
    use=packed_variant(model,candidate) if candidate else fp
    del fp,model,m
    gc.collect()
    torch.cuda.empty_cache()
    results=[]
    quality_rows=quality(use,tok) if ok else []
    cont=[external()]
    if ok and a.mode!='probe' and all(v==0 for v in cont):
        for b in [1,16]:
            ids=torch.randint(1009,(b,160),generator=torch.Generator().manual_seed(10451)).cuda()
            value=benchmark(use,ids,128,3)
            del value['peak_scope']
            results.append(dict(b=b,**value))
            cont.append(external())
            print('Graph',b,value['graph_pass'],flush=True)
    save(a,t,dict(packed=sha256(a.history/'phase3b0r_packed.py'),gates=gates,ok=ok,contenders=cont,
                  quality=quality_rows,results=results,unique=sizes(list(use.parameters())+list(use.buffers()))))


if __name__=='__main__':
    main()
