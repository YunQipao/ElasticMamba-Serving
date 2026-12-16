"""Single-context fixed offline requests. Excludes quality warm-up from steady-state peaks."""
import time
import gc
import torch
from .phase15_binding import setup,save
from .phase17_engine import Session,build,quantize,unpack
from .phase16_profile import stamp,external


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def sample(e,ids,n,graph):
    a=clock()
    e.reset(ids[:,:n])
    b=clock()
    for col in ids[:,n:].T:
        if graph:
            e(col)
        else:
            e.call(col[:,None].contiguous())
    c=clock()
    return [(b-a)*1000,(c-b)*1000/(ids.size(1)-n),(c-a)*1000]


def small(e,kind):
    # A single representative layer on synthetic data. Does not apportion a request.
    tier=e.m.backbone.layers[0].mixer.tier
    block=e.cache.key_value_memory_dict[0]
    x=torch.randn(len(e.x),1,tier.in_weight.size(1),device='cuda')
    tests={'layer':lambda:tier.step(x,*block)}
    if kind in ('i4','i8','e4'):
        v=unpack(kind,*block[1:])
        tests['encode']=lambda:quantize(v,kind)
        tests['decode']=lambda:unpack(kind,*block[1:])
    out={}
    for name,fn in tests.items():
        fn()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(5):
            g.replay()
        start=stamp()
        for _ in range(100):
            g.replay()
        end=stamp()
        end.synchronize()
        out[name]=start.elapsed_time(end)*10
        del g
    return out


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,info=build(a)
    cont=[external()]
    lifetime=torch.cuda.max_memory_allocated()
    rows=[]
    cap=[]
    eos=[]
    run=int(a.mode[-1])
    modes=['f32','f16','sq88','rp','sq48','i4','i8','sq41r'] if a.role.endswith('full') else (['f32','f16','i8','sq88g','i4'] if a.role.endswith('native') else ['f32','i8','i4'])
    if run==2:
        modes=modes[::-1]
    if run==3:
        modes=modes[2:]+modes[:2]
    if not all(v['pass'] for v in info['gates']):
        modes=[]
    for k in modes:
        for b in ((1,4,8,16,32) if k in ('f32','f16') and not a.role.endswith('bass') else ((1,16,32) if k in ('f32','sq88','rp') else (16,))):
            cont.append(external())
            if any(cont):
                break
            gc.collect()
            torch.cuda.empty_cache()
            mem0=torch.cuda.memory_allocated()
            tic=clock()
            e=Session(m,k,b)
            setup_s=clock()-tic
            gate=e.gate(steps=33)
            assert gate['finite'] and not gate['neq'] and not gate['restart']
            parts=small(e,k)
            shapes=[(128,32)]
            if b==16 and k in ('f32','f16') and not (k=='f16' and not a.role.endswith('full')):
                from .phase17_tasks import generation
                import json
                g,_,wall=generation(e,a.tok,json.loads(a.fixture.read_bytes()))
                eos.append(dict(k=k,counts=[v['length'] for v in g],hit=sum(v['eos'] for v in g),
                                correct=sum(v['correct'] for v in g),wall=wall))
            if b==1 and k in ('f32','f16'):
                shapes.append((128,512))
            if b==16 and k in ('f16','f32','sq88','rp'):
                shapes.extend([(512,128),(2048,32)])
            for n,count in shapes:
                ids=torch.randint(1009,(b,n+count),generator=torch.Generator().manual_seed(17001)).cuda()
                cold=sample(e,ids,n,True)
                alloc=torch.cuda.memory_allocated()
                lifetime=max(lifetime,torch.cuda.max_memory_allocated())
                torch.cuda.reset_peak_memory_stats()
                g=[]
                u=[]
                for j in range(3):
                    if j==1:
                        u.append(sample(e,ids,n,False))
                    g.append(sample(e,ids,n,True))
                rows.append(dict(k=k,b=b,prefix=n,steps=count,gate=gate,cost=e.cost,
                    graph=g,eager=u,cold=cold,setup_s=setup_s,micro_us=parts,
                    init=mem0,ready=alloc,peak=torch.cuda.max_memory_allocated(),
                    reserve=torch.cuda.max_memory_reserved()))
                print(k,b,n,g[-1],flush=True)
                del ids
            size=e.cost['total']
            del e
            cont.append(external())
        if run==1 and not any(cont):
            # Cache-only 512 MiB limit. Test actual last feasible B with fixed Graph request.
            budget=512*1024**2
            last=budget//size
            torch.cuda.empty_cache()
            e=Session(m,k,last)
            ids=torch.randint(1009,(last,160),generator=torch.Generator().manual_seed(17001)).cuda()
            sample(e,ids,128,True)
            actual=e.cost['total']*last
            assert actual<=budget<actual+e.cost['total']
            cap.append(dict(k=k,maximum=last,allocated=actual,finite=bool(torch.isfinite(e.y).all())))
            del e,ids
            cont.append(external())
    save(a,t,dict(**info,rows=rows,contenders=cont,eos=eos,cap=cap,lifetime=max(lifetime,torch.cuda.max_memory_allocated())))


if __name__=='__main__':
    main()
