"""Isolated reference-only timing. No speed claim against optimized kernels."""
import gc
import subprocess
import torch
import time
from .phase15_binding import setup, load, save
from .phase7_cache import cached_forward
from .phase16_core import Engine, step, costs
from .phase16_run import sizes


def external():
    data=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    # Driver PIDs can be in the parent namespace. An allocated process contributes one.
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated()>0
    count=len({int(x) for x in data.splitlines() if x.strip().isdigit()})
    return count-1 if count else -1


def stamp():
    ev=torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


@torch.inference_mode()
def main():
    t=time.monotonic()
    a=setup()
    m,q=load(a)
    del a.builder
    gc.collect()
    torch.cuda.empty_cache()
    rows=[]
    cont=[external()]
    assert cont[0]==0
    weight=sizes(list(m.buffers())+list(m.parameters()))
    for b in (1,16):
        inp=torch.randint(0,30000,(b,160),device=a.device)
        for k in (['f32','f16'] if a.role.endswith('full') else ['f32']):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.monotonic()
            _,cache=cached_forward(m,inp[:,:128],bases=q)
            before=torch.cuda.memory_allocated()
            e=Engine(m,q,cache,k)
            del cache
            torch.cuda.synchronize()
            ready=time.monotonic()-start
            live=torch.cuda.memory_allocated()
            cold=torch.cuda.max_memory_allocated()
            for mode in ['eager','graph']:
                times=[]
                torch.cuda.reset_peak_memory_stats()
                for j in range(4):
                    start=stamp()
                    _,cache=cached_forward(m,inp[:,:128],bases=q)
                    pf=stamp()
                    e.reset(cache)
                    del cache
                    first=stamp()
                    for col in inp[:,128:].T:
                        if mode=='graph':e(col)
                        else:step(m,q,e.buf,k,col)
                    end=stamp()
                    end.synchronize()
                    if j:
                        times.append([start.elapsed_time(pf),pf.elapsed_time(first),start.elapsed_time(first),
                                      first.elapsed_time(end)/32,start.elapsed_time(end)])
                rows.append(dict(b=b,k=k,mode=mode,times_ms=times,ready_s=ready,live=live,initial=before,
                                 cold=cold,payload=costs(e.buf),peak=torch.cuda.max_memory_allocated(),
                                 reserved=torch.cuda.max_memory_reserved()))
                cont.append(external())
                print(b,k,mode,max(cont),flush=True)
            del e
    save(a,t,dict(weights=weight,basis_bytes=sizes(q or []),rows=rows,contenders=cont))


if __name__=='__main__':
    main()
