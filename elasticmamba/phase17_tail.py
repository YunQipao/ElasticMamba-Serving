"""Post-hoc independent long articles, explicit reset of the entire model at the midpoint."""
import time
import torch
from .phase15_binding import setup,save
from .phase17_engine import build,Session
from .phase17_text import cohort


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    m,info=build(a)
    x,articles,digest=cohort(a,True,'validation')
    rows=[]
    if all(v['pass'] for v in info['gates']):
        for k in ['f32','f16','once','reset']:
            e=Session(m,'f16' if k=='f16' else 'f32',len(x))
            gate=e.gate()
            assert not gate['neq'] and not gate['restart'] and gate['finite']
            e.reset(x[:,4096:4128] if k=='reset' else x[:,:32])
            if k=='once':
                for _,state in e.cache.key_value_memory_dict.values():
                    state.copy_(state.half())
            for start in range(4096 if k=='reset' else 0,8192,1024):
                vals=[]
                for t in range(start+32,start+1056):
                    vals.append(-e(x[:,t]).log_softmax(-1).gather(1,x[:,t+1:t+2]))
                nll=torch.cat(vals,1).mean(1).tolist()
                rows.append(dict(k=k,begin=start,gate=gate,nll=nll))
                print(k,start,sum(nll)/len(nll),flush=True)
            del e
            torch.cuda.empty_cache()
    save(a,tic,dict(**info,rows=rows,docs=articles,digest=digest))


if __name__=='__main__':
    main()
