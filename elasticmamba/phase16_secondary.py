"""Intervention, precision controls and timing receipts."""
import sys
from pathlib import Path
import numpy as np
from .phase16_stats import read, write, ci, rho, behavior, residual


def term(p):
    rows=read(p/'terminal/terminal_Pfull.json')['rows']
    features=read(p/'trace/trace_Pfull.json')['rows']
    out=dict(gates=[[r['n'],r['i'],r['ok'],r['g']['relative_l2'],r['zero']['relative_l2']] for r in rows])
    for n in (32,64):
        valid=[r['delta'] for r in rows if r['n']==n and r['ok']]
        if not valid:continue
        data=np.concatenate(valid)
        for i,k in enumerate(['f16','proj']):
            y=np.abs(data[:,:,i]).mean(0).ravel()
            def corr(field,method):
                v=np.concatenate([r[field] for r in features if r['n']==n and r['k']==method and r['split']=='discovery'])
                return rho(v,y)
            out[k+str(n)]=dict(n=len(data),mean_abs=y.mean(),by_layer=y.reshape(3,-1).mean(1).tolist(),
                         mean_signed=data[:,:,i].mean(),rho={j:corr(j,'once' if j in ('state','sv','tail') else k)
                         for j in ['state','sv','tail','pred','read','error']})
    return out


def op(p):
    source=read(p/'op2/op_Pfull.json')
    out=dict(version=source['version'],op=source['op'],checks=[r['g'] for r in source['rows'] if r['g']])
    for k in ['f32','f16','b16']:
        for field in ['color','number']:
            data=np.concatenate([r['s'] for r in source['rows'] if r['field']==field and r['k']==k])
            out[k+field]=ci((((data[:,:,0]-data[:,:,1])*[1,-1,-1,1])>0).mean(1))
    return out


def control(p):
    data=read(p/'control/ctrl_Pfull.json')
    out={}
    test=behavior(p/'af/a256_Pfull.json')
    for field in test:
        s=np.stack([r['s'] for r in data['rows'] if r['field']==field and r['seed']==161201])
        z=(s[:,:,0]-s[:,:,1])*[1,-1,-1,1,1,-1,1,-1,1,-1]
        ref=test[field][:len(z)]
        out[field]=dict(n=len(z),delta=ci(residual(z)-residual(ref)),
                        flips=int(((z>0)!=(ref>0)).sum()),means=(z>0).mean(0).tolist(),
                        single=ci((z[:,:4]>0).mean(1)),all4=(z[:,:4]>0).all(1).mean())
    return out


def bench(p):
    out={}
    for f in p.glob('bench/bench_*.json'):
        x=read(f)
        for r in x['rows']:
            k='_'.join(map(str,[x['role'],r['k'],r['mode'],r['b']]))
            v=np.median(r['times_ms'],0)
            out[k]=dict(**r,ms=v.tolist(),fixed_positions_per_sec=32*r['b']*1000/v[-1],
                        contenders=x['contenders'])
    return out


if __name__=='__main__':
    p=Path(sys.argv[1])
    e=Path('research/phase16/evidence')
    for name,f,gate in [('terminal',term,'terminal/terminal_Pfull.json'),
                        ('official',op,'op2/op_Pfull.json'),('control',control,'control/ctrl_Pfull.json'),
                        ('profile',bench,'bench/bench_Pfull.json')]:
        if (p/gate).is_file() and (name!='control' or (p/'af/a256_Pfull.json').is_file()):
            write(e/(name+'.json'),f(p))
