"""Packed audit with timing eligibility evaluated on this execution path."""
import sys
from pathlib import Path
import numpy as np
from .phase16_stats import read,write


def packed(p):
    out={}
    for f in sorted(p.glob('pack*/[!_]*.json')):
        data=read(f)
        key=f.stem
        if 'results' not in data:continue
        role=key.split('_')[1]
        mode='f16' if key.startswith(('mixed','halftimed','stateonly')) else 'f32'
        r=read(next(p.glob('*/main_'+role+'.json')))
        assert data['checkpoint']==r['checkpoint']
        z=dict(gates=[b['pass'] for b in data['gates']],packed=data['packed'],unique=data['unique'],
               compare={},contenders=data['contenders'],timing=[])
        if data['ok']:
            for field in ('color','number'):
                ref=np.concatenate([v['s'] for v in r['rows'] if v['field']==field and v['kind']==mode])[:8]
                val=np.concatenate([v['s'] for v in data['quality'] if v['field']==field])
                def hit(v):return (v[:,:,0]-v[:,:,1])*[1,-1,-1,1]>0
                z['compare'][field]=dict(flips=int((hit(ref)!=hit(val)).sum()),accuracy=hit(val).mean(),
                    max_abs=float(abs(ref-val).max()),rel=float(np.linalg.norm(val-ref)/np.linalg.norm(ref)))
        for v in data['results']:
            row=dict(b=v['b'],cache=v['cache_bytes']//v['b'],gate=v['graph_pass'],
                     timed_peak=v['peak_allocated_mixed_process'],reserved=v['peak_reserved_mixed_process'],
                     lifetime=v['process_lifetime_peak_allocated_bytes'],cold=v['cold_request_ms'],
                     capture=v['capture_ms'],pool=v['graph_capture_allocator_delta_bytes'])
            for k,t in v['timing'].items():
                if not t:continue
                row[k]={j:float(np.median([a[j] for a in t])) for j in t[0]}
                row[k]['rate']=32*v['b']*1000/row[k]['request_ms']
            z['timing'].append(row)
        out[key]=z
    return out


if __name__=='__main__':
    write(Path('research/phase16/evidence/packed.json'),packed(Path(sys.argv[1])))
