"""Auditable links between timing mode, quality process and simultaneous family endpoints."""
import csv
import numpy as np
from .phase17_analysis import ci


def systems(raw,pair,panel,latency,perf,d,export):
    mapping={
        'Pfull':{'f32':'confirm','f16':'confirm','i4':'confirm','i8':'confirm',
                 'sq88':'window','rp':'window','sq48':'confirm','sq41r':'row'},
        'Pnative':{'f32':'confirm','f16':'confirm','i8':'confirm','sq88g':'focus','i4':'mix'},
        'Pbass':{'f32':'confirm','i8':'confirm','i4':'mix'}}
    support={}
    for model,arms in mapping.items():
        for k,mode in arms.items():
            trial=mode+'_'+model
            arm=model+'_'+k
            if trial not in raw:
                continue
            source=trial+'_'+k
            a=panel[source+'_color']
            for fld in ['color','number']:
                assert panel[source+'_'+fld]['bytes']==a['bytes']
            out={}
            for fld in ['color','number']:
                alt=pair[source+'_'+fld]
                ref=pair['confirm_Pfull_f32_'+fld][:len(alt)]
                out[fld]=ci((alt-ref).mean(1),2*sum(len(m) for m in mapping.values()))
            support[arm]=dict(source=trial,bytes=a['bytes'],n=a['n'],gap=out,
                eligible=bool(a['n']==96 and min(row[1] for row in out.values())>=-.05))
    export('quality_links',support)
    result=[]
    for key,r in sorted(perf.items()):
        model,k,b,p,t=key.split('_')
        arm=model+'_'+k
        q=support[arm]
        assert q['bytes']==r['payload'],key
        ref=raw[q['source']]
        for sample in latency[key]:
            current=raw[sample['run']]
            assert sample['gate']['finite'] and not sample['gate']['neq'] and not sample['gate']['restart']
            assert not any(current['contenders'])
            for col in ('basis','order','checkpoint','layout','packed','tokenizer','unique'):
                assert current[col]==ref[col],(key,col)
        comp=perf.get('_'.join(['Pfull','f32',b,p,t]))
        relative=1-r['graph'][2]/comp['graph'][2] if comp else None
        ok=q['eligible'] and r['n']==3
        rate=1000*int(b)*int(t)/r['graph'][2]
        rows=latency[key]
        med=lambda k:float(np.median([v[k] for v in rows]))
        result.append(dict(arm=arm,batch=int(b),prefix=int(p),calls=int(t),processes=r['n'],bytes=r['payload'],
            ttft_ms=r['graph'][0],step_ms=r['graph'][1],request_ms=r['graph'][2],
            request_min=r['lo'][2],request_max=r['hi'][2],eager_ms=r['eager'][2],
            cold_shape_ms=float(np.median([v['cold'][2] for v in rows])),setup_s=med('setup_s'),
            decode_per_s=r['steps_s'],calls_per_request_s=rate,requests_per_s=1000*int(b)/r['graph'][2],
            shortened_vs_full32=relative,quality_screen=q['eligible'],conditional_rate=rate if ok else None,
            peak_bytes=r['peak'],reserved_bytes=r['reserved'],
            max_increment_above_ready=max(v['peak']-v['ready'] for v in rows),
            layer_us=float(np.median([v['micro_us']['layer'] for v in rows]))))
    if result:
        with (d/'systems.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(result)
    return result
