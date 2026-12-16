"""Paired load changes. Match within family across both formats and loads."""
from pathlib import Path
import sys
from .phase15_stats import data,decode,describe,block,ci,write

def analyze(root):
    out={}
    for field in ('color','number'):
        d={}
        for role in ('Pfull','Pnative','Pbass'):
            r=data(root,'load',role)
            a=[block(r,field,'load'+str(k)) for k in (2,4,8)]
            assert len(set(x['width'] for g in a for x in g))==1
            assert all([x['i'] for x in g]==list(range(64)) for g in a)
            x,y=map(decode,(a[0],a[2]))
            diff={k:y[k].astype(float)-x[k] for k in ('content','key','select','binding','all4','bc')}
            if role=='Pfull':base=diff
            d[role]=dict(loads=[describe(u) for u in a],width=a[0][0]['width'],
                changes={k:ci(v) for k,v in diff.items()},extra={k:ci(v-base[k]) for k,v in diff.items()})
        out[field]=d
    return out
if __name__=='__main__':write(Path(sys.argv[2])/'load.json',analyze(Path(sys.argv[1])))
