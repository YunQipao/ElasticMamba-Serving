"""Additional controls. Public summaries contain no text."""
from pathlib import Path
import sys
import numpy as np
from .phase15_stats import data,ci,write

def controls(rows,task,kind):
    s=np.array([x['scores'] for x in rows if x['task']==task and x.get('kind')==kind])
    vals=s[:,:,0]-s[:,:,1]
    b=vals[:,:4]*[1,-1,-1,1]>0
    out=dict(binding=b.mean(1),all4=b.all(1).astype(float))
    if task=='drop':
        out.update(orig=b[:,:2].mean(1),swap=b[:,2:].mean(1),
                   absent=((vals[:,4:6]*[1,-1])>0).mean(1),
                   unrelated_extract=((vals[:,6:]*[1,-1])>0).mean(1))
    else:
        c,k,l=[(vals[:,i:i+2]>0).mean(1) for i in [4,6,8]]
        out.update(content=c,id=k,recombined=l,contrast=(c+k)*.5-b.mean(1),
                   both_but_not_all=((c==1)&(k==1)&(~b.all(1))).astype(float))
    return out

def analyze(root):
    result={}
    for t,k in [('drop',None)]+[(t,k) for t in ('color','number') for k in ('base','same')]:
        x={}
        for role in ['Pfull','Pnative','Pbass']:
            rows=data(root,'controls',role)
            rr=[r for r in rows if r['task']==t and r.get('kind')==k]
            if role=='Pfull':ids=[r['i'] for r in rr]
            assert ids==[r['i'] for r in rr]
            d=controls(rows,t,k)
            if role=='Pfull':base=d
            x[role]={n:dict(val=ci(v),vs_full=ci(v-base[n])) for n,v in d.items()}
            x[role]['n']=len(rr)
            if t=='drop':x[role]['range']=np.percentile([r['length'] for r in rr],[0,50,100]).tolist()
        result[t+'_'+str(k)]=x
    return result
if __name__=='__main__':write(Path(sys.argv[2])/'controls.json',analyze(Path(sys.argv[1])))
