"""Load screen at fixed positions. Never used for choosing training or test items."""
import time,json,torch
from collections import Counter
from .phase15_binding import family,questions,CachedTokenizer,setup,save,load,encode,score

@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    tok=CachedTokenizer(a.tok)
    m,q=load(a)
    archive=[]
    rows=[]
    filler=encode(tok,'\nThe remaining entry is blank in this copy of the original register.'*5)
    for field in ['color','number']:
        for count in (2,4,8):
            items=[]
            for i in range(64):
                r=family(tok,field,i,152401,'base',8,6,1)
                for k in [k for k in r['order'] if k>=2][count-2:]:
                    begin,end=r['loc'][k]
                    begin-=len(r['start'])
                    end+=len(r['v'][k])+1
                    for h in r['h']:
                        before=len(h)
                        h[begin:end]=filler[:end-begin]
                        assert len(h)==before
                assert Counter(r['h'][0])==Counter(r['h'][1])
                items.extend(questions(tok,r,'base',False))
            s=score(m,q,items,a.device)
            archive.append(items)
            for i in range(64):
                rows.append(dict(i=i,task=field,kind='load'+str(count),load=count,
                            length=len(r['v'][0]),scores=s[i*8:i*8+8],greedy=[],width=len(items[i*8][0])))
            print(field,count,time.monotonic()-start,flush=True)
    with a.output.with_suffix('.inputs').open('x') as f:json.dump(archive,f)
    save(a,start,dict(rows=rows,seed=152401))

if __name__=='__main__':main()
