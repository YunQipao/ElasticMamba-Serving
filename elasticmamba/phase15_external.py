"""Compare complete extract, swap, no article and disjoint donor at the article level."""
import time,json,torch
from .phase15_binding import setup,load,score,greedy,save

@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    m,q=load(a)
    bank=json.loads(a.fixture.read_text())
    rows=[];archive=[]
    for name,b in bank.items():
        items=[]
        for r in b['cases']:
            for h in r['h']+[[],r['other']]:
                for cue in r['q']:items.append((h+cue,r['v']))
        sc=score(m,q,items,a.device)
        gen=[None]*len(items)
        for length in sorted(set(len(y[0]) for _,y in items)):
            ix=[i for i,(_,v) in enumerate(items) if len(v[0])==length]
            z=greedy(m,q,[items[j] for j in ix],a.device,archive=archive)
            for j,k in zip(ix,z):gen[j]=k
        for i,r in enumerate(b['cases']):
            rows.append(dict(i=i,task=name,length=len(r['v'][0]),scores=sc[i*8:i*8+8],greedy=gen[i*8:i*8+8]))
        print(name,len(rows),flush=True)
    with a.output.with_suffix('.inputs').open('x') as f:json.dump(archive,f)
    save(a,start,dict(rows=rows,banks={name:b['meta'] for name,b in bank.items()}))

if __name__=='__main__':main()
