"""Follow-up diagnostics, not substituted for either primary gate."""
import time,json,torch
from collections import Counter
from .phase15_binding import setup,load,CachedTokenizer,family,questions,score,encode,save

@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    rows=[];kept=[]
    for t in ['color','number']:
        for kind in ['base','same']:
            items=[]
            for i in range(64):
                r=family(tok,t,i,152301,kind,4,6,1)
                items.extend(questions(tok,r,kind)[:4])
                for j in (0,1):
                    cue=r['h'][0]+encode(tok,'\nOne of the listed '+('colors' if t=='color' else 'codes')+' was')
                    items.append((cue,[r['v'][j],r['v'][j+8]]))
                for offset in (8,2):
                    for j in (0,1):
                        cue=r['h'][0]+r['start']+r['ns'][j]
                        items.append((cue,[r['idn'][j],r['idn'][j+offset]]))
            s=score(m,q,items,batch=32)
            for i in range(64):rows.append(dict(i=i,task=t,kind=kind,scores=s[10*i:10*i+10]))
            kept.append(items)
    print('ids',len(rows),flush=True)
    bank=json.loads(a.fixture.read_text())['drop']['cases']
    items=[];info=[]
    for i,r in enumerate(bank):
        h=r['histories']['correct']
        swap=h.copy()
        for j in range(2):
            pattern=encode(tok,' '+tok.tok.decode(r['q'][j]).strip())+r['v'][j]
            def index(pattern):
                return [k for k in range(len(h)-len(pattern)+1) if h[k:k+len(pattern)]==pattern]
            indices=index(pattern)
            if len(indices)!=1:
                # The source preceding whitespace changes the first name boundary.
                pattern=pattern[1:];indices=index(pattern)
            if len(indices)!=1:break
            pos=indices[0]+len(pattern)-1
            swap[pos]=r['v'][1-j][0]
        if Counter(h)!=Counter(swap) or swap==h:continue
        for history in [h,swap,[],r['other']]:
            for cue in r['q']:items.append((history+cue,r['v']))
        info.append((i,len(h)))
    s=score(m,q,items,batch=8)
    for j,(i,n) in enumerate(info):
        rows.append(dict(i=i,task='drop',length=n,scores=s[8*j:8*j+8]))
    with a.output.with_suffix('.inputs').open('x') as f:json.dump([kept,items],f)
    save(a,start,dict(seed=152301,rows=rows))

if __name__=='__main__':main()
