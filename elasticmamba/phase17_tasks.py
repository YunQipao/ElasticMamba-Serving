"""Derived QA, document pair stress and EOS diagnostics on the same graph."""
from pathlib import Path
import json
import time
import torch
from .phase15_binding import setup,save,CachedTokenizer,encode
from .phase17_engine import build,Session,sha256
from .phase17_run import evaluate


def qa(e,bank):
    rows=[]
    for name in ('drop','finance','two'):
        for j in range(8,24,2):
            pairs=[]
            for i in [j,j+1]:
                r=bank['drop' if name=='two' else name]['cases'][i]
                other=bank['finance']['cases'][i]['h'][0] if name=='two' else []
                for flip,h in enumerate(r['h']):
                    for qn,q in enumerate(r['q']):
                        prefix=(h+other if i%2 else other+h)+q
                        for v in r['v']:
                            pairs.append((prefix,v))
            end=max(len(x)+len(y) for x,y in pairs)
            z=torch.tensor([(x+y+[0]*end)[:end] for x,y in pairs],device='cuda')
            e.reset(z[:,:8])
            p=torch.tensor([len(x) for x,y in pairs],device='cuda')
            n=torch.tensor([len(y) for x,y in pairs],device='cuda')
            score=torch.zeros_like(p,dtype=torch.float32)
            for t in range(8,end-1):
                lp=e(z[:,t]).log_softmax(-1).gather(1,z[:,t+1:t+2]).flatten()
                score+=torch.where((t+1>=p)&(t+1<p+n),lp,0.)
            rows.append(dict(field=name,i=j,s=(score/n).view(-1,4,2).tolist()))
    return rows


def generation(e,tok,data,limit=256):
    eos=tok.token_to_id('<|endoftext|>')
    samples=[r for r in data['lambada'][64:] if len(r[2])>=48][:16]
    assert len(samples)==len(e.x)
    z=torch.tensor([r[2][-48:] for r in samples],device='cuda')
    torch.cuda.synchronize()
    tic=time.monotonic()
    e.reset(z[:,:16])
    for v in z[:,16:].T:
        logits=e(v)
    out=[]
    finished=torch.zeros(len(z),dtype=torch.bool,device=z.device)
    for i in range(limit):
        word=logits.argmax(-1)
        out.append(word)
        finished|=word.eq(eos)
        if bool(finished.all()) or i+1==limit:
            break
        logits=e(torch.where(finished,eos,word))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-tic
    rows=[]
    raw=[]
    for seq,(_,_,_,label) in zip(torch.stack(out,1).tolist(),samples):
        hit=eos in seq
        y=seq[:seq.index(eos)] if hit else seq
        raw.append(y)
        trigrams=list(zip(y,y[1:],y[2:]))
        rows.append(dict(length=len(y),eos=hit,correct=y[:len(label)]==label,
                         rep=1-len(set(trigrams))/len(trigrams) if trigrams else 0.))
    return rows,raw,elapsed


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,info=build(a)
    full=a.role.endswith('full')
    data=json.loads(a.fixture.read_bytes())
    bank=json.loads(Path(a.arm).read_bytes())
    mode=a.mode
    tok=CachedTokenizer(a.tok)
    rows=[]
    raw={}
    kinds=['f32','f16','i8','i4','sq48'] if full else ['f32','i8']
    if mode=='distance':
        kinds=['f32','f16','i4'] if full else ['f32']
    if mode=='cap':
        kinds=['f32']
    if all(g['pass'] for g in info['gates']):
        for k in kinds:
            e=Session(m,k,16)
            gate=e.gate()
            assert gate['finite'] and not gate['neq'] and not gate['restart']
            row=dict(k=k,gate=gate,cost=e.cost)
            if mode=='tasks':
                row['qa']=qa(e,bank)
                row['gen'],raw[k],row['wall']=generation(e,a.tok,data)
            else:
                row['scores']=[]
                n=4 if mode=='cap' else 8
                grid=[(0,32,128),(128,32,128),(128,128,128),(512,32,512)] if mode=='cap' else [(32,32,128),(32,128,128),(128,32,128),(32,32,512),(32,512,512),(512,32,512)]
                for gap,steps,total in grid:
                    if steps>total:
                        continue
                    # Match total filler while moving target. Decode suffix is fixed.
                    for field in ('color','number'):
                        row['scores']+=evaluate(e,tok,171401 if mode=='cap' else 171501,
                            n,(field,),gap,total-gap,steps)
                    print(k,gap,steps,total,flush=True)
            rows.append(row)
            del e
            torch.cuda.empty_cache()
            print(k,'finished',flush=True)
    if raw:
        a.output.with_suffix('.inputs').write_text(json.dumps(raw))
    save(a,t,dict(**info,rows=rows,bank=sha256(Path(a.arm)),fixture=sha256(a.fixture),
                  reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
