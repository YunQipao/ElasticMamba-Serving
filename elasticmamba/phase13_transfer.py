"""T1 paired recall. No model weights or text are written to the numeric export."""
import argparse, json, random, time, math, gc, hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from .phase10_native import Models
from .phase7_native_language import sha256

LEX = {
    'color': ('color', 'red blue green white black yellow purple orange'),
    'number': ('code', '7392 5861 2047 9183 8731 3908 5317 4728 6391 1742'),
    'relation': ('contact', 'older_sister younger_brother maternal_aunt paternal_uncle older_brother younger_sister'),
    'entity': ('city', 'London Paris Chicago Berlin Boston Rome Denver Miami'),
    'random': ('key', 'oak ivy fox red sun cat moon hill sand book iron lake'),
    'shade': ('shade', 'dark_orange light_purple pale_green deep_blue dark_green light_blue'),
}
def make(tok, task, i, load=4, gap=32, related=1., updates=0, seed=135101, style='test'):
    def enc(s): return tok.encode(s,add_special_tokens=False).ids
    rng=random.Random(f'{seed}.{task}.{i}')
    field,vocab=LEX[task]
    buckets={}
    for w in vocab.split():
        v=enc(' '+w.replace('_',' '))
        buckets.setdefault(len(v),[]).append(v)
    size,vals=max(buckets.items(),key=lambda x:len(x[1]))
    assert len(vals)>=4 and (size>1)==(task in ('number','relation','shade')), (task,buckets)
    a,b,c,d=rng.sample(vals,4)
    names=rng.sample('Alice Bob David James Peter Mark John Frank Paul Jane Robert Michael Thomas Laura Anna George Andrew Edward Nancy Henry Mary Jameson Harry Lisa Rachel Susan Peterkin Kate Scott Anthony Albert Tom Jacob Joe Jack Matt'.split(),34)
    def key(n):return names[n]+' '+str(seed*100000+i*40+n)
    def clause(n):
        k=key(n)
        if task=='random':return enc('\n'+k+' =>')
        if style=='train':return enc('\nRecord for '+k+' shows the '+field+':')
        if style=='dev':return enc('\nThe '+field+' for '+k+' was')
        if task=='entity':return enc('\n'+k+' lives in the city of')
        return enc('\n'+k+"'s "+field+' is')
    filler=enc(' The rest of the page was left blank. A clerk went back to the office and opened another file.'*140)
    lead=enc('Records:\n')
    for n in range(updates): lead+=clause(0)+(c if n%2==0 else d)+enc('.')
    # Put earlier facts ahead of the target if the specified suffix cannot hold them.
    tail=[]; before=[]; other=None
    for n in range(1,load):
        label=rng.choice([a,b,c,d])
        item=clause(n)+label+enc('.')
        if n>round((load-1)*related): item=filler[:len(item)]
        if len(tail)+len(item)+1<=gap:
            if n==1 and related==1.:other=(len(tail)+len(clause(n)),label)
            tail+=item
        else:before+=item
    left=lead+before+clause(0)
    suffix=enc('.')+tail+filler[:gap-len(tail)-1]
    assert len(suffix)==gap
    q=clause(0)
    A=left+a+suffix; B=left+b+suffix; U=A.copy()
    if other:
        off=len(left)+size+1+other[0]
        assert U[off:off+size]==other[1]
        U[off:off+size]=c if other[1]!=c else d
    return dict(A=A,B=B,U=U,R=left+c+suffix,Q=q,a=a,b=b,j=len(left),end=len(left)+size,
                task=task,i=i,load=load,gap=gap,updates=updates,related=related,
                random_sign=rng.choice([-1,1]),after_tokens=len(tail))
def build(args):
    model,bases=args.builder.build(args.layout,train=bool(args.saved))
    if args.saved:
        params=torch.load(args.saved,map_location=args.device,weights_only=True)
        assert set(params)==set(dict(model.named_parameters()))
        model.load_state_dict(params,strict=False)
        for l in model.layers:l.merge_bc()
    return model,bases
def setup():
    p=argparse.ArgumentParser()
    for key in ('model','basis','order','tokenizer','output','saved'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--layout',default='full')
    p.add_argument('--device',default='cuda')
    p.add_argument('--mode',default='core')
    p.add_argument('--seed',type=int,default=135301)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--arm',default='ordinary')
    p.add_argument('--history',type=Path)
    p.add_argument('--fixture',type=Path)
    p.add_argument('--role',default='original')
    args=p.parse_args();args.ghost=args.plans=None
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.43)
    args.builder=Models(args)
    args.tok=Tokenizer.from_file(str(args.tokenizer))
    return args
def pack(rows,conditions,device):
    seq=[];pos=[];labels=[]
    for r in rows:
        for h in conditions:
            for v in ('a','b'):
                x=r.get(h,[])+r['Q']; y=r[v]
                seq.append(x+y[:-1]);labels.append(y);pos.append(list(range(len(x)-1,len(x)-1+len(y))))
    mx=max(map(len,seq))
    return [torch.tensor(a,device=device) for a in ([[*x,*([0]*(mx-len(x)))] for x in seq],pos,labels)]
def scores(logits,labels,n):
    return logits.log_softmax(-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1).mean(-1).reshape(n,-1,2)
def evaluate(model,bases,rows,conditions,device='cuda',batch=8):
    result=[]
    for k in range(0,len(rows),batch):
        rr=rows[k:k+batch]
        ids,pos,y=pack(rr,conditions,device)
        z=model(ids,bases=bases,positions=pos)
        sc=scores(z,y,len(rr)).detach().cpu().tolist()
        for r,s in zip(rr,sc):
            rec={k:r[k] for k in ('task','i','load','gap','updates','related','random_sign','after_tokens')}
            rec.update(answer_size=len(r['a']),length=len(r['A'])+len(r['Q']),logp=dict(zip(conditions,s)))
            result.append(rec)
    return result
def cells(mode):
    if mode in ('core','short'):
        for task in LEX:
            for load,gap in [(4,32),(8,128)][:1 if mode=='short' else 2]:
                yield task,load,gap,1.,0,32
    if mode in ('sweep','cross'):
        for task in ('color','number'):
            for load,gap,related,updates in [(1,32,1,0),(1,128,1,0),(4,128,1,0),(8,128,0,0),(8,128,.5,0),(4,128,1,1),(4,128,1,2),(16,512,1,0),(32,512,1,0),(4,512,1,0),(4,1024,1,0),(4,2048,1,0)]:
                yield task,load,gap,related,updates,16 if gap<=128 else 8
@torch.inference_mode()
def main():
    s=time.monotonic();args=setup();model,bases=build(args);out=[]
    for task,load,gap,ratio,updates,n in cells(args.mode):
        rows=[make(args.tok,task,i,load,gap,ratio,updates) for i in range(n)]
        cond=['A','B','U','R','empty'] if args.mode in ('core','short') else ['A','B']
        out.extend(evaluate(model,bases,rows,cond,batch=8 if gap<=128 else 4 if gap<=512 else 2))
        print(task,load,gap,round(time.monotonic()-s,2),flush=True)
    assert out
    save(args,s,dict(rows=out))
def save(args,start,details):
    data=dict(role=args.role,layout=args.layout,mode=args.mode,
              checkpoint=sha256(args.saved) if args.saved else None,
              order=sha256(args.order) if args.order else None,basis=sha256(args.basis),
              tokenizer=sha256(args.tokenizer),elapsed_s=time.monotonic()-start,
              peak_bytes=torch.cuda.max_memory_allocated(),**details)
    with args.output.open('x') as f:json.dump(data,f,allow_nan=False)
if __name__=='__main__':main()
