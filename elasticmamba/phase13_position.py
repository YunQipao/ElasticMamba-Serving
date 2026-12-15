"""T2 target slot controls, exactly fixed target position and gap within contrasts."""
import time, random
import torch
from .phase13_transfer import make, setup, build, evaluate, save


def fixed(tok,task,i,gap=32,lead=True,rival=True,seed=135201,style='test',paraphrase=False,disjoint=False):
    # All versions contain three pre-target slots and one suffix slot of identical token lengths.
    r=make(tok,task,i,1,32,seed=seed,style=style)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    key=r['Q'];header=enc('Records:\n')
    assert r['A'][:r['j']]==header+key
    filler=enc(' The small office was open today. The clerk checked the list and put the paper aside.'*32)
    def pad(x,n):
        assert len(x)<=n
        return x+filler[:n-len(x)]
    def slot(k,on):
        v=make(tok,task,(4*i if disjoint else i)+700+k,1,32,seed=seed,style=style)
        return pad(v['Q']+v['a']+enc('.') if on else [],22)
    # Related slots use keys disjoint from evaluation targets and the same field.
    prefix=header+sum((slot(k,lead) for k in range(3)),[])+key
    end=len(prefix)+len(r['a'])
    tail=pad(enc('.')+slot(3,rival),gap)
    for h,v in [('A','a'),('B','b')]:r[h]=prefix+r[v]+tail
    r.update(j=len(prefix),end=end,load=1+int(rival)+3*int(lead),gap=gap,related=int(rival),
             after_tokens=22*int(rival))
    if paraphrase:
        r['Q']=enc('\nPlease give the requested value:')+key+enc('. Answer:')
    return r


@torch.inference_mode()
def main():
    start=time.monotonic();args=setup();model,bases=build(args);out=[]
    for task in ('color','number'):
        for gap,lead,rival,para in [(32,1,1,0),(128,1,1,0),(32,0,1,0),(32,1,0,0),(32,0,0,0),(32,1,1,1)]:
            rows=[fixed(args.tok,task,i,gap,lead,rival,paraphrase=para) for i in range(32)]
            rec=evaluate(model,bases,rows,['A','B'])
            for z in rec:z.update(lead=lead,rival=rival,para=para)
            out.extend(rec)
            print(task,gap,lead,rival,para,round(time.monotonic()-start,2),flush=True)
    save(args,start,dict(rows=out))
if __name__=='__main__':main()
