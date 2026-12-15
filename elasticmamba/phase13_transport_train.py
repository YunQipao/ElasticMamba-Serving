"""Short matched recovery screen. Uses only a sparse set of writes per head and read."""
import hashlib, time, random, math
from pathlib import Path
import torch
import torch.nn.functional as F
from .phase13_transfer import setup, save, pack, evaluate, scores
from .phase13_position import fixed
from .phase9_eval import read_fixture, token_probabilities, greedy, overlap_score
from .phase7_native_language import sha256


def load(builder,layout,path,merge=False):
    m,q=builder.build(layout,train=bool(path))
    if path:
        params=torch.load(path,map_location='cuda',weights_only=True)
        assert params.keys()==dict(m.named_parameters()).keys()
        m.load_state_dict(params,strict=False)
        if merge:
            for l in m.layers:l.merge_bc()
    return m,q


def read_vectors(x,row,arm):
    # A/a, A/b, B/a, B/b. No answer is in the receptive field of t.
    t=len(row['A'])+len(row['Q'])-1
    j=row['j']
    index=slice(0,4,2)
    js=torch.arange(j,j+4,device=x.x.device)
    if arm=='uniform':
        js=torch.linspace(0,t,4,device=js.device).round().long()
    log=x.log_a[index,:t+1].double().cumsum(1)
    decay=(log[:,t:t+1]-log[:,js]).exp().to(x.x.dtype)
    c=x.c[index,t]
    b=x.b[index][:,js]
    writes=x.x[index][:,js]
    if arm=='matrix':
        # Four ordinary, individual sparse transfer entries (no pairing).
        return (b*c[:,None]).sum(-1,keepdim=True)*decay
    # Evaluate the A-B write difference under each of two frozen local read/decay paths.
    # Differentiable student paths. The common-path contrast is invariant to a
    # state-coordinate rotation, in the unchanged per-head output channel frame.
    coeff=torch.einsum('rjn,kn->krj',b,c)
    read=torch.einsum('kjh,krj,rjhp->krhp',decay,coeff,writes)
    return read[:,0]-read[:,1]


def discrepancy(a,b):
    diff=(a-b).square().sum()
    return diff/(a.square().sum()+b.square().sum()+1e-6)


def batch(row,lm,device):
    ids,pos,y=pack([row],['A','B'],device)
    nt=y.shape[-1];width=ids.shape[1]
    seq=torch.tensor([lm[:width]],device=device)
    ix=torch.cat([F.pad(pos,(0,32+nt)),torch.arange(32+2*nt,device=device)[None]])
    seq=torch.cat([ids,seq])
    return seq,ix,y,torch.tensor(lm[1:33+2*nt],device=device)


def lm_kd(z,z0,y,book,arm):
    n=y.size(1)
    s=torch.cat([z[0,:n],z[3,:n],z[4,:32]],0)
    t=torch.cat([z0[0,:n],z0[3,:n],z0[4,:32]],0)
    labels=torch.cat([y[0],y[3],book[:32]])
    if arm=='language':
        s=z[4];t=z0[4];labels=book
    return .75*F.cross_entropy(s,labels)+.25*F.kl_div(s.log_softmax(-1),t.log_softmax(-1),reduction='batchmean',log_target=True)


def margins(z,y):
    v=scores(z[:4,:y.size(-1)],y,1)[0]
    return v[:,0]-v[:,1]


@torch.inference_mode()
def validation(m,q,a,history):
    allrows=[]
    for task in ('color','number','relation'):
        items=[fixed(a.tok,task,i,seed=135401,style='dev') for i in range(32 if task=='relation' else 64)]
        allrows+=evaluate(m,q,items,['A','B'],a.device)
    dev=read_fixture(a.fixture)['eval']['validation']
    cases=sorted(dev,key=lambda r:hashlib.sha256(('t3'+r['id']).encode()).hexdigest())[:16]
    prompts=[v['histories']['correct'][-128:]+v['suffix'] for v in cases]
    probs=token_probabilities(m,[(p,c) for p,v in zip(prompts,cases) for c in v['choices']],a.device,q,batch=8)
    texts=greedy(m,prompts,a.tok,a.device,bases=q,batch=16,max_new=6)
    qa=[]
    for i,(v,txt) in enumerate(zip(cases,texts)):
        result=[sum(vv)/len(vv) for vv in probs[4*i:4*i+4]]
        gold=v['gold'];canonical=a.tok.decode(v['choices'][gold]).strip()
        em,f1=overlap_score(txt,[canonical])
        qa.append([int(max(range(4),key=result.__getitem__)==gold),em,f1])
    sample=[(v[:64],v[64:80]) for _,_,v in history['language_discovery'] if len(v)>=80][:8]
    book=token_probabilities(m,sample,a.device,q)
    return dict(rows=allrows,qa=qa,development_nll=[-sum(p)/len(p) for p in book])


def fit(a,m,q,teacher,history):
    rng=random.Random(a.seed)
    bank=[v for v in history['language_train'] if len(v)>512]
    assert bank
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    stats=[];digest=hashlib.sha256();positions=0;supervised=0
    layers=[len(m.layers)*i//4-1 for i in (1,2,3,4)]
    torch.cuda.synchronize();s=time.monotonic();teach_s=0
    for i in range(a.steps):
        row=fixed(a.tok,('color','number')[i%2],i,seed=a.seed,style='train')
        doc=rng.choice(bank);start=rng.randrange(len(doc)-300)
        ids,pos,y,lm=batch(row,doc[start:start+300],a.device)
        digest.update(ids.cpu().numpy().tobytes());positions+=ids.numel()
        supervised+=32+2*y.size(1)
        opt.zero_grad(set_to_none=True)
        tt={};ss={}
        def hooks(out):
            if a.arm not in ('matrix','uniform','carry'):return None
            return {k:lambda x,k=k:out.__setitem__(k,read_vectors(x,row,a.arm)) for k in layers}
        torch.cuda.synchronize();tick=time.monotonic()
        with torch.no_grad():
            z0=teacher(ids,positions=pos,observed=hooks(tt))
            target=margins(z0,y)
            valid=bool((target[0]>0)&(target[1]<0))
        torch.cuda.synchronize();teach_s+=time.monotonic()-tick
        z=m(ids,positions=pos,bases=q,observed=hooks(ss))
        base=lm_kd(z,z0,y,lm,a.arm);pred=margins(z,y)
        aux=base.new_zeros(())
        if valid and ss:
            aux=torch.stack([discrepancy(ss[k],tt[k]) for k in layers]).mean()
        if valid and a.arm=='response':
            aux=F.smooth_l1_loss(pred[0]-pred[1],target[0]-target[1])
        loss=base+.1*aux
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        stats.append([float(base.detach()),float(aux.detach()),int(valid),float(norm),float(target[0]-target[1]),float((pred[0]-pred[1]).detach())])
        if i%16==15: print(i+1,stats[-1],flush=True)
        del z,z0,loss,base,pred,tt,ss,aux
    torch.cuda.synchronize();wall=time.monotonic()-s
    file=a.output.with_suffix('.pt')
    with file.open('xb') as f:torch.save({k:v.detach().cpu() for k,v in m.named_parameters()},f)
    return dict(steps=a.steps,curve=stats,teacher_positions=positions,supervised=supervised,teacher_s=teach_s,
                schedule=digest.hexdigest(),train_s=wall,params=sum(p.numel() for p in m.parameters()),
                artifact=sha256(file),train_peak_bytes=torch.cuda.max_memory_allocated())


def main():
    start=time.monotonic();a=setup();history=read_fixture(a.history)
    model,q=load(a.builder,a.layout,a.saved)
    info={}
    if a.mode!='eval':
        tp=a.saved.parent/'P10-full64-11101-ordinary-2732.pt'
        teacher,_=load(a.builder,'full64',tp,True)
        info=fit(a,model,q,teacher,history);info['teacher_sha']=sha256(tp)
        del teacher
    for l in model.layers:
        if l.adapted:l.merge_bc()
    metrics=validation(model,q,a,history)
    save(a,start,dict(arm=a.arm,**metrics,**info))
if __name__=='__main__':main()
