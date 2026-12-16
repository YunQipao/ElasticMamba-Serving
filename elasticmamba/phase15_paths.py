"""Oracle path edits on an unrolled FP32 trajectory. No cache state changed in this program."""
from pathlib import Path
import time,json,torch
from .phase15_binding import family,encode,CachedTokenizer,load,save,setup
from .checkpoint_gate import fp32_distance,passes

def quartet(tok,field,i,seed):
    r=family(tok,field,i,seed,'same' if field=='color' else 'directed',4,6,int(field=='color'))
    prompts=[h+cue for h in r['h'] for cue in r['q']]
    t=len(prompts[0])-1
    suffix=encode(tok,'. The clerk moved to the next sheet and checked the records again.')
    r['ids']=[x+suffix+r['q'][j%2] for j,x in enumerate(prompts)]
    assert len(set(map(len,r['ids'])))==1 and len(r['v'][0])==1
    r['t']=t
    return r

def local(tr,r):
    # First four rows are A1 B1 A2 B2, one group. Use recipient C and attenuation.
    t=r['t']
    log=tr.log_a[:4,:t+1].double().cumsum(1)
    decay=(log[:,t:t+1]-log).exp().float()
    def term(j,stop,twin=False):
        a=tr.b[:4,j:stop];x=tr.x[:4,j:stop]
        if twin:a=a.roll(2,0);x=x.roll(2,0)
        z=(a*tr.c[:4,t:t+1]).sum(-1)
        return (x*decay[:,j:stop,:,None]*z[:,:,None,None]).sum(1)
    def sign(v):
        return v*v.new_tensor([1,-1,1,-1])[:,None,None]
    w=[r['loc'][k][1] for k in range(3)]
    a,b,u=[term(j,j+4) for j in w]
    key=sign(term(*r['loc'][0])-term(*r['loc'][1]))
    common=a+b
    diff=sign(a-b)
    binding=diff-sign(term(w[0],w[0]+4,True)-term(w[1],w[1]+4,True))
    return torch.stack([u,(common+diff)*.5,(diff-common)*.5,key,common,binding])

def patches(raw,scale):
    # raw [L,6,4,H,P]. Norm across layers, heads and channels for each row independently.
    x=raw.permute(1,2,0,3,4)
    tied=x[-1,:1].expand_as(x[-1])
    v=torch.cat([torch.randn_like(x[:1]),x,-x[-1:],tied[None]],0)
    edits=[];labels=[]
    for k in [4,8,16,len(raw)]:
        mask=x.new_zeros(len(raw))
        mask[len(raw)//k-1::len(raw)//k]=1
        sel=range(9) if k==len(raw) else [0,1,6]
        z=v[list(sel)]*mask[:,None,None]
        n=z.flatten(2).norm(dim=-1)
        edits.append(z*(scale/n.clamp_min(1e-20))[...,None,None,None])
        labels.extend('I%d.%d'%(j+1,k) for j in sel)
    edits.append(v[6:7])
    labels.append('raw.48')
    return torch.cat(edits),labels

def score(logits,r):
    return logits.log_softmax(-1)[...,[r['v'][0][0],r['v'][1][0]]]

def collect(m,q,tok,device):
    rows=[];units=[]
    for task in ['color','relation']:
        for i in range(32):
            r=quartet(tok,task,i,154101)
            ids=torch.tensor(r['ids'],device=device)
            loc={}
            def obs(tr,k):loc[k]=local(tr,r)[1:3]
            z=m(ids,bases=q,positions=ids.new_full((4,),r['t']),
                observed={k:lambda tr,k=k:obs(tr,k) for k in range(len(m.layers))})
            v=torch.stack(list(loc.values())).norm(dim=-1)
            u=v.norm(dim=-1)
            units.append(u[:,0].flatten())
            ratio=(v[:,0].clamp_min(1e-12).log()-v[:,1].clamp_min(1e-12).log())
            rows.append(dict(i=i,task=task,scores=score(z,r).tolist(),
                    by_layer=ratio.mean(-1).T.tolist(),by_head=ratio.mean(0).tolist(),
                    weight=u.mean(0).tolist()))
    return dict(rows=rows,scale=float(torch.cat(units).median()),seed=154101)

def edit(m,q,r,scale,device):
    width=6
    ids=torch.tensor(r['ids'],device=device).repeat(width,1)
    pos=ids.new_tensor([r['t'],ids.shape[1]-1]).expand(len(ids),2)
    local_terms={}
    def obs(tr,k):local_terms[k]=local(tr,r)
    ref=m(ids,bases=q,positions=pos,observed={k:lambda tr,k=k:obs(tr,k) for k in range(len(m.layers))})
    raw=torch.stack(list(local_terms.values()))
    edits,labels=patches(raw,scale)
    values=[score(ref[:4],r)]
    gate=[]
    for i in range(0,len(edits),width-1):
        delta=edits.new_zeros(width,4,*edits.shape[2:])
        chunk=edits[i:i+width-1]
        delta[1:1+len(chunk)]=chunk
        def inject(tr,k):
            out=torch.zeros_like(tr.x)
            out[:,r['t']]=delta[:,:,k].flatten(0,1)
            return out
        y=m(ids,bases=q,positions=pos,intervene={k:lambda tr,k=k:inject(tr,k) for k in range(len(raw))})
        gate.extend(fp32_distance(y[j],ref[j]) for j in range(4))
        values.extend(score(y[4:4+4*len(chunk)],r).reshape(len(chunk),4,2,2).unbind(0))
    n=edits.flatten(2).norm(dim=2)
    return dict(scores=torch.stack(values).tolist(),norm=n.tolist(),
                passed=all(map(passes,gate)),checks=len(gate),max_abs=max(z['max_abs'] for z in gate),
                rel=max(z['relative_l2'] for z in gate),error=float((n[:-1]-scale).abs().max())),['I0']+labels

@torch.inference_mode()
def main():
    a=setup();start=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    if a.mode=='path':
        save(a,start,collect(m,q,tok,a.device))
        return
    scale=json.loads(a.fixture.read_text())['scale']
    torch.manual_seed(154201)
    rows=[]
    for task in ['color','relation']:
        for i in range(24):
            r=quartet(tok,task,i,154201)
            out,labels=edit(m,q,r,scale,a.device)
            rows.append(dict(task=task,i=i,**out))
            if i%4==3:print(task,i+1,sum(x['passed'] for x in rows),round(time.monotonic()-start,2),flush=True)
    save(a,start,dict(rows=rows,seed=154201,labels=labels,scale=scale))
if __name__=='__main__':main()
