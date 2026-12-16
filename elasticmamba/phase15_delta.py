"""FP32 Gated DeltaNet diagnostic. Independent explicit recurrence and triangular residual solve.
Reference equations from NVlabs/GatedDeltaNet and fla-org/flash-linear-attention.
"""
import argparse,json,time,math
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer,normalizers
from .phase15_binding import family,questions,greedy,score,CachedTokenizer,save
from .phase5_reference import rms
from .checkpoint_gate import fp32_distance,passes

def scan(q,k,v,g,beta):
    state=k.new_zeros(*k.shape[:2],k.shape[-1],v.shape[-1])
    out=[]
    for i in range(q.shape[-2]):
        state=state*g[:,:,i,None,None].exp()
        w=k[:,:,i:i+1]
        e=v[:,:,i:i+1]-w@state
        state=state+w.transpose(-1,-2)@(e*beta[:,:,i,None,None])
        out.append(q[:,:,i:i+1]@state)
    return torch.cat(out,-2)

def triangular(q,k,v,g,beta):
    acc=g.double().cumsum(-1)
    a=(acc[...,None]-acc[...,None,:]).tril().exp().tril().to(k)
    kk=a*(k@k.transpose(-1,-2))
    L=(beta[...,None]*kk).tril(-1)
    residual=torch.linalg.solve_triangular(L,beta[...,None]*v,upper=False,unitriangular=True)
    return (a*(q@k.transpose(-1,-2)))@residual

class GDN:
    def __init__(self,folder,device):
        from safetensors.torch import load_file
        c=json.loads((folder/'config.json').read_text())
        assert c['hidden_size']==1024 and c['num_hidden_layers']==21 and c['num_heads']==4 and c['head_dim']==256
        self.w={k:v.float() for k,v in load_file(str(folder/'model.safetensors'),device=device).items()}
        self.core=triangular

    def __call__(self,ids,positions=None,bases=None):
        x=self.w['model.embeddings.weight'][ids]
        for i in range(21):
            w=lambda k:self.w[f'model.layers.{i}.'+k]
            h=rms(x,w('attn_norm.weight'),1e-6)
            proj=lambda k:F.linear(h,w('attn.'+k+'_proj.weight'))
            shape=lambda z:z.unflatten(-1,(4,256)).transpose(1,2)
            def conv(k):
                a=F.conv1d(proj(k).transpose(1,2),w('attn.'+k+'_conv1d.weight'),padding=3,groups=1024)
                return shape(F.silu(a[:,:,:ids.size(1)].transpose(1,2)))
            def unit(k):
                a=conv(k)
                return a*(a.square().sum(-1,keepdim=True)+1e-6).rsqrt()
            beta=proj('b').sigmoid().transpose(1,2)
            g=(-w('attn.A_log').exp()*F.softplus(proj('a')+w('attn.dt_bias'))).transpose(1,2)
            o=self.core(unit('q')/16,unit('k'),conv('v'),g,beta)
            y=rms(o,w('attn.o_norm.weight'),1e-6)*F.silu(shape(proj('g')))
            x=x+F.linear(y.transpose(1,2).flatten(2),w('attn.o_proj.weight'))
            h=rms(x,w('mlp_norm.weight'),1e-6)
            x=x+F.linear(F.silu(F.linear(h,w('mlp.gate_proj.weight')))*F.linear(h,w('mlp.up_proj.weight')),w('mlp.down_proj.weight'))
        if positions is not None:
            ix=torch.arange(len(ids),device=ids.device)
            x=x[ix[:,None] if positions.ndim==2 else ix,positions]
        return F.linear(rms(x,self.w['model.norm.weight'],1e-6),self.w['lm_head.weight'])

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for key in ['model','output']:p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    a.device='cuda';a.role='cross_gdn';a.saved=a.model/'model.safetensors'
    a.layout='gdn';a.mode='cross';a.order=None;a.basis=a.model/'config.json';a.tokenizer=a.model/'tokenizer.json'
    start=time.monotonic()
    m=GDN(a.model,'cuda')
    raw=Tokenizer.from_file(str(a.tokenizer))
    # Do not prepend a synthetic word boundary for every separately encoded segment.
    raw.normalizer=normalizers.Replace(' ','▁')
    tok=CachedTokenizer(raw)
    z=torch.tensor([[1]+family(tok,'color',i,151109,'base',4,6,1)['h'][0] for i in range(3)],device='cuda')
    ref=m(z)
    m.core=scan
    gate=fp32_distance(m(z),ref)
    m.core=triangular
    print(gate,flush=True)
    if not passes(gate):raise RuntimeError('scan vs triangular')
    rows=[];archive=[]
    for field,kind in [('color','base'),('color','same'),('number','base'),('number','same'),('color','update'),('relation','directed')]:
        items=[];opts=[]
        for i in range(64):
            r=family(tok,field,i,152201,kind,4,6,int(field!='relation'))
            tests=[([1]+x,y) for x,y in questions(tok,r,kind,True)]
            items.extend(tests)
            if i<8:opts.extend(tests[:4])
            archive.append(tests)
        s=score(m,None,items,batch=24)
        g=greedy(m,None,opts,'cuda',batch=16,archive=archive)
        for i in range(64):
            rows.append(dict(task=field,i=i,kind=kind,length=len(r['v'][0]),scores=s[i*8:i*8+8],greedy=g[i*4:i*4+4]))
        print(field,kind,time.monotonic()-start,flush=True)
    with a.output.with_suffix('.inputs').open('x') as f:json.dump(archive,f)
    save(a,start,dict(rows=rows,seed=152201,gate=gate))
if __name__=='__main__':main()
