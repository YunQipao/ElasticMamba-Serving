"""CPU FP32 regression checks, independent of the outcome files."""
import argparse,json,torch
from collections import Counter
from tokenizers import Tokenizer
from .phase15_paths import local,quartet,patches
from .phase15_binding import family,questions,CachedTokenizer
from .phase15_delta import scan,triangular
from .phase5_reference import Trace,recurrence
from .phase15_precision import clone,same
from .phase7_cache import Cache
from .checkpoint_gate import fp32_distance,passes

def checks(tok):
    torch.manual_seed(155101);torch.set_num_threads(1)
    result={}
    count=0
    for style in ['base','same','similar','multi','update','first','repeat','sequential','directed','inverse']:
        for i in range(32):
            r=family(tok,'color' if i%2 else 'number',i,155101,style,4,6,int(style not in ('inverse','directed')))
            a,b=r['h']
            assert Counter(a)==Counter(b)
            assert len(questions(tok,r,style,True))==8
            for h,s in enumerate((a,b)):
                for j in range(2):
                    pos=r['loc'][j][1]
                    v=r['v'][j^h]
                    assert s[pos:pos+len(v)]==v
            if style=='same':assert r['ns'][0]==r['ns'][1] and r['idn'][0]!=r['idn'][1]
            count+=1
    result['families']=count
    r=quartet(tok,'color',0,154101)
    t=r['t'];n=t+1
    x=torch.randn(4,n,3,5)
    b,c=torch.randn(2,4,n,7)
    g=-torch.rand(4,n,3)*.2
    tr=Trace(x,b,c,g,x,x)
    vec=local(tr,r)
    def explicit(j,k,flip=False):
        state=x.new_zeros((4,3,5,7))
        for z in range(n):
            state=state*g[:,z].exp()[...,None,None]
            if j<=z<k:
                inc=x[:,z,:,:,None]*b[:,z,None,None,:]
                state=state+(inc.roll(2,0) if flip else inc)
        return (state*c[:,t,None,None]).sum(-1)
    def part(i,twin=False):
        j=r['loc'][i][1]
        return explicit(j,j+4,twin)
    a,o=part(0),part(1)
    s=x.new_tensor([1,-1,1,-1])[:,None,None]
    target=torch.where(s>0,a,o)
    rival=torch.where(s<0,a,o)
    expected=torch.stack([part(2),target,-rival,s*(explicit(*r['loc'][0])-explicit(*r['loc'][1])),
                          a+o,s*(a-o-part(0,True)+part(1,True))])
    result['paths']=fp32_distance(vec,expected)
    result['recurrence']=fp32_distance(recurrence(x,b,c,g)[0][:,-1],explicit(0,n))
    edit,tags=patches(vec[None].expand(48,-1,-1,-1,-1),.125)
    assert torch.allclose(edit[:-1].flatten(2).norm(dim=2),torch.tensor(.125).expand(len(tags)-1,4))
    for k in (4,8,16,48):
        assert (edit[tags.index('I7.'+str(k))].abs().sum((0,2,3))>0).sum()==k
    assert torch.equal(edit[tags.index('I7.48')],-edit[tags.index('I8.48')])
    assert torch.equal(edit[tags.index('I9.48')][0],edit[tags.index('I9.48')][3])
    raw=torch.tensor([3.,-3.,-3.,3.])
    bc=lambda v:(v*v.new_tensor([1,-1,-1,1])).mean().item()
    assert bc(raw+10)==3 and bc(raw.flip(0))==3 and bc(torch.tensor([2.,3.,2.,3.]))==0
    assert bc(raw.roll(2))==-3 and ((raw+10)*raw>0).sum()==2
    result['bias_control']=[bc(raw+10),2,bc(raw.roll(2))]
    cache=[Cache(x,b)];copy=clone(cache)
    copy[0].state.zero_();assert not same(cache,copy)
    q,k,v=torch.randn(3,2,3,19,16)
    k=torch.nn.functional.normalize(k,dim=-1)
    args=(q/4,k,v,-torch.rand(2,3,19),torch.rand(2,3,19))
    result['delta']=fp32_distance(triangular(*args),scan(*args))
    for key in ['paths','recurrence','delta']:assert passes(result[key])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tokenizer',required=True)
    print(json.dumps(checks(CachedTokenizer(Tokenizer.from_file(p.parse_args().tokenizer)))))
