"""Deterministic CPU reference and negative controls. No weights needed."""
import numpy as np
from .phase16_stats import mask, residual


def check():
    r=np.random.default_rng(162913)
    ans={}
    for decay in [.5,.98,.99999]:
        p,n,d=8,128,64
        q=np.linalg.qr(r.normal(size=(n,d)))[0]
        full=r.normal(size=(p,n))
        compact=(full@q).astype(np.float16).astype(float)
        delta=compact@q.T-full
        noinj=delta.copy()
        peak,read=0.,0.
        for i in range(2048):
            w=r.normal(size=(p,1))*r.normal(size=(1,n))
            c=r.normal(size=(n,))
            full=decay*full+w
            pre=decay*compact+w@q
            compact=pre.astype(np.float16).astype(float)
            delta=decay*delta+w@q@q.T-w+(compact-pre)@q.T
            noinj=decay*noinj+w@q@q.T-w
            peak=max(peak,np.max(abs(delta-(compact@q.T-full))))
            read=max(read,np.max(abs(delta@c-(compact@(q.T@c)-full@c))))
        missing=np.max(abs(noinj-(compact@q.T-full)))
        assert peak<1e-9 and read<1e-8 and missing>1e-6
        ans[str(decay)]=dict(max_state=peak,max_read=read,negative=missing)
    x=np.arange(128.)
    assert not mask(x,x+500,x,x+500).any()
    z=np.array([[1,-1,-1,1,1,1,1,1,1,1]])
    assert residual(z)[0]==.5
    return ans


if __name__=='__main__':
    import json
    print(json.dumps(check(),indent=2))
