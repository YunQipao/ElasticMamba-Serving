"""Sparse selective SSM transfer at fixed local inputs, one shared B/C group."""
import torch


def coefficient(b, c, log_a, j, t):
    """[batch, pairs, heads], wrt dt*u. j,t [batch,pairs]. Includes t but excludes j in decay."""
    batch = torch.arange(b.shape[0], device=b.device)[:, None]
    prefix = log_a.double().cumsum(1)
    d = prefix[batch,t] - prefix[batch,j]
    match = (b[batch,j] * c[batch,t]).sum(-1,keepdim=True)
    return d.masked_fill((t < j)[...,None], -torch.inf).exp().to(b.dtype) * match


def sparse_output(trace, j, t):
    batch = torch.arange(j.size(0), device=j.device)[:, None]
    return coefficient(trace.b, trace.c, trace.log_a, j, t)[...,None] * trace.x[batch,j]


def verify():
    from elasticmamba.phase5_reference import recurrence
    torch.manual_seed(135021)
    # Check every pair, including the diagonal and strictly upper triangle.
    checks=[]
    for dtype in [torch.float64,torch.float32]:
        B,T,H,P,N=2,11,3,4,7
        u=torch.randn(B,T,H,P,dtype=dtype,requires_grad=True)
        b,c=torch.randn(2,B,T,N,dtype=dtype)
        dt=torch.rand(B,T,H,dtype=dtype)+.1
        log_a=-torch.randn(H,dtype=dtype).exp()*dt
        state=torch.zeros(B,H,P,N,dtype=dtype)
        ys=[]
        for k in range(T):
            state=state*log_a[:,k].exp()[:,:,None,None]+(u[:,k]*dt[:,k,:,None])[...,None]*b[:,k,None,None,:]
            ys.append((state*c[:,k,None,None,:]).sum(-1))
        y=torch.stack(ys,1)
        chunked,final=recurrence(u*dt[...,None],b,c,log_a,chunk=4)
        t,j=torch.meshgrid(torch.arange(T),torch.arange(T),indexing='ij')
        j,t=[a.flatten().expand(B,-1) for a in (j,t)]
        kernel=coefficient(b,c,log_a,j,t).view(B,T,T,H)
        est=torch.einsum('btjh,bjhp->bthp',kernel,u*dt[...,None])
        auto=torch.stack([torch.autograd.grad(y[:,k].sum(),u,retain_graph=True)[0] for k in range(T)],1)
        expected=(kernel*dt[:,None])[...,None].expand_as(auto)
        bad=(kernel*dt[:,None]*log_a.exp()[:,None])[...,None]
        for x,z in [(est,y),(expected,auto),(y,chunked),(state,final)]:
            torch.testing.assert_close(x,z,atol=1e-12 if dtype==torch.float64 else .002,
                                       rtol=1e-12 if dtype==torch.float64 else .0002)
            assert float((x-z).detach().norm()/z.detach().norm())<2e-5
        assert not torch.allclose(bad,auto,atol=.002,rtol=.0002)
        checks.append(dict(dtype=str(dtype),output_max=float((est-y).abs().max().detach()),
                           gradient_max=float((expected-auto).abs().max()),scan_max=float((y-chunked).abs().max().detach()),
                           wrong_decay_max=float((bad-auto).abs().max())))
    return checks


if __name__=='__main__':
    import json
    print(json.dumps(verify(),indent=2))
