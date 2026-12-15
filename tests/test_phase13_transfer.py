"""CPU regression tests for the transfer-study primitives, without private assets."""
from types import SimpleNamespace
import unittest
import torch
from elasticmamba.phase13_kernel import verify
from elasticmamba.phase13_transport_train import discrepancy, read_vectors
from elasticmamba.phase13_path import contrast
from elasticmamba.phase13_transfer import scores
from elasticmamba.phase13_transfer_stats import paired


class TransferTests(unittest.TestCase):
    def test_scalar_decay_and_gradient(self):
        self.assertEqual(len(verify()),2)

    def test_path(self):
        torch.manual_seed(32)
        x=SimpleNamespace(x=torch.randn(4,17,3,2,requires_grad=True),
                          b=torch.randn(4,17,7,requires_grad=True),
                          c=torch.randn(4,17,7,requires_grad=True),
                          log_a=-torch.rand(4,17,3))
        row={'A':[0]*9,'Q':[0]*5,'j':3}
        z=read_vectors(x,row,'carry')
        d,_=contrast(x,3,9,13)
        torch.testing.assert_close(d[0,-1],-.5*z[0])
        torch.testing.assert_close(d[2,-1],.5*z[1])
        q=torch.linalg.qr(torch.randn(7,7))[0]
        rot=SimpleNamespace(**{**vars(x),'b':x.b@q,'c':x.c@q})
        torch.testing.assert_close(read_vectors(rot,row,'carry'),z)
        target=torch.randn_like(z)
        discrepancy(z,target).backward()
        for a in (x.x,x.b,x.c):
            self.assertGreater(a.grad.norm().item(),0)
            self.assertEqual(a.grad[:,14:].abs().max().item(),0)
        same=SimpleNamespace(**{k:v[:1].expand_as(v) for k,v in vars(x).items()})
        self.assertLess(read_vectors(same,row,'carry').abs().max().item(),1e-6)

    def test_full_option_and_pairing(self):
        y=torch.tensor([[0,1],[1,0],[0,1],[1,0]])
        z=torch.tensor([[[0.,0.],[0.,4.]]]*4)
        p=scores(z,y,1)[0]
        self.assertGreater(p[0,0].item(),p[0,1].item())
        a=dict(i=0,logp={'A':[1,0],'B':[0,1]})
        b=dict(i=0,logp={'A':[1,0],'B':[1,1]})
        self.assertEqual(paired([a],[b])['gain'],1)


if __name__=='__main__':
    unittest.main()
