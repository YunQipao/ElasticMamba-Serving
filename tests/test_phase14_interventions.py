"""Public CPU tests for the one-group FP32 reference."""
import unittest
from types import SimpleNamespace

import torch

from elasticmamba.phase14_rescue import directions, masks, patches
from elasticmamba.phase14_pairs import score
from elasticmamba.phase14_suffix import move


class Paths(unittest.TestCase):
    def test_transport_by_explicit_state(self):
        torch.manual_seed(14)
        x=SimpleNamespace(x=torch.randn(6,20,3,4),b=torch.randn(6,20,7),
                          c=torch.randn(6,20,7),log_a=-torch.rand(6,20,3))
        def simulate(j,source=0,reader=0,power=1.):
            state=torch.zeros(3,4,7)
            for i in range(20):
                state*=torch.exp(power*x.log_a[0,i,:,None,None])
                if j<=i<j+4:
                    state+=x.x[source,i,:,:,None]*x.b[source,i,None,None,:]
            return state@x.c[reader,-1]
        row={'j':6,'loc':[0,1,2,12]}
        a,b=simulate(6),simulate(12)
        expected=torch.stack([a-simulate(6,3),simulate(12,2)-b,simulate(6,power=.5)-a,
                              simulate(6,reader=2)-a,simulate(12,reader=2)-b,
                              simulate(12,4)-b,simulate(1,5)-simulate(1)])
        torch.testing.assert_close(directions(x,row),expected,atol=1e-6,rtol=1e-5)

    def test_matched_energy(self):
        torch.manual_seed(16)
        groups=masks(48,[1,7,13,19])
        d,names,_,u=patches(torch.randn(48,7,2,3),groups)
        self.assertEqual(len(d),99)
        self.assertEqual(d[:3].abs().max().item(),0.)
        for name,v in zip(names[3:],d[3:]):
            mask,budget,_=name.split('.')
            self.assertEqual((v.flatten(1).norm(dim=1)>0).nonzero().flatten().tolist(),groups[mask])
            expected=4 if budget=='total' else len(groups[mask])
            torch.testing.assert_close(v.square().sum(),u.square()*expected)

    def test_complete_option_scoring(self):
        class Toy:
            def __call__(self,ids,bases,positions):
                return torch.nn.functional.one_hot(
                    ids[torch.arange(len(ids))[:,None],positions],4).float()*4
        items=[([0,2],[[2,2],[2,0]]),([1],[[1],[2]]),([0,2],[[2,2],[1,1]])]
        out=score(Toy(),None,items,'cpu',batch=2)
        self.assertAlmostEqual(out[0][0]-out[0][1],2.,places=5)
        self.assertAlmostEqual(out[1][0]-out[1][1],4.,places=5)
        self.assertEqual(out[0][0],out[2][0])

    def test_suffix_crossing(self):
        x=list(range(102))
        y=x.copy()
        y[3],y[77]=y[77],y[3]
        r=dict(a=[69],b=[77],keys=[(1,3),(71,77)],j=69,end=70,neutral=x,early=x,late=y)
        z=move(r)
        self.assertEqual(z[2][47],69)
        self.assertEqual(z[3][47],77)
        self.assertGreater(z[2].index(77),47)
        self.assertGreater(z[4].index(77),47)


if __name__=='__main__':
    unittest.main()
