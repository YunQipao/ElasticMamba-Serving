import unittest

import numpy as np

from elasticmamba.phase14_stats import cases, ci, evaluate_pair, margins, measures
from elasticmamba.phase14_diagnostics import diagnostics, stride_panel, crossed_panel


class Statistics(unittest.TestCase):
    def test_change_direction_and_ties(self):
        x=np.zeros((3,3,2,2))
        x[:,1,0,0]=[1,0,2]
        x[:,2,0]=[[2,2],[1,0],[2,1]]
        x[:,1,1,1]=3
        s=measures(x,.5)
        np.testing.assert_array_equal(s['effect'],[1,-1,0])
        np.testing.assert_allclose(s['target_loss']+s['rival_gain'],s['raw_loss'])
        np.testing.assert_array_equal(margins(x)[:,1,1],[3,3,3])
        np.testing.assert_equal(np.sign(s['early']),np.sign(s['scaled']))

    def test_empty_is_not_zero(self):
        x=np.ones((4,3,2,2))
        y=x.copy()
        y[:,1,0,0]=10
        out=evaluate_pair(x,y,x,y,.5,.5,True)
        self.assertEqual(out['scaled0.75']['excluded'],4)
        self.assertIsNone(out['scaled0.75']['effect'])
        self.assertIsNone(ci([]))
        self.assertEqual(ci([0]*4),[0.,0.,0.])

    def test_family_integrity(self):
        with self.assertRaises(AssertionError):
            cases(dict(rows=[dict(i=1,task='color',scores=[])]),'color')

    def test_quarantine(self):
        rec={'rows':[dict(passed=False,rel=.01,absolute=.001)]}
        result=diagnostics({'direct_Pnative':rec,'rescue_Pfull':rec},ci)
        self.assertFalse(result['results'])
        self.assertEqual(result['gates']['direct_Pnative']['valid'],0)


    def test_crossing_interaction(self):
        raw={}
        for model in ('Pfull','Pnative'):
            items=[]
            for t in ('color','number','relation'):
                right,wrong=[1.,0.],[0.,1.]
                seq=[right]*4 if model=='Pfull' else [right,right,wrong,wrong]
                items.extend(dict(i=i,task=t,scores=seq) for i in range(256))
            raw['stride_'+model]=dict(checkpoint='dummy',rows=items,seed=148101)
            raw['main_'+model]=dict(checkpoint='dummy')
        self.assertEqual(stride_panel(raw,ci)['Pnative.color']['crossing'],[1.,1.,1.])

    def test_name_polarity(self):
        scores={j+k:[1.,0.] for j in ('E','L') for k in ('first','last','pre','post','both','other')}
        scores['Efirst']=scores['Llast']=[0.,1.]
        rows=[dict(task=t,i=i,scores=scores) for t in ('color','number','relation') for i in range(96)]
        effect=crossed_panel({'keys_Pfull':dict(rows=rows)},ci)['Pfull.number']['effect']
        self.assertEqual(effect['same_name'],[1.,1.,1.])


if __name__=='__main__':
    unittest.main()
