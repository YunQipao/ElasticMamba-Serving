import copy
import json
import unittest
from elasticmamba.phase12_retention_analysis import compare,endpoints,wilson
from elasticmamba.phase12_replay_quality_stats import historical_summary


def arm():
    return {'scores':[{'id':str(i),'domain':d,'condition':c,'correct':i%2==0}
                       for d in ('color','number','relation') for c in ('near','far') for i in range(128)]}


class MemoryUnitTests(unittest.TestCase):
    def test_repeated_near_far_are_separate_endpoints_not_extra_families(self):
        a=arm();self.assertEqual({len(v) for v in endpoints(a).values()},{128})
        a['scores'].append(dict(a['scores'][0]))
        with self.assertRaisesRegex(ValueError,'repeated family'):endpoints(a)

    def test_pairing_refuses_changed_fact_families(self):
        a=arm();b=copy.deepcopy(a);b['scores'][0]['id']='different'
        with self.assertRaisesRegex(ValueError,'unpaired families'):compare(a,b,.05/18)

    def test_public_historical_summary_clusters_and_removes_identifiers(self):
        raw={'language':[{'family':'case-private-a','cluster':'private-source-one','nll':1.},
                         {'family':'case-private-b','cluster':'private-source-one','nll':3.},
                         {'family':'case-private-c','cluster':'private-source-two','nll':5.}]}
        out=historical_summary(raw)
        self.assertEqual(out['language']['clusters'],2)
        self.assertEqual(out['language']['mean_cluster_value'],3.5)
        self.assertEqual(out['language']['mean_observation_value'],3.)
        self.assertNotIn('private',json.dumps(out))

    def test_chance_floor_requires_lower_bound(self):
        weak=wilson(40,128,.05/6);strong=wilson(80,128,.05/6)
        self.assertGreater(weak['mean'],.25);self.assertLess(weak['lo'],.25)
        self.assertGreater(strong['lo'],.25)

if __name__=='__main__':unittest.main()
