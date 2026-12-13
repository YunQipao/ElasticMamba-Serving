import unittest
from collections import Counter
from types import SimpleNamespace
import torch
from elasticmamba.phase13_tasks import memory_tasks
from elasticmamba.phase13_interpolation import interpolate,merge_gate
from tests.test_phase11_checkpoint import model

class Tokens:
    def encode(self,text,add_special_tokens=False):return SimpleNamespace(ids=list(text.encode()))

class RecoveryTest(unittest.TestCase):
    def test_interpolation_exact_endpoints_and_rejects_bad_shapes(self):
        a={'bc':torch.tensor([1.,2.])};b={'bc':torch.tensor([3.,6.])}
        self.assertTrue(torch.equal(interpolate(a,b,0)['bc'],a['bc']))
        self.assertTrue(torch.equal(interpolate(a,b,1)['bc'],b['bc']))
        self.assertTrue(torch.equal(interpolate(a,b,.25)['bc'],torch.tensor([1.5,3.])))
        with self.assertRaises(ValueError):interpolate(a,{'bc':torch.ones(3)},.5)
        with self.assertRaises(ValueError):interpolate(a,{'other':torch.ones(2)},.5)
        with self.assertRaises(ValueError):interpolate(a,{'bc':torch.tensor([float('nan'),1.])},.5)

    def test_new_pools_balance_labels_and_keep_families_disjoint(self):
        pools=[]
        for seed,split in [(13057,'train'),(13017,'development'),(13027,'confirmation')]:
            rows=memory_tasks(Tokens(),seed,96,split);pools.append({r['id'] for r in rows})
            c=Counter((r['domain'],r['load'],r['gold']) for r in rows if r['condition']=='near')
            self.assertEqual(len(c),24);self.assertEqual(set(c.values()),{4})
            self.assertEqual(len({r['id'] for r in rows}),96)
        self.assertFalse(pools[0]&pools[1] or pools[1]&pools[2] or pools[0]&pools[2])

    def test_merged_interpolation_preserves_prefill_decode_and_all_states(self):
        current=model()
        left={k:p.detach().clone() for k,p in current.named_parameters()}
        right={k:p+.001 for k,p in left.items()}
        current.load_state_dict(interpolate(left,right,.5),strict=False)
        # Small synthetic vocabulary for the same actual state-cache path.
        from unittest.mock import patch
        real=torch.randint
        def bounded(high,size,**kwargs):return real(min(high,23),size,**kwargs)
        # Decode tokens must also be inside this fixture's vocabulary.
        with patch('elasticmamba.phase13_interpolation.torch.randint',side_effect=bounded):
            # Use a larger tied vocabulary, preserving all internal dimensions.
            current.embedding=torch.cat([current.embedding,current.embedding],0)
            result=merge_gate(current,None,'cpu')
        self.assertTrue(result['passed']);self.assertEqual(result['remaining_parameter_bytes'],0)


    def test_cached_teacher_preserves_full_values_and_student_gradients(self):
        import tempfile,copy
        from pathlib import Path
        from elasticmamba.phase13_replay import TeacherCache,cache_gate,task_key
        from elasticmamba.phase9_native import Task
        student=model();teacher=copy.deepcopy(student)
        tasks=[Task([1,2,4],[],[3,7],'retention:number'),Task([2,6,9,3],[],[4],'retention:relation')]
        with tempfile.TemporaryDirectory() as tmp:
            cache=TeacherCache(teacher,tmp,'same-teacher','cpu')
            gate=cache_gate(student,teacher,None,tasks,cache,'cpu');self.assertTrue(gate['passed'])
            cold=cache.get(tasks[0]);warm=cache.get(tasks[0]);self.assertTrue(torch.equal(cold,warm))
            self.assertEqual(cache.counts['misses'],2);self.assertEqual(cache.cold_counts['teacher_forwards'],2)
            path=Path(tmp)/(task_key(tasks[0],'same-teacher')+'.pt')
            value=torch.load(path,weights_only=True);value['namespace']='wrong-teacher';torch.save(value,path)
            with self.assertRaises(ValueError):cache.get(tasks[0])


    def test_paired_statistics_reject_unmatched_fact_families(self):
        import numpy as np
        from elasticmamba.phase13_statistics import paired
        with self.assertRaises(ValueError):paired({'one':1.},{'other':0.},.05,np.random.default_rng(1))
        x=paired({'one':1.,'two':0.},{'one':1.,'two':1.},.05,np.random.default_rng(1))
        self.assertEqual(x['n'],2);self.assertEqual(x['paired_outcomes']['new_error'],1)

if __name__=='__main__':unittest.main()
