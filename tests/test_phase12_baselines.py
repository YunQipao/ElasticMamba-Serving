"""Strong-row baseline correctness and explicit gradient negative controls."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from elasticmamba.checkpoint_gate import fp32_distance, passes
from elasticmamba.phase10_native import partial_bc
from elasticmamba.phase12_provenance import canonical_index, question_key, title_key
from elasticmamba.phase12_functions import memory_tasks,loss_values
from elasticmamba.phase12_curves import cue_target
from elasticmamba.phase12_history_sources import coqa_title, extend as history_exclusions
from elasticmamba.phase12_memory_stats import contrast
from elasticmamba.phase12_resource_stats import summarize as resource_summary
from tests.test_phase11_checkpoint import model
from elasticmamba.phase9_native import Task


class WiderBaselineTest(unittest.TestCase):
    def test_orthogonal_memory_labels_cross_every_load(self):
        class Tokens:
            def encode(self,text,add_special_tokens=False):
                return SimpleNamespace(ids=list(text.encode()))
        for seed,count,expected in ((12047,384,16),(12057,768,32),(12037,96,4)):
            rows=memory_tasks(Tokens(),seed,count)
            counts=Counter((r['domain'],r['load'],r['gold']) for r in rows if r['condition']=='near')
            self.assertEqual(len(counts),3*2*4)
            self.assertEqual(set(counts.values()),{expected})
            self.assertGreater(len({r['target_position'] for r in rows}),4)

    def test_actual_recovery_objective_uses_frozen_teacher(self):
        student=model();teacher=copy.deepcopy(student)
        task=Task([1,4,8,2],[9],[3,6],'objective-check')
        ce,objective=loss_values(student,task,None,'cpu',teacher)
        self.assertAlmostEqual(float(objective.detach()),.75*float(ce.detach()),places=6)
        objective.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertGreater(sum(float(p.grad.square().sum()) for p in student.parameters() if p.grad is not None),0.)

    def test_historical_sources_cover_dialogue_article_identity(self):
        base={'excluded_articles':['enwiki:1'],'prior_full_shingles':[]}
        canonical={name:{'pageid':i} for i,name in enumerate(('Alpha','Beta','Gamma','Delta'),1)}
        sentence=' '.join('term'+str(i) for i in range(24))
        quac={'data':[{'title':'Beta','background':sentence,'paragraphs':[{'context':sentence,'qas':[{'question':'Which fact?'}]}]}]}
        coqa={'data':[{'source':'wikipedia','filename':'Gamma.txt','story':sentence,'questions':[{'input_text':'Which detail?'}]}]}
        result,report=history_exclusions(base,canonical,quac,[coqa],{'squad_train':{'data':[{'title':'Delta'}]}})
        self.assertEqual(set(result['excluded_articles']),{'enwiki:1','enwiki:2','enwiki:3','enwiki:4'})
        self.assertGreater(len(result['prior_full_shingles']),0)
        self.assertEqual(coqa_title('TitleTitle_'+'a'*40),'Title')
        self.assertEqual(coqa_title('Title_'+'a'*40),'Title_'+'a'*40)

    def test_reconstruction_uses_unique_literal_cue_and_next_text(self):
        class Tokens:
            def decode(self,ids,skip_special_tokens=False):return bytes(ids).decode()
        tok=Tokens();history=list(('distinct prefix ABC123 '+ 'repeat '*30+' final distinct tail XYZ987654321').encode())
        cut,cue,target=cue_target(tok,history);text=tok.decode(history)
        self.assertEqual(text.count(cue),1)
        self.assertTrue(text.partition(cue)[2].startswith(tok.decode(target)))
        self.assertEqual(target,history[cut:cut+8])
        with self.assertRaises(ValueError):cue_target(tok,list(b'x'*65))

    def test_resource_acceptance_requires_quality_assets_and_clean_window(self):
        assets={k:{'sha256':'asset'} for k in ('pretrained_weights','config','basis','packed_source')}
        for invalid in (None,'quality','assets','contention','graph'):
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);quality=root/'quality-source-validated';quality.mkdir()
                q={'checkpoint_sha256':'checkpoint','layout':'native96','fixture_sha256':'fixture','basis_sha256':'asset','order_sha256':None}
                payload=json.dumps(q).encode();(quality/'one-quality.json').write_bytes(payload)
                probe={'fixture_sha256':'fixture','gate':{'pass':True},'documents':8}
                row={'batch':16,'prefill':128,'decode':128,'gates':[{'allclose':True,'relative_l2':1e-5,'max_abs':1e-5}],'layout':'native96','checkpoint_sha256':'checkpoint',
                     'quality_sha256':hashlib.sha256(payload).hexdigest(),'passed':True,
                     'quality_probe':probe,'input_fingerprints':{**{k:'asset' for k in assets},'executor':'executor'},
                     'benchmark':{'graph_pass':True,'graph_gate':{'step_logits':[{'allclose':True,'relative_l2':1e-5,'max_abs':1e-5}]},'timing':{'graph':[{'request_ms':100.}]}},
                     'cold_process_stages':{'first_request_finite':True},
                     'conv_bytes':160,'ssm_bytes':1600,'weight_and_packed_buffer_bytes':1000,'basis_bytes':0,'ranks':[96]}
                window={'clean':invalid!='contention','maximum_observed_cuda_contexts':1,'exit_code':0}
                if invalid=='graph':row['benchmark']['graph_gate']['step_logits'][0]['relative_l2']=3e-5
                if invalid=='quality':row['quality_sha256']='unbound'
                if invalid=='assets':row['input_fingerprints']['basis']='changed'
                perf=root/'performance-source-validated';(perf/'measurements').mkdir(parents=True);(perf/'windows').mkdir()
                name='native96-b16-h128-d128-r1-attempt1'
                (perf/'measurements'/(name+'.json')).write_text(json.dumps(row))
                (perf/'windows'/(name+'-window.json')).write_text(json.dumps(window))
                result=resource_summary(root,assets,'executor','fixture')
                self.assertEqual(len(result['rejected_attempts']),int(invalid is not None))
                self.assertFalse(next(iter(result['conditions'].values()))['formal_complete'])

    def test_repeated_distances_are_not_extra_independent_families(self):
        left={'scores':[{'id':str(i),'domain':'number','condition':distance,'correct':True}
                        for i in range(2) for distance in ('near','far')]}
        right={'scores':[dict(row,correct=False) for row in left['scores']]}
        result=contrast(left,right,.05/18)
        self.assertEqual(set(result),{'number:near','number:far'})
        for value in result.values():
            self.assertEqual(value['n'],2)
            self.assertEqual(value['mean'],1.)
            self.assertEqual(value['counts']['new_correct'],2)
        right['scores'][0]['id']='different_family'
        with self.assertRaises(ValueError):contrast(left,right,.05/18)

    def test_source_encoding_and_placeholder_join(self):
        self.assertEqual(question_key('A line is called ____'),question_key('A line is called -- --'))
        self.assertEqual(title_key('Saint_Barth%C3%A9lemy'),'Saint Barthélemy')
        self.assertEqual(title_key('Bill_%26_Melinda'),'Bill & Melinda')
        with self.assertRaises(ValueError):
            canonical_index({'A_B':{'pageid':1},'A B':{'pageid':2}})

    def test_equal_initial_function_wider_rows_receive_gradients(self):
        selected=model()
        for layer in selected.layers:
            layer.adapted.clear()
            partial_bc(layer,3)
        wider=model()
        q=torch.linalg.qr(torch.randn(4,4,generator=torch.Generator().manual_seed(1201)))[0][:,:3]
        bases=[q,q]
        ids=torch.tensor([[1,4,8,2,9,3,6],[2,7,1,5,4,6,9]])
        positions=torch.tensor([[4,6],[4,6]])
        left=selected(ids,positions=positions,bases=bases)
        right=wider(ids,positions=positions,bases=bases)
        self.assertTrue(passes(fp32_distance(left,right)))
        self.assertEqual(sum(p.numel() for p in selected.parameters())*4,
                         sum(p.numel() for p in wider.parameters())*3)
        F.cross_entropy(right.flatten(0,1),torch.tensor([3,4,5,6])).backward()
        self.assertGreater(float(wider.layers[0].adapted['w_in'].grad[[3,7]].norm()),1e-9)
        with torch.no_grad():
            wider.layers[0].adapted['w_in'][3].add_(.1)
        self.assertFalse(torch.equal(wider(ids,positions=positions,bases=bases),left))

    def test_partial_merge_keeps_exact_updated_function(self):
        current=model()
        for layer in current.layers:
            layer.adapted.clear()
            partial_bc(layer,3)
            with torch.no_grad():layer.adapted['w_conv'].add_(.007)
        ids=torch.tensor([[1,4,8,2,9,3,6]])
        expected=current(ids)
        for layer in current.layers:layer.merge_bc()
        self.assertTrue(passes(fp32_distance(current(ids),expected)))
        self.assertEqual(sum(p.numel() for p in current.parameters()),0)


if __name__=='__main__':unittest.main()
