"""Random-position, complete-answer functional tasks and paired gradient diagnosis."""
import argparse
import gc
import itertools
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase10_native import Models
from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase9_data import digest, encode
from .phase9_eval import read_fixture
from .phase9_native import Task, pack


DOMAINS = {
    'color': ('surface color', ('dark orange', 'light purple', 'pale green', 'deep blue')),
    'number': ('storage code', ('7392', '5861', '2047', '9183')),
    'relation': ('family contact', ('older sister', 'younger brother', 'maternal aunt', 'paternal uncle')),
}


def memory_tasks(tok, seed, count):
    """One independent fact family per row; all four candidates are full token strings."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        domain = tuple(DOMAINS)[i % 3]
        field, values = DOMAINS[domain]
        # Legacy seeds preserve the exact already frozen generator, including its
        # load/answer confound. New orthogonal cohorts cross all labels with each load.
        orthogonal = seed in (12037, 12047, 12057)
        load = (4, 8)[((i // 12) if orthogonal else (i // 3)) % 2]
        keys = rng.choice(100000, size=load, replace=False) + seed*100000
        target = int(rng.integers(load))
        labels = rng.integers(4, size=load)
        labels[target] = (i // 3) % 4
        style = seed % 10
        if seed in (12007, 12057):
            sentences = [f'Record {key}: the {field} is {values[value]}.' for key, value in zip(keys, labels)]
        elif seed in (12017, 12037):
            sentences = [f'Entry {key} stores {values[value]} under the heading {field}.' for key, value in zip(keys, labels)]
        else:
            sentences = [f'In this manifest, item {key} has {field} = {values[value]}.' for key, value in zip(keys, labels)]
        facts = '\n'.join(sentences)
        filler = 'The archivist reviewed an unrelated index without changing any recorded information. '*4
        for distance, text in (('near', filler+'\n'+facts), ('far', facts+'\n'+filler)):
            history = encode(tok, 'Archive:\n'+text)
            question = (f'Which {field} is recorded for record {keys[target]}?' if seed in (12007, 12057) else
                        f'Find the {field} stored in entry {keys[target]}.' if seed in (12017, 12037) else
                        f'According to the manifest, give the {field} assigned to item {keys[target]}.')
            suffix = encode(tok, '\nQuestion: '+question+'\nAnswer:')
            choices = [encode(tok, ' '+v) for v in values]
            gold = int(labels[target])
            rows.append({'id': digest(f'p12-functions:{seed}:{i}'), 'domain': domain,
                         'condition': distance, 'target_position': target, 'load': load,
                         'queried_key': int(keys[target]), 'fact_keys': [int(k) for k in keys],
                         'history': history, 'suffix': suffix, 'choices': choices, 'gold': gold})
    return rows


def loss_values(model,task,bases,device,teacher=None):
    width=len(task.history)+len(task.suffix)+len(task.target)-1
    ids,pos,labels,valid=pack([task],width,device)
    scores=model(ids,positions=pos,bases=bases)
    ce=F.cross_entropy(scores[valid],labels[valid])
    if teacher is None:return ce,ce
    with torch.no_grad():target=teacher(ids,positions=pos).log_softmax(-1)
    kd=F.kl_div(scores.log_softmax(-1),target,reduction='none',log_target=True).sum(-1)[valid].mean()
    return ce,.75*ce+.25*kd


def loss(model,task,bases,device):
    return loss_values(model,task,bases,device)[1]


def cosine(left, right, selected):
    dot = sum((left[k].double()*right[k].double()).sum() for k in selected)
    a = sum(left[k].double().square().sum() for k in selected).sqrt()
    b = sum(right[k].double().square().sum() for k in selected).sqrt()
    return {'cosine': float(dot/(a*b).clamp_min(1e-30)), 'left_norm': float(a), 'right_norm': float(b)}


def diagnose(models, args, tok):
    fixture = read_fixture(args.fixture)
    dev = sorted(fixture['eval']['validation'], key=lambda r: digest('p12-dev:'+r['id']))
    memories = memory_tasks(tok, 12037, args.bundles*3)
    memory = {(r['id'],r['condition']): r for r in memories}
    near = [r for r in memories if r['condition']=='near']
    records = {}
    for specification in args.evaluate:
        name, layout, saved = specification.split(':',2)
        model, bases = models.build(layout, train=True)
        if saved:
            values = torch.load(saved, weights_only=True, map_location=args.device)
            if set(values) != set(dict(model.named_parameters())):
                raise ValueError('checkpoint keys differ from diagnosis layout')
            model.load_state_dict(values, strict=False)
        parameters = dict(model.named_parameters())
        groups = {'BC': [k for k in parameters if k.endswith('adapted.w_in')],
                  'Conv': [k for k in parameters if not k.endswith('adapted.w_in')],
                  'all': list(parameters)}
        observations = []
        for i, qa in enumerate(dev[:args.bundles]):
            history = qa['histories']['correct']
            cut = max(8, len(history)//2)
            cue=tok.decode(history[cut-8:cut],skip_special_tokens=False).strip()
            tasks = {'qa': Task(history, qa['suffix'],qa['choices'][qa['gold']],'dev:qa'),
                     'continuation': Task(history[:-4],[],history[-4:],'dev:continuation'),
                     'reconstruction': Task(history,encode(tok,'\nQuote the next words after "'+cue+'":'),history[cut:cut+4],'dev:reconstruction')}
            for j, domain in enumerate(DOMAINS):
                row = near[i*3+j]
                if (i//8)%2:
                    row = memory[row['id'],'far']
                tasks[domain] = Task(row['history'],row['suffix'],row['choices'][row['gold']],'dev:'+domain)
            gradients, before, ce_before = {}, {}, {}
            for task_name, task in tasks.items():
                ce,value=loss_values(model,task,bases,args.device,models.teacher if args.objective=='ce-kd' else None)
                before[task_name]=float(value.detach());ce_before[task_name]=float(ce.detach())
                g = torch.autograd.grad(value, tuple(parameters.values()))
                gradients[task_name] = {k: x.detach() for k,x in zip(parameters,g)}
                del value,ce
            pairs = {a+'|'+b: {group: cosine(gradients[a],gradients[b],selected)
                              for group,selected in groups.items()}
                     for a,b in itertools.combinations(tasks,2)}
            originals = {k: p.detach().clone() for k,p in parameters.items()}
            norm = sum(x.double().square().sum() for x in gradients['qa'].values()).sqrt()
            with torch.no_grad():
                for k,p in parameters.items():
                    p.sub_(args.update_lr*gradients['qa'][k]/norm.clamp_min(1.))
                after,ce_after={},{}
                for k,task in tasks.items():
                    ce,value=loss_values(model,task,bases,args.device,models.teacher if args.objective=='ce-kd' else None)
                    after[k]=float(value);ce_after[k]=float(ce)
                for k,p in parameters.items():
                    p.copy_(originals[k])
            observations.append({'family': digest('p12-gradient:'+str(i)), 'pairs': pairs,
                                 'loss_before': before, 'loss_after_qa_update': after,
                                 'functional_ce_before':ce_before,'functional_ce_after_qa_update':ce_after,
                                 'update_lr': args.update_lr})
            print('diagnose',name,i,flush=True)
        records[name] = {'objective':args.objective,'layout':layout,'checkpoint_sha256':sha256(Path(saved)) if saved else None,
                         'trainable_parameters':sum(x.numel() for x in parameters.values()),
                         'bundles':observations,'scope':'development only; one QA gradient step, restored before next family'}
        emit(args.output,records)
        del model,bases,parameters,gradients,originals
        gc.collect()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','basis','tokenizer','fixture','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    for key in ('order','plans','ghost'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--evaluate',nargs='+',required=True)
    parser.add_argument('--bundles',type=int,default=16)
    parser.add_argument('--objective',choices=('ce','ce-kd'),default='ce')
    parser.add_argument('--update-lr',type=float,default=1e-4)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    diagnose(Models(args),args,Tokenizer.from_file(str(args.tokenizer)))


if __name__=='__main__': main()
