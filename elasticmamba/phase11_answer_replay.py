"""Answer-position replay with cost-matched language microbatches."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase8_data import examples, synthetic
from .phase9_eval import read_fixture
from .phase9_native import Schedule, Task, pack
from .phase10_native import Models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','tokenizer','fixture','history','basis','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    for key in ('ghost','order','plans'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--layout',required=True)
    parser.add_argument('--recipe',choices=('R0','R05'),required=True)
    parser.add_argument('--steps',type=int,default=680)
    parser.add_argument('--microbatch',type=int,default=8)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(11103)
    tok=Tokenizer.from_file(str(args.tokenizer))
    old=read_fixture(args.history)
    sampler=Schedule(read_fixture(args.fixture),old['language_train'],tok,11103,288)
    memory=[p for i,f in enumerate(synthetic(tok,'train',768))
            for p in examples(tok,f,'narrative' if i%2 else 'table') if len(p.ids)<=288]
    if not memory:raise ValueError('no replay examples')
    models=Models(args)
    model,bases=models.build(args.layout,train=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    counts=Counter();curve=[];teacher_s=0.;start=time.perf_counter();fingerprint=hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=True,exist_ok=True)
    for step in range(1,args.steps+1):
        tasks,_=sampler.sample('B',step)
        if step%4:
            # 25/512 targets at language steps, 12,750/263,243 over680 steps.
            tasks[0]=Task(tasks[0].history,tasks[0].suffix,tasks[0].target[:-25],'shared_language')
            rng=np.random.default_rng(11_103_000+step)
            for _ in range(25):
                item=memory[int(rng.integers(len(memory)))]
                length=len(item.ids)
                doc=old['language_train'][int(rng.integers(len(old['language_train'])))]
                offset=int(rng.integers(len(doc)-length-1))
                if args.recipe=='R05':
                    task=Task(list(item.ids),[],[item.choices[item.gold]],'retention:answer')
                else:
                    task=Task(doc[offset:offset+length],[],[doc[offset+length]],'matched_language:answer')
                tasks.append(task)
        total=sum(len(t.target) for t in tasks)
        counts['supervised']+=total
        optimizer.zero_grad(set_to_none=True)
        loss_value=0.
        for begin in range(0,len(tasks),args.microbatch):
            batch=tasks[begin:begin+args.microbatch]
            ids,pos,target,valid=pack(batch,288,args.device)
            fingerprint.update(repr(batch).encode())
            for task in batch:counts[task.label]+=len(task.target)
            counts['padded_teacher_tokens']+=ids.numel();counts['teacher_forwards']+=1
            counts['actual_input_tokens']+=sum(len(t.history+t.suffix+t.target[:-1]) for t in batch)
            tick=time.perf_counter()
            with torch.no_grad():teacher=models.teacher(ids,positions=pos).log_softmax(-1)
            torch.cuda.synchronize();teacher_s+=time.perf_counter()-tick
            logits=model(ids,positions=pos,bases=bases)
            ce=F.cross_entropy(logits[valid],target[valid],reduction='sum')
            kd=F.kl_div(logits.log_softmax(-1),teacher,log_target=True,reduction='none').sum(-1)[valid].sum()
            loss=(.75*ce+.25*kd)/total
            loss.backward();loss_value+=float(loss.detach())
            del ids,pos,target,valid,teacher,logits,ce,kd,loss
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step%64==0 or step==args.steps:
            curve.append([step,loss_value]);print(args.recipe,args.layout,step,loss_value,flush=True)
        if step in (84,args.steps):
            name=f'{args.recipe}-{args.layout}-11103-{step}'
            path=args.output/(name+'.pt')
            torch.save({k:v.detach().cpu() for k,v in model.named_parameters()},path)
            emit(args.output/(name+'-training.json'),{'recipe':args.recipe,'layout':args.layout,'seed':11103,
                 'step':step,'objective':'ordinary-answer-replay','counts':dict(counts),'curve':curve,
                 'microbatch':args.microbatch,
                 'wall_s':time.perf_counter()-start,'teacher_s':teacher_s,
                 'trainable_parameters':sum(p.numel() for p in model.parameters()),
                 'peak_training_bytes':torch.cuda.max_memory_allocated(),
                 'schedule_sha256':fingerprint.hexdigest(),'checkpoint_sha256':sha256(path)})


if __name__=='__main__':main()
