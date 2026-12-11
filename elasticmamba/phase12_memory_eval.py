"""Complete-answer, random-target memory evaluation with independent fact-family units."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase10_native import Models
from .phase12_functions import memory_tasks
from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase9_eval import token_probabilities


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','basis','tokenizer','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    for key in ('order','plans','ghost'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--evaluate',nargs='+',required=True)
    parser.add_argument('--seed',type=int,default=12047)
    parser.add_argument('--count',type=int,default=384)
    parser.add_argument('--controls',action='store_true')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tok=Tokenizer.from_file(str(args.tokenizer))
    rows=memory_tasks(tok,args.seed,args.count)
    models=Models(args)
    result={}
    jobs=[]
    for row in rows:
        histories=[row['history']]
        if args.controls:
            peers=[p for p in rows if p['domain']==row['domain'] and p['load']==row['load']
                   and p['condition']==row['condition'] and p['id']!=row['id']
                   and row['queried_key'] not in p['fact_keys']]
            if not peers:raise ValueError('no query-key-free matched-load control')
            other=min(peers,key=lambda p:p['id'])
            histories.extend(([],other['history']))
        jobs.extend((h+row['suffix'],a) for h in histories for a in row['choices'])
    for spec in args.evaluate:
        name,layout,saved=spec.split(':',2)
        model,bases=models.build(layout,train=bool(saved))
        if saved:
            values=torch.load(saved,weights_only=True,map_location=args.device)
            if set(values)!=set(dict(model.named_parameters())):raise ValueError('adapter mismatch')
            model.load_state_dict(values,strict=False)
            for layer in model.layers:layer.merge_bc()
        probabilities=token_probabilities(model,jobs,args.device,bases=bases,batch=8)
        observations=[]
        for i,row in enumerate(rows):
            stride=12 if args.controls else 4
            scores=[float(np.mean(p)) for p in probabilities[stride*i:stride*i+4]]
            gold=row['gold']
            observations.append({'id':row['id'],'domain':row['domain'],'condition':row['condition'],
                                 'target_position':row['target_position'],'load':row['load'],
                                 'answer_tokens':len(row['choices'][gold]),
                                 'correct':int(np.argmax(scores))==gold,
                                 'margin':scores[gold]-max(x for k,x in enumerate(scores) if k!=gold)})
            if args.controls:
                for offset,key in ((4,'no_history'),(8,'unrelated_history')):
                    values=[float(np.mean(p)) for p in probabilities[stride*i+offset:stride*i+offset+4]]
                    observations[-1][key+'_matches_original_answer']=int(np.argmax(values))==gold
        result[name]={'layout':layout,'checkpoint_sha256':sha256(Path(saved)) if saved else None,
                      'seed':args.seed,'families':args.count,'scores':observations,
                      'scope':'Four full-answer candidates; random queried record; near/far paired by fact family; not official MQAR.',
                      'controls':args.controls,'label_load_orthogonal':args.seed in (12037,12047,12057)}
        emit(args.output,result)
        print('memory_done',name,flush=True)
        del model,bases
        gc.collect()


if __name__=='__main__':main()
