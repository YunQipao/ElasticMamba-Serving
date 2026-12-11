"""Fixed development-only QA/continuation/reconstruction curves; no endpoint selection."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase10_native import Models
from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase9_data import digest, encode
from .phase9_eval import read_fixture, token_probabilities


def cue_target(tok,history):
    text=tok.decode(history,skip_special_tokens=False)
    for cut in sorted(range(8,len(history)-7),key=lambda k:(abs(k-len(history)//2),k)):
        cue=tok.decode(history[cut-8:cut],skip_special_tokens=False).lstrip()
        target=history[cut:cut+8]
        visible=tok.decode(target,skip_special_tokens=False)
        if len(cue)<8 or cue!=cue.rstrip() or any(c in cue for c in ('"','\n','\r')):continue
        if text.count(cue)==1 and text.partition(cue)[2].startswith(visible):return cut,cue,target
    raise ValueError('no unique literal reconstruction cue; preserve integrity failure')


def tasks_for(tok,row):
    history=row['histories']['correct'];_,cue,target=cue_target(tok,history)
    prompt=history+encode(tok,'\nQuote the next text immediately after "'+cue+'":')
    return ([(history+row['suffix'],choice) for choice in row['choices']]
            +[(history,row['continuation'][:8]),(prompt,target)])


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','basis','tokenizer','benchmark','output'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('order','plans','ghost'):p.add_argument('--'+key,type=Path)
    p.add_argument('--evaluate',nargs='+',required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tok=Tokenizer.from_file(str(a.tokenizer));fixture=read_fixture(a.benchmark);rows=[]
    for domain in ('naturalquestions','triviaqa'):
        source=[r for r in fixture['eval']['development'] if r['source']==domain]
        rows.extend(sorted(source,key=lambda r:digest('p12-function-curve:'+r['cluster']))[:16])
    if len(rows)!=32 or len({r['cluster'] for r in rows})!=32:raise ValueError('development needs32 distinct source articles')
    jobs=[job for row in rows for job in tasks_for(tok,row)];models=Models(a);output={}
    for spec in a.evaluate:
        name,layout,saved=spec.split(':',2);model,bases=models.build(layout,train=bool(saved))
        if saved:
            values=torch.load(saved,weights_only=True,map_location=a.device)
            if set(values)!=set(dict(model.named_parameters())):raise ValueError('checkpoint/layout mismatch')
            model.load_state_dict(values,strict=False)
            for layer in model.layers:layer.merge_bc()
            del values
        probabilities=token_probabilities(model,jobs,a.device,bases=bases,batch=16);scores=[]
        for i,row in enumerate(rows):
            values=probabilities[i*6:i*6+6];qa=[float(np.mean(v)) for v in values[:4]];gold=row['gold']
            scores.append({'id':row['id'],'cluster':row['cluster'],'source':row['source'],
                           'continuation_target_tokens':len(row['continuation'][:8]),'reconstruction_target_tokens':8,
                           'qa_correct':int(np.argmax(qa))==gold,'qa_nll':-qa[gold],
                           'continuation_nll':-float(np.mean(values[4])),
                           'cue_reconstruction_nll':-float(np.mean(values[5]))})
        output[name]={'layout':layout,'checkpoint_sha256':sha256(Path(saved)) if saved else None,
                      'fixture_sha256':sha256(a.benchmark),'basis_sha256':sha256(a.basis),'order_sha256':sha256(a.order) if a.order else None,'scores':scores,
                      'scope':'Fixed32 development articles,16/domain; five-token continuation/eight-token cue reconstruction; not blind confirmation or official benchmark'}
        emit(a.output,output);print('development_curve_done',name,flush=True)
        del model,bases;gc.collect()


if __name__=='__main__':main()
