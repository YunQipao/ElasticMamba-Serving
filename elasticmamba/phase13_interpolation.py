"""Same-coordinate parameter interpolation and checkpoint-bound bounded evaluation."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from .phase10_native import Models
from .phase12_memory_eval import token_probabilities
from .phase13_tasks import memory_tasks
from .phase9_eval import read_fixture,evaluate
from .phase7_cache import cached_forward
from .checkpoint_gate import fp32_distance,passes
from .phase7_native_language import sha256
from .phase5_evaluation import emit


def interpolate(left,right,alpha):
    if not 0<=alpha<=1 or left.keys()!=right.keys():raise ValueError('incompatible endpoint keys/alpha')
    out={}
    for key,x in left.items():
        y=right[key]
        if x.shape!=y.shape or x.dtype!=y.dtype or not x.is_floating_point():raise ValueError('incompatible parameter shape/dtype')
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError('nonfinite endpoint')
        out[key]=x.clone() if alpha==0 else y.clone() if alpha==1 else (1-alpha)*x+alpha*y
    return out


def merge_gate(model,bases,device):
    rng=torch.Generator().manual_seed(13091);ids=torch.randint(1000,(1,33),generator=rng).to(device);tokens=[17,23,31,19]
    with torch.inference_mode():
        before,caches=cached_forward(model,ids,bases=bases);saved=[(x.conv.clone(),x.state.clone()) for x in caches]
        steps=[]
        for token in tokens:
            value,caches=cached_forward(model,torch.tensor([[token]],device=device),caches,bases=bases)
            steps.append((value.clone(),[(x.conv.clone(),x.state.clone()) for x in caches]))
        for layer in model.layers:layer.merge_bc()
        after,caches=cached_forward(model,ids,bases=bases);metrics={'prefill':[fp32_distance(after,before)],'conv':[],'ssm':[],'decode':[]}
        for cache,(conv,state) in zip(caches,saved):metrics['conv'].append(fp32_distance(cache.conv,conv));metrics['ssm'].append(fp32_distance(cache.state,state))
        for token,(expected,states) in zip(tokens,steps):
            value,caches=cached_forward(model,torch.tensor([[token]],device=device),caches,bases=bases);metrics['decode'].append(fp32_distance(value,expected))
            for cache,(conv,state) in zip(caches,states):metrics['conv'].append(fp32_distance(cache.conv,conv));metrics['ssm'].append(fp32_distance(cache.state,state))
    ok=all(passes(v) for values in metrics.values() for v in values)
    if not ok:raise RuntimeError('merged/unmerged strictFP32 gate failed')
    return {'passed':ok,'metrics':metrics,'remaining_parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'online_basis_bytes':sum(b.numel()*b.element_size() for b in bases) if bases else 0}


def memory_score(model,bases,tok,device,split,count,seed,batch):
    rows=memory_tasks(tok,seed,count,split);jobs=[(r['history']+r['suffix'],a) for r in rows for a in r['choices']]
    ps=token_probabilities(model,jobs,device,bases,batch=batch);out=[]
    for i,r in enumerate(rows):
        v=[float(np.mean(x)) for x in ps[4*i:4*i+4]];g=r['gold']
        out.append({k:r[k] for k in ('id','domain','condition','load','target_position') }|{'correct':int(np.argmax(v))==g,'margin':v[g]-max(x for j,x in enumerate(v) if j!=g)})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','basis','tokenizer','benchmark','output','order'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('left','right','checkpoint'):p.add_argument('--'+k,type=Path)
    p.add_argument('--layout',default='native96');p.add_argument('--name',default='interpolation')
    p.add_argument('--alphas',type=float,nargs='+',default=[0,.25,.5,.75,1]);p.add_argument('--split',choices=('development','blind'),required=True)
    p.add_argument('--memory-count',type=int,required=True);p.add_argument('--memory-seed',type=int,required=True)
    p.add_argument('--open-limit',type=int,default=0);p.add_argument('--batch',type=int,default=8);p.add_argument('--device',default='cuda')
    a=p.parse_args();a.ghost=a.plans=None;torch.set_num_threads(2);
    if a.device.startswith("cuda"):torch.cuda.set_per_process_memory_fraction(.65)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.output.mkdir(parents=True,exist_ok=True);models=Models(a);tok=Tokenizer.from_file(str(a.tokenizer));fixture=read_fixture(a.benchmark)
    # Correct-context development only; confirmation retains no/unrelated/counterfactual histories.
    if a.split=='development':
        for row in fixture['eval']['development']:row['histories']={'correct':row['histories']['correct']}
    if a.checkpoint:specs=[(a.name,None,a.checkpoint)]
    elif a.left and a.right:specs=[(a.name+'-a'+str(int(100*x)).zfill(3),x,None) for x in a.alphas]
    else:specs=[(a.name,None,None)]
    for name,alpha,saved in specs:
        output=a.output/(name+'.json')
        if output.exists() or (a.output/(name+'.pt')).exists():raise FileExistsError('preserve existing evaluation/checkpoint '+name)
        start=time.perf_counter();train=bool(a.left or saved);model,bases=models.build(a.layout,train=train);digest=None;endpoint=None
        if a.left:
            left=torch.load(a.left,weights_only=True,map_location=a.device);right=torch.load(a.right,weights_only=True,map_location=a.device)
            values=interpolate(left,right,alpha);assert set(values)==set(dict(model.named_parameters()));model.load_state_dict(values,strict=False)
            endpoint={'left_sha256':sha256(a.left),'right_sha256':sha256(a.right),'alpha':alpha,'order_sha256':sha256(a.order)}
            path=a.output/(name+'.pt');torch.save({k:v.cpu() for k,v in values.items()},path);digest=sha256(path);del left,right,values
        elif saved:
            values=torch.load(saved,weights_only=True,map_location=a.device);assert set(values)==set(dict(model.named_parameters()));model.load_state_dict(values,strict=False);del values;digest=sha256(saved)
        gate=merge_gate(model,bases,a.device) if train else None
        with torch.inference_mode():
            qa=evaluate(model,fixture,tok,a.device,bases=bases,splits=(a.split,),open_limit=a.open_limit,batch=a.batch)
            memory=memory_score(model,bases,tok,a.device,'development' if a.split=='development' else 'confirmation',a.memory_count,a.memory_seed,a.batch)
        emit(output,{'name':name,'layout':a.layout,'checkpoint_sha256':digest,'interpolation':endpoint,'order_sha256':sha256(a.order),'basis_sha256':sha256(a.basis),'fixture_sha256':sha256(a.benchmark),'tokenizer_sha256':sha256(a.tokenizer),'split':a.split,'merge_gate':gate,'qa':qa,'memory':memory,'memory_seed':a.memory_seed,'memory_families':a.memory_count,'wall_s':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        print('EVAL_DONE',name,flush=True);del model,bases;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
