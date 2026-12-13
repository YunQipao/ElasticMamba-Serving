"""Read-only numerical audit of every privately stored supervised-position cache entry."""
import argparse,gc,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import torch
from tokenizers import Tokenizer
from .phase13_tasks import memory_tasks
from .phase13_replay import build_tasks,task_key
from .phase9_native import Task,pack
from .phase5_reference import checkpoint,ReferenceMamba
from .phase7_native_language import sha256
from .phase5_evaluation import emit
from .checkpoint_gate import fp32_distance,passes

class ShapeSampler:
    def sample(self,recipe,step):return [Task([1],[],[1]*128,'shared_language') for _ in range(4)],128


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','tokenizer','cache','metadata','allocation','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.4)
    meta=json.loads(a.metadata.read_text());namespace=meta['teacher_namespace'];weights=json.loads(a.allocation.read_text())['weights'];tok=Tokenizer.from_file(str(a.tokenizer));rows=memory_tasks(tok,13057,96,'train');tasks={};sampler=ShapeSampler()
    for policy in ('RANDOM','DEFICIT'):
        for step in range(1,681):
            for t in build_tasks(sampler,rows,13107,policy,weights,step):
                if t.label.startswith('retention:'):tasks[task_key(t,namespace)]=t
    for row in [r for r in rows if r['condition']=='near'][:4]:
        t=Task(row['history'],row['suffix'],row['choices'][row['gold']],'retention:'+row['domain']);tasks[task_key(t,namespace)]=t
    files=sorted((a.cache/namespace).glob('*.pt'));assert files and all(f.stem in tasks for f in files)
    w,count=checkpoint(a.model,a.device);teacher=ReferenceMamba(w,count);del w;gc.collect();metrics=[];fresh_positions=0;calls=0;negative=False;start=time.perf_counter();seen=[]
    ordered=sorted(files,key=lambda f:len(tasks[f.stem].history+tasks[f.stem].suffix+tasks[f.stem].target[:-1]))
    with torch.inference_mode():
        for offset in range(0,len(ordered),8):
            fs=ordered[offset:offset+8];batch=[tasks[f.stem] for f in fs];width=max(len(t.history+t.suffix+t.target[:-1]) for t in batch);ids,pos,_,_=pack(batch,width,a.device);fresh=teacher(ids,positions=pos).log_softmax(-1);fresh_positions+=ids.numel();calls+=1
            for i,(file,task) in enumerate(zip(fs,batch)):
                x=torch.load(file,weights_only=True,map_location='cpu');assert x['key']==file.stem and x['namespace']==namespace;assert hashlib.sha256(x['logp'].contiguous().numpy().tobytes()).hexdigest()==x['logp_sha256']
                value=x['logp'].to(a.device);m=fp32_distance(value,fresh[i,:len(task.target)]);assert passes(m);metrics.append(m);seen.append(sha256(file))
                if not negative:
                    broken=value.clone();broken[0,0]+=1.;assert not passes(fp32_distance(broken,fresh[i,:len(task.target)]));negative=True
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    emit(a.output,{'passed':True,'namespace':namespace,'entries':len(files),'all_payload_sha256_pass':True,'cache_files_digest':hashlib.sha256(''.join(seen).encode()).hexdigest(),'cache_storage_bytes':sum(f.stat().st_size for f in files),'maximum_absolute_error':max(x['max_abs'] for x in metrics),'maximum_relative_l2':max(x['relative_l2'] for x in metrics),'allclose_all_entries':all(x['allclose'] for x in metrics),'negative_control_rejected':negative,'fresh_teacher_padded_positions':fresh_positions,'fresh_teacher_forwards':calls,'wall_s':time.perf_counter()-start,'scope':'Read-only verification of every cached FP32 full-vocabulary training target against freshly batched teacher output. No checkpoint update, no data/model selection, no cached tensors exported. Numerical audit cost is separate from training cost.'})

if __name__=='__main__':main()
