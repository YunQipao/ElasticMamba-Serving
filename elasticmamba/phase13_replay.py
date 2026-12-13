"""Ordinary replay with exact supervised-position teacher caching and priced budgets."""
import argparse,gc,hashlib,json,time,subprocess
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from .phase10_native import Models
from .phase13_tasks import memory_tasks
from .phase9_native import Task,Schedule,pack
from .phase9_eval import read_fixture
from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .checkpoint_gate import fp32_distance,passes


def synced(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()


def task_key(task,namespace):
    payload=json.dumps([namespace,task.history,task.suffix,task.target],separators=(',',':')).encode()
    return hashlib.sha256(payload).hexdigest()


class TeacherCache:
    """Private FP32 log-probabilities only; all target values, not top-k approximations."""
    def __init__(self,teacher,directory,namespace,device):
        self.teacher=teacher;self.directory=Path(directory);self.namespace=namespace;self.device=device
        self.directory.mkdir(parents=True,exist_ok=True);self.counts=Counter();self.seen=set();self.cold_counts=Counter()
        self.teacher_s=0.;self.read_s=0.;self.write_s=0.

    @torch.no_grad()
    def get(self,task):
        key=task_key(task,self.namespace);path=self.directory/(key+'.pt')
        width=len(task.history+task.suffix+task.target[:-1]);n=len(task.target)
        if key not in self.seen:
            self.seen.add(key);self.cold_counts['teacher_positions']+=width;self.cold_counts['teacher_forwards']+=1
            self.cold_counts['cached_values']+=n
        if path.exists():
            tick=time.perf_counter();value=torch.load(path,map_location='cpu',weights_only=True)
            if value['namespace']!=self.namespace or value['key']!=key or value['logp'].dtype!=torch.float32 or value['logp'].shape!=(n,self.teacher.embedding.shape[0]) or not torch.isfinite(value['logp']).all() or hashlib.sha256(value['logp'].contiguous().numpy().tobytes()).hexdigest()!=value['logp_sha256']:raise ValueError('teacher-cache identity/shape mismatch')
            self.read_s+=time.perf_counter()-tick;self.counts['hits']+=1
            return value['logp'].to(self.device)
        ids,pos,_,_=pack([task],width,self.device);synced(self.device);tick=time.perf_counter()
        result=self.teacher(ids,positions=pos).log_softmax(-1).detach();synced(self.device);self.teacher_s+=time.perf_counter()-tick
        self.counts['misses']+=1;self.counts['teacher_positions']+=ids.numel();self.counts['teacher_forwards']+=1
        tick=time.perf_counter();value={'namespace':self.namespace,'key':key,'logp':result[0].cpu()};value['logp_sha256']=hashlib.sha256(value['logp'].contiguous().numpy().tobytes()).hexdigest()
        if path.exists():raise FileExistsError('cache race; use safe serial construction')
        torch.save(value,path);self.write_s+=time.perf_counter()-tick;self.counts['bytes_written']+=path.stat().st_size
        return result[0]

    def report(self):
        return {'actual':dict(self.counts),'cold_equivalent':dict(self.cold_counts),'teacher_s':self.teacher_s,'read_s':self.read_s,'write_s':self.write_s,'unique_keys':len(self.seen),'unique_cache_bytes_used':sum((self.directory/(k+'.pt')).stat().st_size for k in self.seen),'namespace':self.namespace,'scope':'Exact FP32 full-vocabulary supervised-position cache. Cold-equivalent includes each unique memory input once per arm; actual shared-cache construction/read costs separately charged.'}


def objective(logits,teacher,target,valid,total):
    ce=F.cross_entropy(logits[valid],target[valid],reduction='sum')
    kd=F.kl_div(logits.log_softmax(-1),teacher,log_target=True,reduction='none').sum(-1)[valid].sum()
    return (.75*ce+.25*kd)/total


def cached_teacher_batch(cache,batch,target_width,vocab):
    rows=[]
    for task in batch:
        value=cache.get(task)
        rows.append(F.pad(value,(0,0,0,target_width-len(task.target))))
    return torch.stack(rows)


def cache_gate(student,teacher,bases,tasks,cache,device):
    """Same actual batch objective and complete parameter gradients, fresh versus cache."""
    width=max(len(t.history+t.suffix+t.target[:-1]) for t in tasks);ids,pos,target,valid=pack(tasks,width,device)
    synced(device);tick=time.perf_counter()
    with torch.no_grad():fresh=teacher(ids,positions=pos).log_softmax(-1)
    synced(device);fresh_teacher_s=time.perf_counter()-tick
    cached=cached_teacher_batch(cache,tasks,pos.shape[1],fresh.shape[-1]);parameters=tuple(student.parameters())
    values=[];gradients=[]
    for distribution in (fresh,cached):
        logits=student(ids,positions=pos,bases=bases);loss=objective(logits,distribution,target,valid,int(valid.sum()))
        gradients.append(torch.cat([g.detach().flatten() for g in torch.autograd.grad(loss,parameters)]));values.append(float(loss.detach()))
    metric=fp32_distance(cached[valid],fresh[valid]);gradient=fp32_distance(gradients[1],gradients[0]);ok=passes(metric) and passes(gradient)
    if not ok:raise RuntimeError('teacher-cache objective/gradient gate failed')
    return {'passed':ok,'teacher_logp':metric,'student_gradient':gradient,'loss_fresh':values[0],'loss_cached':values[1],'target_positions':int(valid.sum()),'valid_rows':len(tasks),'fresh_teacher_positions':ids.numel(),'fresh_teacher_forwards':1,'fresh_teacher_s':fresh_teacher_s}


def build_tasks(sampler,rows,seed,policy,weights,step):
    tasks,_=sampler.sample('B',step)
    if not step%4:return tasks
    tasks[0]=Task(tasks[0].history,tasks[0].suffix,tasks[0].target[:-25],'shared_language')
    rng=np.random.default_rng(seed*1000+step);remaining=25;slot=0
    while remaining:
        domain=tuple(('color','number','relation'))[(step+slot)%3] if policy=='RANDOM' else str(rng.choice(('color','number','relation'),p=weights))
        pool=[r for r in rows if r['domain']==domain];row=pool[int(rng.integers(len(pool)))];target=row['choices'][row['gold']][:remaining]
        tasks.append(Task(row['history']+row['suffix'],[],target,'retention:'+domain));remaining-=len(target);slot+=1
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','basis','tokenizer','fixture','history','order','output','cache'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--allocation',type=Path,required=True);p.add_argument('--layout',required=True);p.add_argument('--policy',choices=('RANDOM','DEFICIT'),required=True)
    p.add_argument('--teacher-mode',choices=('cache','fresh'),default='cache');p.add_argument('--steps',type=int,default=680);p.add_argument('--seed',type=int,default=13107);p.add_argument('--microbatch',type=int,default=4);p.add_argument('--device',default='cuda');a=p.parse_args();a.ghost=a.plans=None
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);torch.set_num_threads(2);torch.manual_seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.55)
    start=time.perf_counter();tok=Tokenizer.from_file(str(a.tokenizer));models=Models(a);model,bases=models.build(a.layout,train=True)
    sampler=Schedule(read_fixture(a.fixture),read_fixture(a.history)['language_train'],tok,a.seed,288)
    rows=memory_tasks(tok,13057,96,'train');weights=json.loads(a.allocation.read_text())['weights'];assert len(weights)==3 and min(weights)>=.15 and abs(sum(weights)-1)<1e-9
    namespace=hashlib.sha256(json.dumps({'teacher_weights':sha256(a.model/'pytorch_model.bin'),'configuration':sha256(a.model/'config.json'),'precision':'FP32-full-vocab-logp','source':sha256(Path(__file__).parent/'phase5_reference.py'),'scan':sha256(Path(__file__).parent/'inherited/scan_precision.py'),'torch':torch.__version__},sort_keys=True).encode()).hexdigest()
    cache=TeacherCache(models.teacher,a.cache/namespace,namespace,a.device)
    gate_tasks=[r for r in rows if r['condition']=='near'][:4];gate_tasks=[Task(r['history'],r['suffix'],r['choices'][r['gold']],'retention:'+r['domain']) for r in gate_tasks]
    gate=cache_gate(model,models.teacher,bases,gate_tasks,cache,a.device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4);counts=Counter();curve=[];student_s=natural_teacher_s=fresh_memory_teacher_s=0.;fp=hashlib.sha256();pretraining_peak_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None;torch.cuda.reset_peak_memory_stats() if a.device.startswith('cuda') else None
    training_started=time.perf_counter();free_samples=[]
    for step in range(1,a.steps+1):
        if a.device.startswith('cuda') and (step==1 or step%16==0):
            free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());free_samples.append(free)
            if free<3072:raise RuntimeError('OWN_ADMISSION_STOP_BELOW_3GIB_RESERVE')
        tasks=build_tasks(sampler,rows,a.seed,a.policy,weights,step);total=sum(len(t.target) for t in tasks);counts['supervised']+=total;optimizer.zero_grad(set_to_none=True);loss_value=0.
        # Group by memory/nonmemory, then input length. Same target-weighted objective.
        ordered=sorted(tasks,key=lambda t:(t.label.startswith('retention:'),len(t.history+t.suffix+t.target[:-1])))
        batches=[]
        for memory in (False,True):
            group=[t for t in ordered if t.label.startswith('retention:')==memory]
            batches.extend(group[i:i+a.microbatch] for i in range(0,len(group),a.microbatch))
        for batch in batches:
            width=max(len(t.history+t.suffix+t.target[:-1]) for t in batch);ids,pos,target,valid=pack(batch,width,a.device)
            counts['actual_input_positions']+=sum(len(t.history+t.suffix+t.target[:-1]) for t in batch);counts['student_padded_positions']+=ids.numel();counts['student_forwards']+=1
            counts['uncached_teacher_padded_positions']+=ids.numel();counts['uncached_teacher_forwards']+=1
            for t in batch:counts[t.label]+=len(t.target)
            fp.update(repr(batch).encode())
            if batch[0].label.startswith('retention:') and a.teacher_mode=='cache':teacher=cached_teacher_batch(cache,batch,pos.shape[1],models.teacher.embedding.shape[0])
            else:
                synced(a.device);tick=time.perf_counter()
                with torch.no_grad():teacher=models.teacher(ids,positions=pos).log_softmax(-1)
                synced(a.device);elapsed=time.perf_counter()-tick
                if batch[0].label.startswith('retention:'):
                    fresh_memory_teacher_s+=elapsed;counts['fresh_memory_teacher_padded_positions']+=ids.numel();counts['fresh_memory_teacher_forwards']+=1
                else:
                    natural_teacher_s+=elapsed;counts['natural_teacher_padded_positions']+=ids.numel();counts['natural_teacher_forwards']+=1
            synced(a.device);tick=time.perf_counter();logits=model(ids,positions=pos,bases=bases);loss=objective(logits,teacher,target,valid,total);loss.backward();synced(a.device);student_s+=time.perf_counter()-tick;loss_value+=float(loss.detach())
            del logits,teacher,ids,pos,target,valid,loss
        synced(a.device);tick=time.perf_counter();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();synced(a.device);student_s+=time.perf_counter()-tick
        if step%64==0 or step==a.steps:curve.append([step,loss_value]);print('TRAIN',a.layout,a.policy,step,loss_value,flush=True)
        if step in (84,a.steps):
            name=f'{a.policy}-{a.layout}-{a.seed}-{step}';path=a.output/(name+'.pt');torch.save({k:v.detach().cpu() for k,v in model.named_parameters()},path)
            report={'policy':a.policy,'teacher_mode':a.teacher_mode,'layout':a.layout,'seed':a.seed,'step':step,'memory_seed':13057,'memory_training_families':96,'allocation':weights if a.policy=='DEFICIT' else [1/3]*3,'counts':dict(counts),'cache':cache.report(),'cache_gate':gate,'curve':curve,'student_s':student_s,'natural_teacher_s':natural_teacher_s,'fresh_memory_teacher_s':fresh_memory_teacher_s,'wall_s':time.perf_counter()-start,'training_loop_s':time.perf_counter()-training_started,'trainable_parameters':sum(x.numel() for x in model.parameters()),'pretraining_peak_bytes':pretraining_peak_bytes,'minimum_observed_free_MiB':min(free_samples) if free_samples else None,'free_memory_samples':len(free_samples),'peak_training_bytes':torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,'schedule_sha256':fp.hexdigest(),'checkpoint_sha256':sha256(path),'order_sha256':sha256(a.order),'allocation_sha256':sha256(a.allocation),'teacher_namespace':namespace}
            emit(a.output/(name+'-training.json'),report)

if __name__=='__main__':main()
