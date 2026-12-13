"""Freeze at most one interpolation and an ordinary replay allocation from development only."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def means(row):
    qa=row['qa']['summary']['development'];sources=sorted(qa)
    q={s:qa[s]['correct']['rank_correct']['mean'] for s in sources};nll=float(np.mean([qa[s]['continuation_nll']['mean'] for s in sources]))
    memory=defaultdict(list)
    for r in row['memory']:memory[r['domain']+':'+r['condition']].append(float(r['correct']))
    memory={k:float(np.mean(v)) for k,v in sorted(memory.items())}
    return {'qa':q,'qa_macro':float(np.mean(list(q.values()))),'continuation_nll':nll,'memory':memory,'memory_macro':float(np.mean(list(memory.values())))}


def select(folder):
    paths=sorted(folder.glob('interpolation/interpolation-a*.json'));rows={int(p.stem[-3:])/100:json.loads(p.read_text()) for p in paths};assert sorted(rows)==[0,.25,.5,.75,1]
    summary={str(a):means(x) for a,x in rows.items()};base=summary['0.0'];eligible=[]
    for a in (.25,.5,.75):
        x=summary[str(a)];checks={'macro_qa':x['qa_macro']-base['qa_macro']>=-.02-1e-12,'each_source_qa':all(x['qa'][s]-base['qa'][s]>=-.05-1e-12 for s in base['qa']),'continuation':x['continuation_nll']-base['continuation_nll']<=.05+1e-12,'memory_increment':x['memory_macro']-base['memory_macro']>=.02-1e-12};x['selection_checks']=checks
        if all(checks.values()):eligible.append(a)
    selected=max(eligible,key=lambda a:(summary[str(a)]['memory_macro'],-a)) if eligible else None
    errors=np.array([max(.1,1-np.mean([base['memory'][d+':'+t] for t in ('near','far')])) for d in ('color','number','relation')]);weights=.15+.55*errors/errors.sum()
    x={'selected_alpha':selected,'eligible_interior_alphas':eligible,'development':summary,'global_best_memory_alpha':max(rows,key=lambda a:(summary[str(a)]['memory_macro'],-a)),'selection_policy':'Predeclared interior eligibility and highest memory, tie smaller alpha. No confirmation results accessed. An endpoint may still dominate the selected interior.','input_sha256':{str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'checkpoint_sha256':{str(a):r['checkpoint_sha256'] for a,r in rows.items()}}
    allocation={'domains':['color','number','relation'],'weights':weights.tolist(),'rule':'0.15 floor plus0.55 times normalized max(0.1,1-R0-development-accuracy); paired near/far averaged; same allocation across matched layouts. Ordinary gap-directed sampling, not LESS reproduction.','source_alpha':0,'development_selection_sha256':hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()}
    return x,allocation


def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--allocation',type=Path,required=True);a=p.parse_args();x,allocation=select(a.records);a.output.write_text(json.dumps(x,indent=2)+'\n');a.allocation.write_text(json.dumps(allocation,indent=2)+'\n');print(json.dumps({'selected_alpha':x['selected_alpha'],'global_best_memory_alpha':x['global_best_memory_alpha'],'weights':allocation['weights']}))

if __name__=='__main__':main()
