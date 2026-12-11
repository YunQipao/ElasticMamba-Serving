"""Summarize local gradient interventions without exporting examples or gradients."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(raw):
    models={}
    for name,arm in raw.items():
        tasks={}
        for task in ('color','number','relation','continuation','reconstruction'):
            rows=arm['bundles'];pairs=[r['pairs']['qa|'+task] for r in rows]
            cosines=[p['all']['cosine'] for p in pairs]
            ce=[r.get('functional_ce_after_qa_update',r['loss_after_qa_update'])[task]-r.get('functional_ce_before',r['loss_before'])[task] for r in rows]
            objective=[r['loss_after_qa_update'][task]-r['loss_before'][task] for r in rows]
            tasks[task]={'median_cosine':float(np.median(cosines)),'negative_bundles':sum(c<0 for c in cosines),
                         'median_ce_change_after_qa_step':float(np.median(ce)),'adverse_ce_bundles':sum(v>0 for v in ce),
                         'median_objective_change_after_qa_step':float(np.median(objective)),
                         'adverse_objective_bundles':sum(v>0 for v in objective),
                         'local_gate_components':{'negative_median':np.median(cosines)<0,'at_least60percent_negative':sum(c<0 for c in cosines)/len(rows)>=.6},
                         'groups':{g:{k:float(np.median([p[g][k] for p in pairs])) for k in ('cosine','left_norm','right_norm')} for g in ('BC','Conv')}}
        models[name]={'layout':arm['layout'],'objective':arm.get('objective','ce'),'checkpoint_sha256':arm['checkpoint_sha256'],
                      'independent_development_bundles':len(arm['bundles']),'tasks':tasks}
    return {'models':models,'scope':'Restored one-step local QA intervention. Same bundles across models are not new independent samples. CE/KD checkpoint/initializer differs from historical two-seed CE probe; differences cannot isolate KD. A local conflict does not prove a compression-specific cause or an AdamW training remedy.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    value=summarize(json.loads(a.input.read_text()))
    a.output.write_text(json.dumps(value,indent=2,default=lambda x:bool(x))+'\n')

if __name__=='__main__':main()
