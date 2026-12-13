"""Trace frozen Phase11/12 endpoint claims without recomputing or changing their gates."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def status(lo,hi,margin):
    if margin is None:return 'SECONDARY_DESCRIPTIVE'
    if lo>=margin-1e-12:return 'NONINFERIOR_AT_FROZEN_MARGIN'
    if hi<margin:return 'LOSS_BEYOND_MARGIN_SUPPORTED'
    return 'INCONCLUSIVE_NONINFERIORITY'


def audit(root):
    p11=root/'research/phase11';p12=root/'research/phase12'
    q=json.loads((p12/'records/article-quality-confirmation.json').read_text());old=json.loads((p11/'records/independent-qa-summary.json').read_text())
    bindings=json.loads((p12/'receipts/final-quality-bindings.json').read_text());cost=json.loads((p12/'records/second-seed-training-costs.json').read_text());perf=json.loads((p12/'records/performance-confirmation.json').read_text())
    ledger=json.loads((p12/'SOURCE_LEDGER.json').read_text());assert all(digest(p12/'receipts'/k)==v for k,v in ledger['receipts'].items())
    assert len(q['arms'])==bindings['quality_models']==13 and bindings['all_source_basis_tokenizer_and_unique_article_checks_pass']
    bysha={v['checkpoint_sha256']:v for v in bindings['models'].values() if v['checkpoint_sha256']}
    for c in perf['conditions'].values():
        for p in c['processes']:
            b=bysha[p['checkpoint_sha256']];assert b['quality_file_sha256']==p['quality_sha256'];assert p['accepted_execution'] and p['quality_binding_pass'] and p['asset_binding_pass'] and p['numerical_graph_pass']
    assert sum(c['accepted_processes'] for c in perf['conditions'].values())==64 and not perf['rejected_attempts'] and not perf['windows_without_measurements']
    assert len({x['schedule_sha256'] for x in cost['arms']})==1 and all(x['counts']==cost['arms'][0]['counts'] for x in cost['arms'])
    rows=[]
    def append(phase,cohort,left,right,metric,domain,v,alpha,margin,family):
        l=q['arms'][left];rr=q['arms'][right]
        rows.append({'phase':phase,'cohort':cohort,'left':left,'left_layout':l['layout'],'left_checkpoint_sha256':l['checkpoint_sha256'],'right':right,'right_layout':rr['layout'],'right_checkpoint_sha256':rr['checkpoint_sha256'],'endpoint':metric,'domain':domain,'n_clusters':v.get('n',v.get('clusters')),'difference':v['mean'],'lower':v['lo'],'upper':v['hi'],'interval_alpha':v.get('alpha',alpha),'frozen_margin':margin,'status':status(v['lo'],v['hi'],margin),'family':family,'unit':'article/document cluster; same articles reused across model seeds'} )
    native='B-native96-10101-ordinary-2732'
    for right,c in old['confirmation'].items():
        for metric in ('rank_correct','open_em','open_f1'):
            for domain in ('naturalquestions','triviaqa'):
                append(11,'historical NQ/TriviaQA-web; source-overlap limitations retained',native,right,metric,domain,c['metrics'][metric][domain],.05/4 if metric=='rank_correct' else .05,-.05 if metric=='rank_correct' else None,'P11 four primary rank contrasts; open descriptive95% intervals, no new acceptance gate')
    for kind in ('primary','secondary'):
        for key,c in q[kind].items():
            if kind=='secondary' and not key.startswith('P10-native64'):continue
            left,right=key.split('__minus__')
            for metric in ('rank_correct','open_em','open_f1'):
                for domain in ('naturalquestions','triviaqa'):
                    v=c[metric][domain]
                    append(12,'source-admitted320 canonical Wikipedia articles/source',left,right,metric,domain,v,.05/(12 if kind=='primary' else 4),-.05 if metric!='open_f1' else None,'P12 '+('12-reserved primary rank contrasts; separately reported open endpoints on same articles' if kind=='primary' else 'four reserved secondary State64 rank contrasts; separately reported open endpoints'))
    primary=[r for r in rows if r['phase']==12 and r['endpoint']=='rank_correct' and not r['left'].startswith('P10')]
    assert Counter(r['status'] for r in primary)=={'NONINFERIOR_AT_FROZEN_MARGIN':6,'INCONCLUSIVE_NONINFERIORITY':4}
    return {'rows':rows,'primary96_classification':dict(Counter(r['status'] for r in primary)),'integrity':{'phase12_quality_models':13,'resource_processes':64,'quality_checkpoint_bindings_all_pass':True,'training_schedule_and_counts_match':True,'receipt_hash_chain_pass':True},'input_sha256':{str(p.relative_to(root)):digest(p) for p in [p11/'records/independent-qa-summary.json',p12/'records/article-quality-confirmation.json',p12/'records/performance-confirmation.json',p12/'records/second-seed-training-costs.json',p12/'SOURCE_LEDGER.json']},'scope':'Audit of frozen estimates, not new outcomes, post-hoc sample extension or joint guarantee across all endpoint families. OpenEM is separately corrected secondary evidence using the same articles. F1 descriptive; no new F1 gate. P11 source/multiplicity differs fromP12.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();x=audit(a.root);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(x,indent=2)+'\n')
    with a.output.with_suffix('.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(x['rows'][0]));w.writeheader();w.writerows(x['rows'])
    print(json.dumps({'contrasts':len(x['rows']),'primary96':x['primary96_classification'],'integrity':x['integrity']}))

if __name__=='__main__':main()
