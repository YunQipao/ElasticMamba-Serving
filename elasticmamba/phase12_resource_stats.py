"""Independent-process Phase12 accounting; retain rejected and unmeasured windows."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics


def read(path):return json.loads(path.read_text())
def span(values):
    return {'median':statistics.median(values),'min':min(values),'max':max(values)} if values else None


def errors(tree):
    if isinstance(tree,dict):
        found=[tree] if all(k in tree for k in ('relative_l2','max_abs','allclose')) else []
        return found+[x for v in tree.values() for x in errors(v)]
    if isinstance(tree,list):return [x for v in tree for x in errors(v)]
    return []


def summarize(records, assets, executor_sha, fixture_sha):
    quality={hashlib.sha256(p.read_bytes()).hexdigest():read(p) for p in (records/'quality-source-validated').rglob('*-quality.json')}
    root=records/'performance-source-validated';grouped=defaultdict(list);rejected=[];seen=set()
    for path in sorted((root/'measurements').glob('*.json')):
        match=re.fullmatch(r'(.+)-b(\d+)-h(\d+)-d(\d+)-r(\d+)-attempt([12])',path.stem)
        if not match:raise ValueError('unexpected process artifact name')
        role,batch,prefill,decode,round_id,attempt=match.groups();batch,prefill,decode,round_id,attempt=map(int,(batch,prefill,decode,round_id,attempt))
        row=read(path);wpath=root/'windows'/(path.stem+'-window.json');window=read(wpath) if wpath.is_file() else {};seen.add(wpath.name)
        if (row['batch'],row['prefill'],row['decode'])!=(batch,prefill,decode):raise ValueError('filename/actual shape mismatch')
        receipt=quality.get(row.get('quality_sha256'));probe=row.get('quality_probe') or {};fingerprints=row.get('input_fingerprints',{})
        binding=bool(receipt and receipt['checkpoint_sha256']==row.get('checkpoint_sha256') and receipt['layout']==row.get('layout') and receipt['fixture_sha256']==fixture_sha and probe.get('fixture_sha256')==fixture_sha and probe.get('documents')==8 and probe.get('gate',{}).get('pass'))
        quality_assets=bool(receipt and receipt.get('basis_sha256')==fingerprints.get('basis') and receipt.get('order_sha256')==fingerprints.get('order'))
        binding &= quality_assets
        asset_bound=all(fingerprints.get(k)==assets[k]['sha256'] for k in ('pretrained_weights','config','basis','packed_source')) and fingerprints.get('executor')==executor_sha
        if fingerprints.get('order'):
            rank='64' if row['layout'].endswith('64') else '96';asset_bound &= fingerprints['order']==assets['ghost2_order_'+rank]['sha256']
        graph_distances=errors(row.get('benchmark',{}).get('graph_gate',{}))
        distances=errors(row.get('gates',[]))+graph_distances+errors(probe.get('gate',{}))
        detailed_pass=bool(distances and graph_distances and all(x['allclose'] and x['relative_l2']<=2e-5 for x in distances))
        numerical=bool(detailed_pass and row.get('passed') and row.get('benchmark',{}).get('graph_pass') and row.get('cold_process_stages',{}).get('first_request_finite'))
        active=row['conv_bytes']+row['ssm_bytes'];cache=None
        if round_id==9:
            limit=1<<30;next_bytes=active*(batch+1)//batch
            cache={'budget_bytes':limit,'active_bytes':active,'next_batch_bytes_by_exact_linear_shape':next_bytes,'boundary_pass':active%batch==0 and active<=limit<next_bytes,'scope':'Conv+SSM reservation only; no whole-device or serving maximum'}
        accepted=bool(binding and asset_bound and numerical and window.get('clean') and window.get('maximum_observed_cuda_contexts')==1 and window.get('exit_code')==0 and (cache is None or cache['boundary_pass']))
        bench=row.get('benchmark',{});timing={mode:{m:statistics.median(trial[m] for trial in trials) for m in trials[0]} for mode,trials in bench.get('timing',{}).items() if trials}
        item={'role':role,'round':round_id,'attempt':attempt,'accepted_execution':accepted,'source':str(path.relative_to(root)),
              'checkpoint_sha256':row.get('checkpoint_sha256'),'quality_sha256':row.get('quality_sha256'),
              'quality_binding_pass':binding,'asset_binding_pass':bool(asset_bound),'numerical_graph_pass':numerical,
              'maximum_gate_relative_l2':max((x['relative_l2'] for x in distances),default=None),'maximum_gate_absolute_error':max((x['max_abs'] for x in distances),default=None),
              'quality_probe':probe,'input_fingerprints':fingerprints,'window':window,'timing':timing,
              'weights_and_packed_buffers_bytes':row['weight_and_packed_buffer_bytes'],'basis_bytes_included':row['basis_bytes'],
              'adapter_bytes_before_merge':row.get('adapter_bytes_before_merge'),'retained_adapter_bytes':row.get('retained_adapter_bytes'),
              'conv_bytes':row['conv_bytes'],'ssm_bytes':row['ssm_bytes'],'active_bytes_per_slot':active//batch,
              'physical_ranks':row['ranks'],'cold_process_stages':row.get('cold_process_stages'),
              'allocator':{k:bench[k] for k in ('peak_allocated_mixed_process','peak_reserved_mixed_process','process_lifetime_peak_allocated_bytes','process_lifetime_peak_reserved_bytes','graph_capture_allocator_delta_bytes','cold_request_ms','capture_ms') if k in bench},'active_cache_reservation':cache}
        grouped[(role,batch,prefill,decode,round_id in (1,2,3))].append(item)
        if not accepted:rejected.append(item)
    conditions={};principal={}
    for key,rows in sorted(grouped.items()):
        role,batch,prefill,decode,is_principal=key;selected={}
        for row in rows:
            if not row['accepted_execution']:continue
            if row['round'] in selected:raise ValueError('multiple accepted attempts; cannot latency-select')
            selected[row['round']]=row
        clean=list(selected.values());complete=is_principal and set(selected)=={1,2,3}
        if len({(r['checkpoint_sha256'],r['quality_sha256']) for r in clean})>1:raise ValueError('mixed checkpoint/quality')
        name=f'{role}:{batch}:{prefill}:{decode}:'+('primary' if is_principal else 'screen')
        conditions[name]={'role':role,'batch':batch,'prefill':prefill,'decode':decode,'accepted_processes':len(clean),'formal_complete':complete,'processes':clean,'rejected_attempts':len(rows)-len(clean),
                          'timing':{mode:{metric:span([r['timing'][mode][metric] for r in clean]) for metric in clean[0]['timing'][mode]} for mode in ('eager','graph') if clean and all(mode in r['timing'] for r in clean)},
                          'scope':'Medians and observed ranges across processes, not confidence intervals. Single-process screens cannot establish repeated speed advantages. Execution acceptance alone does not establish task quality.'}
        if complete:principal[(role,batch,prefill,decode)]=selected
    comparisons={};strongest_full={}
    for (role,batch,prefill,decode),native in principal.items():
        if role not in ('native96','native64'):continue
        refs=('bass96e128','full96','nativeFull') if role=='native96' else ('bass64','full64','full64native')
        for mode in ('eager','graph'):
            usable=[]
            for ref in refs:
                peer=principal.get((ref,batch,prefill,decode))
                if not peer or not all(mode in r['timing'] for r in [*native.values(),*peer.values()]):continue
                values=[1-native[i]['timing'][mode]['request_ms']/peer[i]['timing'][mode]['request_ms'] for i in (1,2,3)]
                label=f'{role}:{batch}:{prefill}:{decode}:{mode}:vs-{ref}'
                comparisons[label]={'request_reduction_fraction':span(values),'paired_values':values,'practical_5percent_repeatability_pass':statistics.median(values)>=.05 and min(values)>0,'native_checkpoint_sha256':native[1]['checkpoint_sha256'],'reference_checkpoint_sha256':peer[1]['checkpoint_sha256'],'scope':'Round-paired process ranges; independent quality gate required for a same-quality claim'}
                if ref!=refs[0]:usable.append((ref,peer,label))
            if usable:
                ref,peer,label=min(usable,key=lambda x:statistics.median(r['timing'][mode]['request_ms'] for r in x[1].values()))
                strongest_full[f'{role}:{batch}:{prefill}:{decode}:{mode}']={'reference_role':ref,'timing_comparison':label,'selection':'Lower three-process median Full backend, not fastest retry; no same-quality Full implication'}
    missing=[]
    for p in sorted((root/'windows').glob('*-window.json')):
        if p.name not in seen:missing.append({'window':p.name,**read(p)})
    return {'conditions':conditions,'comparisons':comparisons,'strongest_full':strongest_full,'rejected_attempts':rejected,'windows_without_measurements':missing,'scope':'FP32 exact-checkpoint execution. Historical90 processes are not rerun or pooled. Source/quality acceptance is separate from statistical quality noninferiority; no hardware-general or quantization-dominance claim.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--executor',type=Path,required=True);p.add_argument('--fixture-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=summarize(a.records,read(a.assets),hashlib.sha256(a.executor.read_bytes()).hexdigest(),a.fixture_sha256);a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
