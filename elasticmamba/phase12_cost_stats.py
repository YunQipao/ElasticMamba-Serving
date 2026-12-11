"""Count designated process clocks once, separately from saved training counters."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re


def timestamp(value):return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
def iso(value):return datetime.fromtimestamp(value,timezone.utc).isoformat().replace('+00:00','Z')


def intervals(statuses, cutoffs):
    rows=[];unfinished=[]
    for stage,lines in statuses.items():
        if stage.startswith('performance'):continue
        starts={};has_children=any(line.startswith(('ARM_START ','EVAL_START ','LENGTH_START ')) for line in lines)
        for line in lines:
            match=re.search(r'(\d{4}-\d\d-\d\dT[^ ]+Z)$',line)
            if not match:continue
            clock=timestamp(match[1]);parts=line[:match.start()].strip().split()
            if not parts:continue
            event=parts[0];body=parts[1:]
            if event in ('ARM_START','EVAL_START','LENGTH_START'):
                starts[' '.join(body)]=clock
            elif event in ('ARM_END','EVAL_END','LENGTH_END'):
                name=' '.join(body if event=='LENGTH_END' else body[:-1]);begin=starts.pop(name,None)
                if begin is not None:rows.append({'stage':stage,'arm':name,'start_utc':iso(begin),'end_utc':iso(clock),'process_wall_s':clock-begin,'termination':'normal' if event=='LENGTH_END' or body[-1]=='0' else 'exit_'+body[-1]})
            elif not has_children and event=='START' and (stage=='main' or stage.startswith(('diagnosis','curves'))):
                starts['whole_process']=clock
            elif not has_children and event.startswith('FINISHED'):
                begin=starts.pop('whole_process',None)
                if begin is not None:rows.append({'stage':stage,'arm':'whole_process','start_utc':iso(begin),'end_utc':iso(clock),'process_wall_s':clock-begin,'termination':'finished'})
        for name,begin in starts.items():
            key=stage+'/'+name
            if key in cutoffs:
                end=cutoffs[key];rows.append({'stage':stage,'arm':name,'start_utc':iso(begin),'end_utc':iso(end),'process_wall_s':end-begin,'termination':'owned_source_integrity_stop','scope':'through recorded stop request; final context cleanup not individually timed'})
            else:unfinished.append({'stage':stage,'arm':name,'start_utc':iso(begin),'status':'UNFINISHED_OR_UNRECORDED_END'})
    return rows,unfinished


def summarize(root, manifest, cutoff):
    rows,unfinished=intervals(manifest['statuses'],cutoff)
    for path in sorted(root.glob('performance*/windows/*-window.json')):
        value=json.loads(path.read_text())
        if 'process_wall_s' in value:rows.append({'stage':path.relative_to(root).parts[0],'arm':path.name,'process_wall_s':value['process_wall_s'],'termination':'exit_'+str(value.get('exit_code')),'scope':'fresh child plus <=2s polling granularity; excludes admission wait'})
    artifacts={};prefixes=[]
    for path in sorted(root.rglob('*-training.json')):
        value=json.loads(path.read_text())
        if not all(k in value for k in ('recipe','layout','seed','step','counts')):continue
        stage=path.relative_to(root).parts[0];key=(stage,value['recipe'],value['layout'],value['seed'])
        if 'native-time-budget' in path.name:prefixes.append({'stage':stage,**value});continue
        if key not in artifacts or artifacts[key]['step']<value['step']:artifacts[key]={'stage':stage,**value}
    groups={}
    for row in rows:groups[row['stage']]=groups.get(row['stage'],0.)+row['process_wall_s']
    starts=[timestamp(r['start_utc']) for r in rows if 'start_utc' in r];ends=[timestamp(r['end_utc']) for r in rows if 'end_utc' in r]
    return {'designated_process_intervals':rows,'cumulative_designated_process_hours':sum(r['process_wall_s'] for r in rows)/3600,
            'stage_process_hours':{k:v/3600 for k,v in sorted(groups.items())},'nonformal_observed_wall_span_hours':(max(ends)-min(starts))/3600 if starts else 0,
            'unfinished_intervals':unfinished,'highest_saved_training_counters':list(artifacts.values()),'secondary_native_wall_prefixes':prefixes,
            'accounting_scope':'Do not sum checkpoints or teacher component times. Prefix/counter snapshots are not extra training processes. Saved partial-run counters are lower bounds after their saved update; complete interrupted process intervals are counted. CPU-only source preparation/admission waits and closed unstarted queues have zero designated GPU-process charge. Designated process wall is neither GPU busy time nor exclusive-GPU hours; simultaneous processes are intentionally counted separately. Nonformal span excludes formal processes lacking absolute timestamps; full elapsed delivery span is reported separately.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--cutoffs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.records,json.loads(a.manifest.read_text()),json.loads(a.cutoffs.read_text())),indent=2)+'\n')


if __name__=='__main__':main()
