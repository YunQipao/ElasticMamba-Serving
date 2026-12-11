"""Read-only Python process accounting for explicitly named frozen research jobs.

Usage: python phase11_telemetry.py PROJECT_ROOT JOB_ID [JOB_ID ...]
GPU driver PID namespaces need not match this container. No per-PID GPU
memory or exclusive GPU-time claim is made. Output contains no PIDs or paths.
"""
import json,os,sys,time
from pathlib import Path
base=Path(sys.argv[1])
jobs=set(sys.argv[2:]);observed={j:{} for j in jobs}
boot=int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
ticks=os.sysconf(os.sysconf_names['SC_CLK_TCK']);started=time.time()
modules={'phase11_recovery','phase11_answer_replay','phase10_native','phase11_recall','phase11_calibration','phase11_shared','phase10_packed','phase11_packed','phase11_quant_reference','phase11_quant_contiguity'}
for _ in range(6000):
 now=time.time();live=set()
 for p in Path('/proc').glob('[0-9]*'):
  try:
   argv=p.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
   if not argv or not Path(argv[0]).name.startswith('python') or '-m' not in argv:continue
   module=argv[argv.index('-m')+1]
   if module.removeprefix('elasticmamba.') not in modules:continue
   parts=p.joinpath('cwd').resolve().relative_to(base/'jobs-phase11').parts;j=parts[0]
   if j not in jobs:continue
   stat=p.joinpath('stat').read_text().split(') ',1)[1].split();start=boot+int(stat[19])/ticks
   label={key:argv[argv.index('--'+key)+1] for key in ('layout','recipe','steps','runs') if '--'+key in argv}
   r=observed[j].setdefault(p.name,{'module':module,'executable':Path(argv[0]).name,'labels':label,'process_started_epoch':start,'first_observed_epoch':now,'samples':0})
   r.update(last_observed_epoch=now,samples=r['samples']+1);live.add((j,p.name))
  except (ValueError,OSError,IndexError):continue
 for j,records in observed.items():
  for pid,r in records.items():
   r['currently_running']=(j,pid) in live
   if r['currently_running']:r.pop('exited_by_epoch',None)
   if not r['currently_running'] and 'exited_by_epoch' not in r:r['exited_by_epoch']=now
  dest=base/'results'/j/'370/designated-process-observations.json';dest.parent.mkdir(exist_ok=True)
  tmp=dest.with_suffix('.python.tmp');tmp.write_text(json.dumps({'observation_interval_s':15,'observer_started_epoch':started,'processes':list(records.values()),'scope':'Python-only frozen-job GPU-designated module subprocess (timeout parents excluded) wall clocks from container proc; not exclusive GPU time; driver PIDs are outside container namespace and per-PID GPU memory attribution is unavailable'}));tmp.replace(dest)
 if all((base/'results'/j/'status').is_file() and 'FINISHED' in (base/'results'/j/'status').read_text() for j in jobs):break
 time.sleep(15)
