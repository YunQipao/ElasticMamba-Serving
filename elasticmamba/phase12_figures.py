"""Reproducible aggregate-only scientific figures; raw evidence is not required."""
import json,pathlib,hashlib
import matplotlib;matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import argparse
p=argparse.ArgumentParser(description='Reproduce aggregate-only Phase12 scientific figures')
p.add_argument('--reports',type=pathlib.Path,required=True)
p.add_argument('--output',type=pathlib.Path,required=True)
a=p.parse_args();out=a.output
out.mkdir(parents=True,exist_ok=False)
rows=json.loads((a.reports/'records/second-seed-training-costs.json').read_text())['arms']
assert len({x['schedule_sha256'] for x in rows})==1
assert all(x['counts']==rows[0]['counts'] for x in rows)
labels=['Native96','BASS96','Full128\n96-row fit','BASS96\n128-row fit','Full128\n128-row fit'];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8.5,4.2));bars=ax.bar(np.arange(5),[x['wall_s']/60 for x in rows],color=['#218380','#466a9f','#919191','#466a9f','#919191'])
ax.set_xticks(np.arange(5),labels);ax.set_ylabel('Observed training process wall (minutes)');ax.set_ylim(0,60)
for b,x in zip(bars,rows):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f"{x['wall_s']/60:.1f}\n{x['trainable_parameters']/1e6:.2f}M params",ha='center',fontsize=9)
fig.suptitle('Second seed: identical supervision, wider controls priced separately',fontsize=12)
fig.text(.02,.015,'1,057,624 targets; 1,835,904 padded teacher positions per arm. Shared-GPU contention varies; bars are not GPU-time speedups.',fontsize=8);fig.tight_layout(rect=(0,.07,1,.98));fig.savefig(out/'second-seed-training-cost.png',dpi=200);plt.close(fig)
x=json.loads((a.reports/'records/development-gradient-summary.json').read_text())['models'];models=list(x);tasks=['color','number','relation','continuation','reconstruction'];a=np.array([[x[k]['tasks'][t]['median_cosine'] for t in tasks] for k in models])
fig,ax=plt.subplots(figsize=(8,3.7));im=ax.imshow(a,cmap='RdBu',vmin=-.07,vmax=.07,aspect='auto');ax.set_xticks(np.arange(5),['Color','Number','Relation','Continuation','Reconstruction']);ax.set_yticks(np.arange(4),['Native96 seed1','Full128 seed1','Native96 seed2','Full128 seed2'])
for i in range(4):
 for j in range(5):ax.text(j,i,f'{a[i,j]:+.3f}',ha='center',va='center',fontsize=10,color='black')
fig.colorbar(im,ax=ax,label='Median cosine with QA gradient',shrink=.8);fig.suptitle('Local CE-only functional gradients: mixed alignment',fontsize=12);fig.text(.03,.02,'The same 16 development bundles per model. A local CE probe is not a full CE/KD optimizer update or a capacity bound.',fontsize=8);fig.tight_layout(rect=(0,.07,1,.98));fig.savefig(out/'development-gradient-alignment.png',dpi=200);plt.close(fig)
