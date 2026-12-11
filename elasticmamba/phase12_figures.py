"""Reproducible aggregate-only scientific figures; raw evidence is not required."""
import json,pathlib,hashlib
import matplotlib;matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import argparse
p=argparse.ArgumentParser(description='Reproduce aggregate-only Phase12 scientific figures')
p.add_argument('--reports',type=pathlib.Path,required=True)
p.add_argument('--output',type=pathlib.Path,required=True)
a=p.parse_args();out=a.output;reports=a.reports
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

qpath=reports/'records/article-quality-confirmation.json'
if not qpath.exists():qpath=reports/'records/article-quality-96-confirmation.json'
if qpath.exists():
    q=json.loads(qpath.read_text());labels=[];points=[];los=[];his=[];colors=[]
    for key,v in q['primary'].items():
        seed='seed 1' if '10101' in key.split('__minus__')[0] else 'seed 2'
        peer=key.split('__minus__')[1].split('-')[1]
        peer={'bass96':'BASS96, 96-row fit','bass96e128':'BASS96, 128-row fit','full96':'Full128, 96-row fit'}[peer]
        for domain,caption in [('naturalquestions','NQ'),('triviaqa','Wikipedia')]:
            z=v['rank_correct'][domain];labels.append(seed+' / '+peer+' / '+caption)
            points.append(z['mean']*100);los.append(z['lo']*100);his.append(z['hi']*100)
            colors.append('#218380' if z['noninferior_5pp'] else '#a85d32')
    fig,ax=plt.subplots(figsize=(9,6.5));yy=np.arange(len(labels))
    for y,point,lo,hi,color in zip(yy,points,los,his,colors):
        ax.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',color=color,capsize=3)
        ax.text(6.0,y,f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]',va='center',fontsize=8)
    ax.axvline(-5,color='#a85d32',linestyle='--',label='Frozen -5pp margin');ax.axvline(0,color='gray',linewidth=.8)
    ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(-8,11);ax.set_xlabel('Native minus reference ranking accuracy (percentage points)')
    ax.set_title('Article ranking: noninferiority remains incomplete',fontsize=11)
    fig.text(.02,.015,'320 articles/domain; alpha=.05/12 paired article intervals. Same articles across seeds; no added sample size from repeated training.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(out/'article-ranking-confirmation.png',dpi=200);plt.close(fig)
mpath=reports/'records/complete-answer-memory-confirmation.json'
if mpath.exists():
    m=json.loads(mpath.read_text());tasks=[d+':'+t for d in ('color','number','relation') for t in ('near','far')]
    fig,ax=plt.subplots(figsize=(9,4.8))
    for j,(layout,color,label) in enumerate([('native96','#218380','Native96'),('bass96','#466a9f','BASS96'),('full96','#777777','Full128')]):
        rows=m['primary_balanced_minus_R0'][f'BAL-{layout}-12107-680__minus__R0-{layout}-12107-680']
        y=np.arange(6)+(j-1)*.2;v=np.array([rows[k]['mean']*100 for k in tasks]);lo=np.array([rows[k]['lo']*100 for k in tasks]);hi=np.array([rows[k]['hi']*100 for k in tasks])
        ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',color=color,label=label,capsize=2,markersize=4)
    ax.axvline(0,color='gray',linewidth=.8);ax.set_yticks(np.arange(6),tasks);ax.invert_yaxis();ax.set_xlabel('Balanced replay minus matched language replacement (pp)')
    ax.set_title('Ordinary replay improves complete-answer memory across model types');ax.legend(loc='lower right')
    fig.text(.02,.015,'128 independent families/task; near/far reuse families. Alpha=.05/18 intervals. This is not evidence of a novel compression-specific loss.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(out/'balanced-replay-memory.png',dpi=200);plt.close(fig)

ppath=reports/'records/performance-confirmation.json'
if ppath.exists():
    perf=json.loads(ppath.read_text());fig,axes=plt.subplots(1,2,figsize=(11.4,4.6),sharey=True)
    for ax,rank,title in zip(axes,(96,64),('State96: B recovery / open-EM criterion / BASS 128-row fit','State64: P10 recovery / ranking criterion / BASS 64-row fit')):
        positions=np.arange(2);shapes=((128,128),(512,64));roles=(('full','#888888','Faster valid Full backend'),('bass','#466a9f','Matched rotated state'),('native','#218380','Native state'))
        for j,(kind,color,label) in enumerate(roles):
            values=[];low=[];high=[]
            for h,d in shapes:
                if kind=='full':
                    selected=perf['strongest_full'].get(f'native{rank}:16:{h}:{d}:graph',{}).get('reference_role')
                    role=selected
                else:role=f'native{rank}' if kind=='native' else ('bass96e128' if rank==96 else 'bass64')
                c=perf['conditions'].get(f'{role}:16:{h}:{d}:primary',{})
                if not c.get('formal_complete'):values.append(np.nan);low.append(0);high.append(0);continue
                z=c['timing']['graph']['request_ms'];values.append(z['median']);low.append(z['median']-z['min']);high.append(z['max']-z['median'])
            ax.bar(positions+(j-1)*.23,values,width=.21,color=color,label=label,yerr=[low,high],capsize=3)
        ax.set_xticks(positions,['H128 / D128','H512 / D64']);ax.set_title(title,fontsize=10);ax.set_xlabel('Prefill / Decode tokens, batch16');ax.set_ylim(bottom=0)
    axes[0].set_ylabel('Graph request latency (ms; Eager Prefill)');fig.legend(*axes[1].get_legend_handles_labels(),fontsize=9,loc='upper center',bbox_to_anchor=(.5,.90),ncol=3)
    fig.suptitle('Exact-checkpoint resident execution; three independent processes per condition',fontsize=12)
    fig.text(.02,.015,'Bars/ranges summarize accepted processes, not statistical confidence intervals. Rank recipes/endpoints differ; no universal Full or global Pareto claim.',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,.89));fig.savefig(out/'checkpoint-bound-resource.png',dpi=200);plt.close(fig)
