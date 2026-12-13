"""Paper figures from frozen aggregate receipts only; no new quality tests."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    base=a.root/'research/phase12/records';q=json.loads((base/'article-quality-confirmation.json').read_text());perf=json.loads((base/'performance-confirmation.json').read_text());memory=json.loads((base/'complete-answer-memory-confirmation.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5.8));colorpass='#247c75';colorinc='#b06331'
    for ax,metric,onlybass,title in [(axes[0],'rank_correct',False,'Primary ranking: 6/10 bounds meet the margin'),(axes[1],'open_em',True,'Separate secondary EM: 6/6 BASS bounds meet it')]:
        labels=[];series=[]
        for key,v in q['primary'].items():
            left,right=key.split('__minus__')
            if onlybass and 'bass' not in right:continue
            seed='1' if '10101' in left else '2';peer='BASS128-fit' if 'bass96e128' in right else 'BASS96-fit' if 'bass' in right else 'Full96-fit'
            for source,domain in [('naturalquestions','NQ'),('triviaqa','Wiki')]:
                z=v[metric][source];labels.append('s'+seed+' / '+peer+' / '+domain);series.append(z)
        for i,z in enumerate(series):
            point,lo,hi=(z[k]*100 for k in ('mean','lo','hi'));ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',capsize=3,color=colorpass if lo>=-5-1e-8 else colorinc)
        ax.set_yticks(range(len(labels)),labels,fontsize=8);ax.invert_yaxis();ax.axvline(-5,color=colorinc,linestyle='--');ax.axvline(0,color='gray',linewidth=.7);ax.set_xlim(-7.5,10);ax.set_xlabel('Native minus reference (percentage points)');ax.set_title(title,fontsize=10)
    fig.suptitle('Endpoint-specific claim audit on the same 320 articles per source',fontsize=12);fig.text(.02,.025,'Alpha=.05/12 within each reported family; no joint guarantee across endpoints. EM is not a substitute for primary ranking.',fontsize=9);fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(a.output/'claim-boundaries.png',dpi=200);plt.close(fig)
    roles={96:[('native96','B-native96-12101-2732','Native96'),('bass96e128','B-bass96e128-12101-2732','BASS96 / all-row fit'),('nativeFull','B-full96-12101-2732','Full128 / Native API')],64:[('native64','P10-native64-11101-ordinary-2732','Native64'),('bass64','P10-bass64-11101-ordinary-2732','BASS64'),('full64native','P10-full64-11101-ordinary-2732','Full128 / Native API')]}
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,rank in zip(axes,(96,64)):
        for (role,name,label),color in zip(roles[rank],('#247c75','#416a9c','#777777')):
            c=perf['conditions'][f'{role}:16:512:64:primary'];assert c['formal_complete'];sample=c['processes'][0];byte=(sample['storage']['conv_bytes']+sample['storage']['ssm_bytes'])/16 if 'storage' in sample else None
            if byte is None:
                # Public accepted-process storage fields are explicitly named below.
                byte=sample['conv_bytes']/16+sample['ssm_bytes']/16
            z=c['timing']['graph']['request_ms'];summ=q['arms'][name]['summary']['blind'];em=np.mean([summ[d]['correct']['open_em']['mean'] for d in ('naturalquestions','triviaqa')])*100;rk=np.mean([summ[d]['correct']['rank_correct']['mean'] for d in ('naturalquestions','triviaqa')])*100
            ax.errorbar(byte/2**20,z['median'],yerr=[[z['median']-z['min']],[z['max']-z['median']]],fmt='o',capsize=4,color=color,label=label)
            ax.annotate(f'{label}\nEM {em:.2f}; rank {rk:.2f}',(byte/2**20,z['median']),xytext=(0,-36 if role.startswith('native') and 'Full' not in role else 12),textcoords='offset points',ha='center',fontsize=8,color=color)
        ax.set_xlim(20,58);ax.set_ylim(605,850);ax.set_xlabel('Actual active Conv + SSM MiB per request');ax.set_title(f'State{rank}: '+('B recipe / secondary EM bound' if rank==96 else 'P10 recipe / secondary ranking bound'),fontsize=10)
    axes[0].set_ylabel('Warm Graph model request (ms), B16 H512 / D64');fig.suptitle('Quality, state capacity and resident latency: distinct scoped points',fontsize=12);fig.text(.02,.025,'Labels are macro percentages, not replacements for per-domain gates. Recipes differ across panels; no connecting/global Pareto frontier.',fontsize=8.5);fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(a.output/'quality-capacity-latency.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[2.5,1]});tasks=[d+':'+t for d in ('color','number','relation') for t in ('near','far')]
    for j,(layout,color,name) in enumerate([('native96','#247c75','Native96'),('bass96','#416a9c','BASS96'),('full96','#777777','Full128')]):
        rows=memory['primary_balanced_minus_R0'][f'BAL-{layout}-12107-680__minus__R0-{layout}-12107-680'];v=np.array([rows[t]['mean']*100 for t in tasks]);lo=np.array([rows[t]['lo']*100 for t in tasks]);hi=np.array([rows[t]['hi']*100 for t in tasks]);axes[0].errorbar(v,np.arange(6)+(j-1)*.2,xerr=[v-lo,hi-v],fmt='o',markersize=4,capsize=2,color=color,label=name)
    axes[0].axvline(0,color='gray',linewidth=.7);axes[0].set_yticks(range(6),tasks);axes[0].invert_yaxis();axes[0].set_xlabel('Balanced replay minus replacement (percentage points)');axes[0].legend(fontsize=8)
    ratio=1606658/456960;bars=axes[1].bar([0,1],[1,ratio],color=['#777777','#247c75']);axes[1].set_xticks([0,1],['Ordinary B','P12 replay']);axes[1].set_ylim(0,4.2);axes[1].set_ylabel('Padded teacher positions / ordinary B');axes[1].text(1,ratio+.1,f'{ratio:.3f}x',ha='center');axes[1].set_title('680-update envelopes',fontsize=10)
    fig.suptitle('Function recovery is uneven and teacher replay is not free',fontsize=12);fig.text(.02,.025,'128 independent families per task; near/far paired. Alpha=.05/18. Separate QA-retention intervals remain inconclusive.',fontsize=9);fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(a.output/'function-recovery-cost.png',dpi=200);plt.close(fig)
    auxiliary=a.root/'research/phase13/records/replay-cost-accounting.json'
    if auxiliary.exists():
        costs=json.loads(auxiliary.read_text())['cost_probe']
        if set(costs)=={'fresh','cold','warm'}:
            cases=['fresh','cold','warm'];labels=['Fresh teacher','Cold exact cache','Warm exact cache'];colors=['#777777','#416a9c','#247c75']
            fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
            for ax,field,unit in [(axes[0],'teacher_actual_positions_including_gate','Padded teacher positions (thousands)'),(axes[1],'wall_s','Model-build + training report wall (s)')]:
                values=[costs[k][field]/(1000 if ax is axes[0] else 1) for k in cases]
                ax.bar(range(3),values,color=colors);ax.set_xticks(range(3),labels,fontsize=8);ax.set_ylabel(unit);ax.set_ylim(0,max(values)*1.18)
                for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.2f}',ha='center',fontsize=9)
            fig.suptitle('Exact teacher caching: cold construction can absorb short-run savings',fontsize=12)
            fig.text(.02,.025,'84 fixed updates, one quiet process per case; validation/build paid. Sequential order and compiler-cache effects remain. Not inference timing.',fontsize=8)
            fig.tight_layout(rect=(0,.085,1,.94));fig.savefig(a.output/'efficient-replay-ablation.png',dpi=200);plt.close(fig)

if __name__=='__main__':main()
