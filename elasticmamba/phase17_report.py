"""Prepare article-level comparisons, oracle envelope and descriptive charts."""
from pathlib import Path
import sys
import json
import numpy as np
from .phase17_analysis import analyze,ci
from .phase17_tables import assemble


def summary(root,d):
    assemble(root,d)
    raw,trend,pair,export=analyze(root,d)
    read=lambda f:json.loads((d/(f+'.json')).read_text())
    panel=read('panel')
    table={}
    for name in ['long','wiki','ablate','extension','tight','rplong']:
        for k,x in trend.items():
            if not k.startswith(name+'_') or isinstance(x,dict):
                continue
            baseline='long' if name in ('extension','tight','rplong') else 'wiki' if name=='ablate' else name
            comp={'native16':'Pnative_f16','native8':'Pnative_i8','full32':'Pfull_f32','full4':'Pfull_i4',
                  'full8':'Pfull_i8','sq48':'Pfull_sq48','sq88':'Pfull_sq88'}
            table[k]={b:ci(x-trend[baseline+'_'+arm]) for b,arm in comp.items() if baseline+'_'+arm in trend}
    export('crossovers',table)
    eq={}
    for name,phase,field in [('ablate','wiki','test'),('extension','long','test'),('tight','long','test'),('rplong','long','test')]:
        if name+'_Pfull' in raw:
            assert raw[name+'_Pfull']['articles']==raw[phase+'_Pfull']['articles']
            for k in ['f32','sq48','sq88']:
                key=name+'_Pfull_'+k
                ref=phase+'_Pfull_'+k
                if ref in trend and key in trend:
                    eq[key]=float(abs(trend[key]-trend[ref]).max())
    export('reruns',eq)
    focus={}
    for role in ['Pnative','Nfull','Nnative']:
        if 'focus_'+role not in raw:
            continue
        rows=[r for r in raw['focus_'+role]['rows'] if 'end' in r]
        z=sum((np.array(r['nll'])*(r['end']-r['start']) for r in rows))/8192
        focus[role]=dict(nll=ci(z),cost=rows[0]['cost'],means=z.tolist())
        if role=='Pnative':
            assert raw['long_Pfull']['articles']==raw['focus_'+role]['docs']
            focus[role]['delta']=ci(z-trend['long_Pfull_sq48'])
        if role=='Nnative':
            assert raw['focus_Nfull']['docs']==raw['focus_Nnative']['docs']
            focus[role]['delta']=ci(z-np.asarray(focus['Nfull']['means']))
        if role.endswith('native'):
            prefix='confirm_' if role=='Pnative' else 'rep_'
            for fld in ['color','number']:
                scores=pair['focus_'+role+'_sq88g_'+fld]
                ref=pair[prefix+role[0]+'full_sq48_'+fld]
                focus[role][fld]=ci((scores-ref).mean(1))
    export('ring',focus)
    turns={}
    for role,z in raw.items():
        if not role.startswith('turns_'):
            continue
        for r in z['rows']:
            for field in ['color','number']:
                k=role+'_'+r['kind']+'_'+field
                a=pair[k+'Turn']
                b=pair[k+'Sham']
                first=np.concatenate([v['first'] for v in r['rows'] if v['field']==field+'Turn'])
                assert first.shape==(len(a),2)
                turns[k]=dict(n=len(a),first=ci(first.mean(1)),control=ci(b.mean(1)),second=ci(a.mean(1)),
                    delta=ci((a-b).mean(1)),gained=int((a>b).sum()),lost=int((b>a).sum()))
    export('turns',turns)
    onset={}
    for group in ('P','N'):
        first='delay_'+group+'native'
        second='delay_'+group+'full'
        if not {first,second}.issubset(raw):
            continue
        assert raw[first]['docs']==raw[second]['docs']
        assert raw[first]['digest']==raw[second]['digest']
        for stop in [2048,8192]:
            def stats(role,key):
                v={r['k']:np.asarray(r[key]) for r in raw[role]['rows'] if r.get('end')==stop}
                assert np.array_equal(v['copy'],v['reference'])
                return v
            a,b=[stats(role,'nll') for role in (first,second)]
            u,v=[stats(role,'kl') for role in (first,second)]
            gaps={k:a[k]-b[k] for k in ('continuous','late','reference')}
            pair_change=gaps['continuous']-gaps['late']
            key=group+'_'+str(stop)
            onset[key]=dict(n=len(pair_change),lower=int((pair_change<0).sum()),did=ci(pair_change,4),
                changes=pair_change.tolist(),gap={k:ci(x) for k,x in gaps.items()},
                nll={k:{label:ci(x[k]) for label,x in [('native',a),('full',b)]} for k in gaps},
                kl={k:{label:ci(x[k]) for label,x in [('native',u),('full',v)]} for k in gaps})
    export('onset',onset)
    if len(onset)==4:
        plot_onset(onset,d)
    pause={}
    if 'pause_Pfull' in raw:
        z=raw['pause_Pfull']
        assert not any(z['contenders'])
        for row in z['rows']:
            key=row['k']+'_'+str(row['prefix'])
            pause[key]=dict(ms=np.median(row['ms'][1:],0).tolist(),raw_ms=row['ms'],
                kl=ci(row['kl']),agreement=ci(row['agreement']),cold_bytes=row['cold_bytes'],
                active_bytes=row['cost']['total'],exact=row['exact'])
    export('pause',pause)
    oracle={}
    for budget in [52,40,29,17,12]:
        total=52101120*budget/100
        names=[k[:-6] for k,z in panel.items() if k.endswith('_color') and z['bytes']<=total and z['n']>=32
               and k.startswith(('confirm_','mix_','focus_P','window_','floor_P','row_P'))]
        if not names:
            continue
        score={k:np.stack([pair[k+'_'+f][:32].mean(1) for f in ['color','number']]) for k in names}
        best=max(score,key=lambda k:score[k].mean())
        upper=np.stack(list(score.values())).max(0)
        oracle[budget]=dict(top=best,score=float(score[best].mean()),per_family=float(upper.mean()),
                            candidates={k:float(v.mean()) for k,v in score.items()})
    export('envelope',oracle)
    floor={}
    for role in ['P','N']:
        for fld in ['color','number']:
            for model in ['native','bass']:
                name=('mix_P' if role=='P' else 'floor_N')+model+'_i4_'+fld
                for fmt in ['i2','tern']:
                    ref=('mix_P' if role=='P' and fmt=='i2' else 'floor_'+role)+'full_'+fmt+'_'+fld
                    if ref in pair and name in pair:
                        floor[name+'-vs-'+fmt]=ci((pair[name]-pair[ref]).mean(1),8)
    export('floor',floor)
    rings=[]
    for name in ['ablate','extension']:
        for bits in [4,8]:
            v=name+'_Pfull_sq'+str(bits)
            if v+'1' in trend and v+'8' in trend:
                rings.append(dict(group=name,bits=bits,delta=ci(trend[v+'1']-trend[v+'8'])))
    export('window_effects',rings)
    if 'guards_Pfull' in raw:
        x=raw['guards_Pfull']
        export('regression',dict(rows=x['rows'],codec=x['codec']))
    export('systems',{k:{t:v[t] for t in ('cap','contenders','eos','lifetime') if t in v}
                       for k,v in raw.items() if k.startswith('time')})
    latency={}
    for role,z in raw.items():
        if not role.startswith('time'):
            continue
        if any(z['contenders']):
            continue
        for r in z['rows']:
            tag='_'.join([role.split('_')[1],r['k'],str(r['b']),str(r['prefix']),str(r['steps'])])
            latency.setdefault(tag,[]).append(dict(run=role,**r))
    export('timings',latency)
    perf={}
    for k,rows in latency.items():
        g=np.stack([np.median(r['graph'],0) for r in rows])
        e=np.stack([np.median(r['eager'],0) for r in rows])
        y=np.median(g,0)
        perf[k]=dict(n=len(g),graph=y.tolist(),lo=g.min(0).tolist(),hi=g.max(0).tolist(),
                     eager=np.median(e,0).tolist(),steps_s=1000*rows[0]['b']/y[1],
                     payload=rows[0]['cost']['total'],peak=max(v['peak'] for v in rows),
                     reserved=max(v['reserve'] for v in rows))
    export('profile',perf)
    from .phase17_systems import systems
    systems(raw,pair,panel,latency,perf,d,export)
    plot(read('language'),panel,d)


def plot_onset(onset,d):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="440" viewBox="0 0 1000 440">',
         '<rect width="100%" height="100%" fill="#fcfaf5"/>',
         '<g font-family="Arial,sans-serif" fill="#102c40">']
    def label(x,y,s,size=14,bold=False,color="#102c40"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{s}</text>')
    label(26,35,"Changing only when compression starts can reverse the ranking",23,True)
    label(26,63,"Last 128 predictions on identical tokens. NLL gap = Native64 / 8 bit minus Full128 / 4 bit. Lower favors Native.",15)
    label(224,105,"Native64 favored",14,True)
    label(795,105,"Full128 favored",14,True)
    axis=lambda v:790+640*v
    for j in range(-4,2):
        x=axis(j/5)
        svg.append(f'<path d="M{x} 119v211" stroke="{("#354961" if j==0 else "#d3d8d6")}"/>')
        label(x-12,350,f"{j/5:.1f}")
    for i,k in enumerate(["P_2048","N_2048","P_8192","N_8192"]):
        row=onset[k]
        y=148+i*51
        label(26,y+4,k.replace("_","   /   ")+" steps",15,True)
        l,r=row["gap"]["continuous"][0],row["gap"]["late"][0]
        a,b=axis(l),axis(r)
        svg.append(f'<path d="M{a} {y}H{b}" stroke="#94a0ad" stroke-width="3"/>')
        for x,v,c,off in [(a,l,"#007869",-12),(b,r,"#a34814",21)]:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/>')
            label(round(x)-19,y+off,f"{v:+.3f}",13,True,c)
    label(26,384,"From the start",15,True,"#007869")
    label(181,384,"Only the final 128 steps",15,True,"#a34814")
    label(26,415,"Exploratory means. P = 8 articles, N = 5. Only the 2,048-step gaps reverse sign. Adjusted intervals in report.",14)
    svg.append('</g></svg>')
    (d/'onset.svg').write_text(''.join(svg)+'\n')


def plot(lang,panel,d):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="480" viewBox="0 0 1000 480">',
         '<rect width="100%" height="100%" fill="#fcfaf5"/>',
         '<g font-family="Arial,sans-serif" fill="#102c40">']
    def label(x,y,s,pt=13,bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" font-size="{pt}">{s}</text>')
    label(26,33,'Short answers and long-text stability can disagree',22,True)
    label(26,60,'Short accuracy    |    96 families per domain',15,True)
    label(526,60,'Continuous WikiText NLL    |    8 long articles',15,True)
    for step in range(5):
        for x,title in [(65,str(60+step*10)+'%'),(554,str(2+step*1.25))]:
            y=370-step*65
            label(x-38,y+4,title,11)
            svg.append(f'<path d="M{x} {y}h390" stroke="#d3d8d6"/>')
    ends=[32,128,512,2048,4096,8192]
    for i,x in enumerate(ends):
        label(547+76*i,393,str(x),11)
    for i in [0,8,16,24,32]:
        label(64+12*i,393,str(i),11)
    lines=[('Pfull_f16','Full FP16','#06796e'),('Pfull_i8','Full INT8','#be561c'),
           ('Pfull_i4','Full INT4','#992848'),('Pnative_f16','Native64 FP16','#486baf'),
           ('Pnative_i8','Native64 INT8','#6a459c'),('Pfull_sq48','Full SQ48','#a77b02')]
    for i,(key,title,c) in enumerate(lines):
        z=panel['confirm_'+key+'_color']
        x=65+12*z['bytes']/1.e6
        for j,f in enumerate(['color','number']):
            v,l,h=panel['confirm_'+key+'_'+f]['score']
            y=370-(v-.60)*650
            u=x+(-3 if j==0 else 3)
            svg.append(f'<path d="M{u} {370-(l-.6)*650}V{370-(h-.6)*650}" stroke="{c}"/>')
            svg.append(f'<circle cx="{u}" cy="{y}" r="4" fill="{c if j==0 else "white"}" stroke="{c}" stroke-width="2"/>')
        pts=' '.join(f'{554+76*j},{370-(lang["long_"+key+"_"+str(n)]["nll"][0]-2)*52}' for j,n in enumerate(ends))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        svg.append(f'<rect x="{22+i*163}" y="450" width="14" height="10" fill="{c}"/>')
        label(41+i*163,460,title)
    label(58,421,'MB per request    •    filled color / hollow number    •    95% CI',12)
    label(540,421,'End of each non-overlapping interval (steps, categorical)',12)
    svg.append('</g></svg>')
    (d/'frontier.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    summary(Path(sys.argv[1]),Path('research/phase17/evidence'))
