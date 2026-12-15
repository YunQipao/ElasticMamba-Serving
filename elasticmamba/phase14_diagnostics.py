"""Aggregate D4 and D5 without inspecting any quarantined intervention outcomes."""
import numpy as np


def diagnostics(raw,ci):
    gates={}
    path={}
    for k,z in raw.items():
        if not k.startswith(('direct_','rescue_')):
            continue
        rows=z['rows']
        gates[k]=dict(n=len(rows),valid=sum(r['passed'] for r in rows),
                      checks=sum(r.get('checks',3) for r in rows),
                      max_abs=max(r['absolute'] for r in rows),max_rel=max(r['rel'] for r in rows))
        if k.startswith('rescue_') or not all(r['passed'] for r in rows):
            continue
        model=k[7:]
        split=raw['rescue_'+model]
        main=raw['main_'+model]
        for key in ('order','basis','checkpoint','tokenizer'):
            assert z[key]==split[key]==main[key]
        assert split['groups']==z['groups'] and z['labels']==split['labels']
        assert len(z['labels'])==len(set(z['labels']))==99
        assert len(rows)==112
        path[model]=z
    results={}
    tests={}
    base_errors={}
    for model,z in path.items():
        labels=z['labels']
        for task,n in [('color',48),('number',48),('relation',16)]:
            rows=[r for r in z['rows'] if r['task']==task]
            assert [r['i'] for r in rows]==list(range(n))
            scores=np.asarray([r['scores'] for r in rows])
            assert np.isfinite(scores).all()
            m=scores[:,:,0]-scores[:,:,1]
            hit=m>0
            base=hit[:,0]
            units=np.array([r['unit'] for r in rows])
            energy=np.array([r['energy'] for r in rows])
            norms=np.asarray([r['norms'] for r in rows])
            assert (units>0).all()
            record={}
            for i,name in enumerate(labels):
                actual=energy[:,i]
                target=np.zeros(n)
                if i>=3:
                    loc,policy,_=name.split('.')
                    target=units**2*(4 if policy=='total' else len(z['groups'][loc]))
                record[name]=dict(fixed=int(sum(hit[:,i]&~base)),broken=int(sum(~hit[:,i]&base)),
                    net=float(hit[:,i].mean()-base.mean()),margin=float((m[:,i]-m[:,0]).mean()),
                    energy=float(actual.mean()),budget_misses=int((~np.isclose(
                        actual,target,rtol=1e-5,atol=1e-12)).sum()))
            pos=labels.index('all.total.rival')
            tests[model,task]=hit[:,pos]*1.-base
            base_errors[model,task]=~base
            result=dict(errors=int(sum(~base)),n=n,zero_components=int((norms==0).sum()),
                        unit_median=np.median(units),layers=z['groups'],paths=record,
                        rival_net=ci(tests[model,task]),rival_margin=ci(m[:,pos]-m[:,0]))
            for control in ['noise','unrelated']:
                ix=labels.index('all.total.'+control)
                result[control]=ci(hit[:,pos]*1.-hit[:,ix])
                result[control+'_margin']=ci(m[:,pos]-m[:,ix])
            results[model+'.'+task]=result
    for (model,task),x in tests.items():
        if ('Pfull',task) in tests and model!='Pfull':
            results[model+'.'+task]['excess']=ci(x-tests['Pfull',task])
            common=base_errors[model,task]&base_errors['Pfull',task]
            results[model+'.'+task]['shared_errors']=dict(n=int(sum(common)),
                  fixed=int(sum(x[common]>0)),fixed_full=int(sum(tests['Pfull',task][common]>0)))
    return dict(gates=gates,results=results)


def within_suffix(raw,stats):
    if not all(p+'_'+k in raw for p in ('sdev','stest') for k in ('Pnative','Pfull')):
        return {}
    dev=[raw['sdev_'+k] for k in ['Pnative','Pfull']]
    test=[raw['stest_'+k] for k in ['Pnative','Pfull']]
    for x,y in zip(dev,test):
        assert x['seed']==145101 and y['seed']==145201
        assert x['checkpoint']==y['checkpoint']
    cal=list(map(stats.calibration,dev))
    t,w=[k['T'] for k in cal]
    out={'calibration':cal}
    for task in stats.FIELDS:
        a,b,da,db=[stats.cases(z,task) for z in test+dev]
        assert len(a)==len(b)==256 and len(da)==len(db)==64
        row=stats.evaluate_pair(a,b,da,db,t,w,False)
        ranks=[]
        ok=np.ones(len(a),bool)
        for x,y,temp,name in [(a,da,t,'native'),(b,db,w,'full')]:
            row[name]=stats.cohort(x,temp)
            row['development_'+name]=stats.cohort(y,temp)
            ref=np.sort(stats.measures(y,temp)['scaled'])
            v=stats.measures(x,temp)['scaled']
            ranks.append(np.searchsorted(ref,v)/len(ref))
            ok&=(v>=np.quantile(ref,.025))&(v<=np.quantile(ref,.975))
        ok&=abs(ranks[0]-ranks[1])<=.1
        u,v=stats.measures(a,t),stats.measures(b,w)
        row['relative']=dict(n=int(sum(ok)),excluded=int(sum(~ok)),**{
            key:stats.ci((u[key]-v[key])[ok]) for key in ['effect','target_loss','rival_gain','early']})
        out[task]=row
    return out


def crossed_panel(raw,ci):
    out={}
    paired={}
    for k,x in raw.items():
        if not k.startswith('keys_'):
            continue
        model=k[5:]
        for task in ['color','number','relation']:
            rows=[r for r in x['rows'] if r['task']==task]
            assert [r['i'] for r in rows]==list(range(96))
            def wrong(label):
                s=np.array([r['scores'][label] for r in rows])
                return (s[:,0]<=s[:,1])*1.
            values={label:wrong(label) for label in rows[0]['scores']}
            acc={label:ci(1.-v) for label,v in values.items()}
            risk={label:values['L'+label]-values['E'+label]
                  for label in ['first','last','pre','post','both','other']}
            risk['same_name']=.5*(risk['last']-risk['first'])
            risk['advance']=risk['both']-risk['other']
            risk['advance_dummy']=risk['both']-risk['post']
            risk['average_advance']=.5*sum(values[j+'both']-values[j+'other'] for j in ('E','L'))
            risk['early_advance']=values['Eboth']-values['Eother']
            risk['late_advance']=values['Lboth']-values['Lother']
            paired[model,task]=risk
            out[model+'.'+task]=dict(accuracy=acc,errors={s:int(v.sum()) for s,v in values.items()},
                                    effect={s:ci(v) for s,v in risk.items()})
    for (model,task),v in paired.items():
        ref=paired.get(('Pfull',task))
        if ref is not None and model!='Pfull':
            out[model+'.'+task]['extra']={s:ci(x-ref[s]) for s,x in v.items()}
    return out


def stride_panel(raw,ci):
    result={}
    for task in ['color','number','relation']:
        slopes={}
        for model in ['Pfull','Pnative','Pbass']:
            k='stride_'+model
            if k not in raw:
                continue
            x=raw[k]
            assert x['seed']==148101 and x['checkpoint']==raw['main_'+model]['checkpoint']
            rows=[r for r in x['rows'] if r['task']==task]
            assert [r['i'] for r in rows]==list(range(256))
            z=np.asarray([r['scores'] for r in rows])
            m=z[:,:,0]-z[:,:,1]
            err=(m<=0).astype(float)
            slopes[model]=np.diff(err,axis=1)
            acc=[ci(e==0) for e in err.T]
            result[model+'.'+task]=dict(errors=err.sum(0).tolist(),accuracy=acc,
                    capable=all(t[0]>=.65 and t[1]>.5 for t in acc),
                    margins=m.mean(0).tolist(),step=[ci(v) for v in slopes[model].T])
        for model,s in slopes.items():
            if model=='Pfull' or 'Pfull' not in slopes:
                continue
            r=s-slopes['Pfull']
            extra=r[:,1]-.5*(r[:,0]+r[:,2])
            result[model+'.'+task].update(extra=[ci(v) for v in r.T],
                          crossing=ci(extra,primary=True,seed=148102,comparisons=6),
                          posthoc_adjacent=ci(.5*(r[:,0]-r[:,2])))
    return result


def heldout(raw,ci):
    panel={}
    arrays={}
    for k,z in raw.items():
        if not k.startswith('check_'):
            continue
        model=k[6:]
        assert z['checkpoint']==raw['main_'+model]['checkpoint']
        assert z['seed']==149101
        for t in sorted(set(r['task'] for r in z['rows'])):
            rows=[r for r in z['rows'] if r['task']==t]
            assert [r['i'] for r in rows]==list(range(64))
            row=dict(n=len(rows),passed=sum(r['passed'] for r in rows),
                     max_rel=max(r['rel'] for r in rows),max_abs=max(r['absolute'] for r in rows))
            panel[model+'.'+t]=row
            if row['passed']!=len(rows):
                continue
            s=np.asarray([r['scores'] for r in rows])
            m=s[:,:,0]-s[:,:,1]
            hit=(m>0).astype(float)
            row['unmodified_errors']=int(sum(1-hit[:,0]))
            row['early_accuracy']=ci(hit[:,1])
            row['late_accuracy']=ci(hit[:,0])
            row['capable']=all(row[j][0]>=.65 and row[j][1]>.5 for j in ('early_accuracy','late_accuracy'))
            e=np.asarray([r['energy'] for r in rows])
            labels=z['labels']
            for method in ['common','all.total']:
                a,b,c=[labels.index(method+'.'+j) for j in ['rival','unrelated','noise']]
                assert np.allclose(e[:,a,None],e[:,[b,c]],rtol=1e-5,atol=1e-12)
                net=hit[:,a]-hit[:,0]
                lift=m[:,a]-.5*(m[:,b]+m[:,c])
                row[method]=dict(net=ci(net),vs_noise=ci(hit[:,a]-hit[:,c]),
                                  vs_unrelated=ci(hit[:,a]-hit[:,b]),lift=ci(lift),
                                  energy=e[:,a].mean(),fixed=int(sum(net>0)),broken=int(sum(net<0)))
                arrays[model,t,method]=(net,lift,hit[:,0],e[:,a])
    for (model,t,method),(net,lift,base,en) in arrays.items():
        ref=model[0]+'full'
        if model==ref or (ref,t,method) not in arrays:
            continue
        n,g,h,e=arrays[ref,t,method]
        if method=='common':
            assert np.allclose(e,en,rtol=1e-5,atol=1e-12)
        both=(base==0)&(h==0)
        panel[model+'.'+t][method].update(excess=ci(net-n),shared_errors=int(sum(both)),
                excess_lift=ci(lift-g,method=='common',149103 if method=='common' else 142103,8))
    return panel
