"""Public, standard-library-only regression and release audit."""
import csv
import hashlib
import json
from pathlib import Path
import re


def verify():
    root=Path('research/phase17')
    paths=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        assert p.startswith(('elasticmamba/phase17_', 'research/phase17/')) and '..' not in Path(p).parts
        f=Path(p)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h and f not in paths,p
        paths.add(f)
        if f.suffix=='.md':
            for link in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if not link.startswith(('http','#')):
                    assert (f.parent/link.split('#')[0]).exists(),(p,link)
    expected={f for f in root.rglob('*') if f.is_file() and f.name!='SHA256SUMS'}
    expected.update(Path('elasticmamba').glob('phase17_*.py'))
    assert expected==paths,expected^paths
    read=lambda k:json.loads((root/'evidence'/(k+'.json')).read_bytes())
    panel=read('panel')
    rows=list(csv.DictReader((root/'evidence/frontier.csv').open()))
    assert len(panel)==len(rows)
    for r in rows:
        v=panel[r['arm']]
        assert sum(v['parts'])==v['bytes']==int(r['bytes'])
        assert abs(1-v['errors']/(4*v['n'])-float(r['accuracy']))<1e-12
        assert v['joint'][0]<=v['score'][0]
        assert v['score'][1]<=v['score'][0]<=v['score'][2]
    paired=read('paired')
    main=[k for k,v in paired.items() if v['primary']]
    assert len(main)==6
    for name in main:
        a,b=name.split('-vs-')
        aa,bb=panel[a],panel[b]
        x=paired[name]
        assert aa['n']==bb['n']==96 and x['delta'][1]>0 and x['delta'][0]>.05
        assert bb['errors']-aa['errors']==x['gained']-x['lost']
        assert abs(x['delta'][0]-(bb['errors']-aa['errors'])/384)<1e-12
    assert panel['confirm_Pfull_i4_color']['bytes']==panel['confirm_Pbass_i8_number']['bytes']==8454144
    assert panel['confirm_Pfull_e4_color']['bytes']==panel['confirm_Pbass_f16_number']['bytes']==14352384
    for v in read('gates').values():
        assert all(v['fp'])
        for _,g in v['checks']:
            assert g['finite'] and not g['restart'] and not g['neq']
    checks=read('regression')
    assert all(checks['codec'].values())
    assert sum(r['n'] for r in checks['rows'])==360
    assert all(r['independent'] and r['duplicate'] and not r['failed'] for r in checks['rows'])
    assert all(z['ok'] for r in read('upstream')['replay'] for z in r)
    assert read('legacy')['Pfull_f16_color']['rel']>2e-5
    assert set(read('data')['wiki_Pfull']['articles']).isdisjoint(read('data')['long_Pfull']['articles'])
    for group in ['Pnative','Nnative']:
        row=read('ring')[group]
        assert row['delta'][2]<0 and row['color'][2]<0 and row['number'][2]<0
    assert all(r['capped']==16 for r in read('generation').values())
    cost=read('cost')
    assert cost['process_s']<=43200 and cost['busy_s']<=cost['process_s']
    assert set(cost['queues'])==set(read('lineage'))
    complete={name:tag for tag,q in cost['queues'].items() for name,t in q['times'].items() if t['code']==0}
    failed={name for q in cost['queues'].values() for name,t in q['times'].items() if t['code']!=0}
    assert complete=={name:arm['queue'] for name,arm in cost['arms'].items()}
    assert failed=={'turns_Pfull','turns_Pnative','rplong_Pfull'} and failed<=set(complete)
    assert sum(t['seconds'] for q in cost['queues'].values() for t in q['times'].values())==cost['process_s']
    assert max(map(int,cost['queues']['cold']['sampled_context_histogram']['pause_Pfull']))==1
    assert len(read('turns'))==16 and len(read('pause'))==6
    assert set(read('onset'))=={'P_2048','P_8192','N_2048','N_8192'}
    for group in ['P','N']:
        early=read('onset')[group+'_2048']
        late=read('onset')[group+'_8192']
        assert early['gap']['late'][1]>0>early['gap']['continuous'][2]
        assert early['did'][2]<0 and late['did'][1]<0<late['did'][2]
    assert len(read('timings'))==57
    for k,v in cost['arms'].items():
        model=k.split('_')[1]
        if model in ('Pfull','Pnative','Pbass'):
            assert v['checkpoint']==cost['arms']['confirm_'+model]['checkpoint']
    systems=read('systems')
    timing=read('timings')
    profiles=read('profile')
    assert set(timing)==set(profiles)
    for name,q in read('quality_links').items():
        arm,mode=name.split('_')
        assert q['bytes']==panel[q['source']+'_'+mode+'_color']['bytes']
        assert q['eligible']==(q['n']==96 and min(z[1] for z in q['gap'].values())>=-.05)
    for run,v in systems.items():
        for c in v['cap']:
            b=c['maximum']
            size=c['allocated']//b
            assert c['finite'] and b*size==c['allocated']<=512*1024**2<(b+1)*size
    from statistics import median
    for key,rows in timing.items():
        assert len({r['run'] for r in rows})==len(rows)==profiles[key]['n']==3
        graph=median(median(t[2] for t in row['graph']) for row in rows)
        assert graph==profiles[key]['graph'][2]
        q=read('quality_links')['_'.join(key.split('_')[:2])]
        assert profiles[key]['payload']==q['bytes']
        for row in rows:
            arm=cost['arms'][row['run']]
            assert arm['checkpoint']==cost['arms'][q['source']]['checkpoint']
            hist=cost['queues'][arm['queue']]['sampled_context_histogram'][row['run']]
            assert max(map(int,hist))<=1 and not any(read('systems')[row['run']]['contenders'])
    for cell in read('onset').values():
        assert abs(cell['did'][0]-(cell['gap']['continuous'][0]-cell['gap']['late'][0]))<1e-10
    for cell in read('turns').values():
        assert abs(cell['delta'][0]-(cell['gained']-cell['lost'])/(4*cell['n']))<1e-10
    for key,r in read('pause').items():
        if key.startswith('copy'):
            assert r['exact'] and r['cold_bytes']==r['active_bytes']
    print('PASS',len(paths),'files',len(cost['arms']),'outputs',len(panel),'paired cells',len(read('profile')),'timing cells')


if __name__=='__main__':
    verify()
