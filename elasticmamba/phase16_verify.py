"""Public, standard-library-only regression and release audit."""
import csv
import hashlib
import json
from pathlib import Path
import re


def verify():
    root=Path('research/phase16')
    paths=set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        assert p.startswith(('elasticmamba/phase16_', 'research/phase16/')) and '..' not in Path(p).parts
        f=Path(p)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h and f not in paths,p
        paths.add(f)
        if f.suffix=='.md':
            for link in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if not link.startswith(('http','#')):
                    assert (f.parent/link.split('#')[0]).exists(),(p,link)
    expected={f for f in root.rglob('*') if f.is_file() and f.name!='SHA256SUMS'}
    expected.update(Path('elasticmamba').glob('phase16_*.py'))
    assert expected==paths,expected^paths
    read=lambda k:json.loads((root/'evidence'/(k+'.json')).read_bytes())
    data=read('lifecycle')
    with (root/'evidence/screen.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(data)
    for row in rows:
        k=row['condition']
        r=data[k]
        assert sum(r['cost'])==int(row['active'])==r['payload']
        assert abs(1-r['errors']/(4*r['n'])-float(row['mean']))<1e-10
    for field in ['color','number']:
        arm=lambda x:data['main_'+x+'_'+field+'_32']
        assert arm('Pfull_f32')['payload']==51658752
        assert arm('Pfull_f16')['payload']==arm('Pnative_f32')['payload']==26419200
        assert arm('Pbass_f32')['payload']==26492928
        for key in ['Pnative_f32','Pbass_f32','Pfull_f32','Pfull_once','Pfull_period']:
            v=read('contrasts')[key+'_'+field]
            assert arm(key)['n']==arm('Pfull_f16')['n']==128
            assert v['gained']-v['lost']==arm(key)['errors']-arm('Pfull_f16')['errors']
            assert abs(v['delta'][0]-(v['gained']-v['lost'])/512)<1e-12
        for k,v in read('behavior')[field].items():
            assert sum(map(sum,v['confusion']))==1024
            assert abs(v['p4']-v['single'][0]**4)<1e-12
            assert v['all4'][0]<=v['single'][0]
    assert sum(r['eq']['fail'] for r in read('failed_scan'))==9
    assert sum(v[0] for v in read('official')['checks'])==776
    assert sum(v[1] for v in read('official')['checks'])==0
    assert sum(v[2] for v in read('terminal')['gates'])==15
    for r in read('cpu').values():
        assert r['max_read']<1e-8 and r['negative']>1e-6
    cost=read('cost')
    assert cost['process_s']<=12*3600 and cost['busy_s']<=cost['process_s']
    assert set(cost['queues'])==set(read('lineage'))
    for name,v in cost['arms'].items():
        role=name.split('_',1)[1]
        if role in ('Pfull','Pnative','Pbass'):
            assert v['checkpoint']==cost['arms']['main_'+role]['checkpoint']
        assert len(v['sha256'])==64
    assert len(read('versions')['parent'])==40
    packed=read('packed')
    for name in ('timed_Pfull','timed_Pnative','timed_Pbass','halftimed_Pfull','stateonly_Pfull'):
        rec=packed[name]
        assert all(rec['gates']) and not any(rec['contenders'])
        assert [v['b'] for v in rec['timing']]==[1,16]
        assert all(v['gate'] for v in rec['timing'])
    assert all(not any(v['contenders']) for v in read('profile').values())
    assert all(len(m['sha256'])==64 for m in cost['arms'].values())
    print('PASS',len(paths),'files',len(cost['arms']),'numeric outputs',len(data),'cells')


if __name__=='__main__':
    verify()
