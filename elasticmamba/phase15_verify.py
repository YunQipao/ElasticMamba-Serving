"""Offline integrity and endpoint consistency check. Does not require restricted matrices."""
import csv,hashlib,json,sys
from pathlib import Path

def check(root=Path('.')):
    d=root/'research/phase15'
    def read(name):return json.loads((d/'evidence'/(name+'.json')).read_text())
    total=0
    for line in (d/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert name.startswith(('research/phase15/','elasticmamba/phase15_'))
        assert '..' not in Path(name).parts
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
        total+=1
    cost=read('cost')
    arms=cost['arms']
    for name,rec in arms.items():
        assert len(rec['sha256'])==64
        role=name.split('_',1)[1]
        assert all(rec['checkpoint']==r['checkpoint'] for k,r in arms.items() if k.split('_',1)[1]==role)
    assert all(len({arms['main_'+pre+m]['checkpoint'] for m in ('full','native','bass')})==3 for pre in 'LNP')
    assert len({r['schedule_sha256'] for r in cost['training'].values() if r['step']==680})==1
    assert sum(r['step']==680 for r in cost['training'].values())==3
    for g in 'LNP':
        a=read(g)
        for t in ['color','number']:
            for k in ['full','native','bass']:
                z=a[t]['base'][k]
                assert sum(map(sum,z['matrix']))==4*z['n']==1024
                assert z['all4'][0]<=z['binding'][0]
                assert abs(sum(z['margins'])/4-z['bc'][0])<1e-8
                if k!='full':
                    h=a[t]['support'][k]
                    assert h['strict']['n']+h['strict']['excluded']==256
                    assert h['half']['n']<=h['strict']['n']<=h['wide']['n']
                    assert abs(z['select'][0]-a[t]['base']['full']['select'][0]-a[t]['base'][k+'_vs_full']['select'][0])<1e-9
    for f,x in read('edit_effects').items():
        for m,y in x.items():
            assert y['checks']==384 and y['rel']<=2e-5 and y['max_error']<2e-5
            for a,b in y['edits'].values():
                for w in (a,b):
                    assert abs(w['net'][0]*96-w['fixed']+w['lost'])<1e-6
    boundary=read('boundary_effects')
    assert all(not v['failed'] and v['isolated'] for v in boundary.values())
    assert boundary['full']['stored']==boundary['native']['stored']
    print('PASS',total,'files',len(arms),'numeric outputs')
if __name__=='__main__':check()
