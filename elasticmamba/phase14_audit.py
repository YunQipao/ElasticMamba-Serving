"""Verify public totals and artifact identities, optionally replay the private aggregate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(root,private=None):
    d=root/'research/phase14'
    read=lambda name:json.loads((d/'evidence'/(name+'.json')).read_text())
    identities={}
    ledger=read('cost')
    lineage=read('lineage')
    for name,rec in ledger['arms'].items():
        key=name.split('_',1)[1]
        ids=tuple(rec[v] for v in ['checkpoint','basis','order','layout','tokenizer'])
        assert identities.setdefault(key,ids)==ids
        assert rec['queue'] in lineage['frozen']
        assert rec['peak_bytes']>0 and rec['seconds']>=0
    assert lineage['raw_json_count']==len(ledger['arms'])
    total=sum(row['seconds'] for row in ledger['arms'].values())
    total+=sum(row['seconds'] for row in ledger['failures'].values())
    assert total==ledger['process_s']
    assert ledger['busy_s']<=ledger['span_s'] and ledger['busy_s']<=total
    for queue,(_,done,free) in ledger['queues'].items():
        assert done or queue in ledger['failures']
        assert free>=3072
    x=read('margins')
    for model,ref in [('Pnative','Pfull'),('Pbass','Pfull'),('Bnative','Bfull'),
                      ('Snative','Sfull'),('Wbass','Wfull')]:
        for task,rec in x['differences'][model].items():
            r,s=(x['scores'][k][task] for k in (model,ref))
            n=rec['all']['n']
            assert n==r['n']==s['n']
            for a in [r,s]:
                assert a['new']-a['rescued']==a['wrong'][2]-a['wrong'][1]
                assert abs(a['raw_loss'][0]-a['target_loss'][0]-a['rival_gain'][0])<1e-8
            assert abs(rec['all']['effect'][0]*n-r['new']+r['rescued']+s['new']-s['rescued'])<1e-8
            assert rec['scaled0.75']['n']+rec['scaled0.75']['excluded']==n
    for k,v in read('natural').items():
        assert v['manifest']==lineage['remote']['audit']['manifest']
        assert v['n']==lineage['remote']['audit']['n']
    assert len(read('stride'))==len(read('keys'))==9
    r=read('recovery')
    for role,v in r['results'].items():
        gate=r['gates']['direct_'+role.split('.')[0]]
        assert gate['valid']==gate['n'] and len(v['paths'])==99
        for a in v['paths'].values():
            assert abs(a['fixed']-a['broken']-a['net']*v['n'])<1e-8
    if private:
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable,'-m','elasticmamba.phase14_stats',str(private),folder],
                           cwd=root,check=True)
            for f in Path(folder).glob('*.json'):
                assert f.read_bytes()==(d/'evidence'/f.name).read_bytes(),f.name
    if (d/'SHA256SUMS').exists():
        for line in (d/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    print('verified',len(ledger['arms']),'outputs and',len(identities),'model roles')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--private',type=Path)
    args=p.parse_args()
    verify(Path(__file__).resolve().parents[1],args.private.resolve() if args.private else None)
