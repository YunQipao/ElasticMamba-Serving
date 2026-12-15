"""D9 external check. Only a scalar norm per family comes from the Full run."""
import json
import time
from pathlib import Path

import torch

from .phase13_transfer import setup,save
from .phase14_pairs import CachedTokenizer,make_case,model
from .phase14_direct import exact
from .phase14_rescue import masks


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    torch.manual_seed(149102)
    group=a.role.split('_')[-1][0]
    fields=['entity','random'] if group=='P' else ['color','number']
    refs=None
    if not a.role.endswith('full'):
        control=json.loads((Path(a.output).parent/f'check_{group}full.json').read_text())
        assert control['seed']==149101 and all(r['passed'] for r in control['rows'])
        refs={(r['task'],r['i']):r['unit'] for r in control['rows']}
    out=[]
    for t in fields:
        for i in range(64):
            row,tags=exact(m,q,make_case(tok,t,i,149101),{'all':list(range(len(m.layers)))},
                           a.device,focused=True,reference=None if refs is None else refs[t,i])
            out.append(row)
            if i%16==15:
                print(t,i+1,sum(r['passed'] for r in out),time.monotonic()-start,flush=True)
    save(a,start,dict(seed=149101,labels=tags,rows=out))


if __name__=='__main__':
    main()
