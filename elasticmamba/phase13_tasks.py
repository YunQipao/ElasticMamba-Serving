"""Fresh, label/load-balanced functional banks; old Phase12 banks stay unchanged."""
import numpy as np
from .phase12_functions import DOMAINS
from .phase9_data import digest, encode


def memory_tasks(tok, seed, count, split):
    if split not in ('train','development','confirmation') or count % 24:
        raise ValueError('separate registered split and complete24-family balance required')
    rng=np.random.default_rng(seed);rows=[]
    for i in range(count):
        domain=tuple(DOMAINS)[i%3];field,values=DOMAINS[domain]
        load=(4,8)[(i//12)%2];keys=rng.choice(100000,size=load,replace=False)+seed*100000
        target=int(rng.integers(load));labels=rng.integers(4,size=load);labels[target]=(i//3)%4
        if split=='train':
            facts='\n'.join(f'Record {k}: the {field} is {values[v]}.' for k,v in zip(keys,labels))
            question=f'Which {field} is recorded for record {keys[target]}?'
        elif split=='development':
            facts='\n'.join(f'Entry {k} stores {values[v]} under the heading {field}.' for k,v in zip(keys,labels))
            question=f'Find the {field} stored in entry {keys[target]}.'
        else:
            facts='\n'.join(f'In this manifest, item {k} has {field} = {values[v]}.' for k,v in zip(keys,labels))
            question=f'According to the manifest, give the {field} assigned to item {keys[target]}.'
        filler='The archivist reviewed an unrelated index without changing any recorded information. '*4
        for condition,text in [('near',filler+'\n'+facts),('far',facts+'\n'+filler)]:
            rows.append({'id':digest(f'p13-functions:{split}:{seed}:{i}'),'domain':domain,'condition':condition,
                         'load':load,'target_position':target,'queried_key':int(keys[target]),'fact_keys':[int(k) for k in keys],
                         'history':encode(tok,'Archive:\n'+text),'suffix':encode(tok,'\nQuestion: '+question+'\nAnswer:'),
                         'choices':[encode(tok,' '+v) for v in values],'gold':int(labels[target])})
    return rows
