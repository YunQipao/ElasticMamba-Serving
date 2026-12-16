"""Factual extracts and edited pairs, not original QA scores. Keep all sources on the compute host."""
import json,re,itertools,argparse
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from tokenizers import Tokenizer
from .phase14_articles import sha,PAT,EXPECTED
from .phase12_history_overlap import audit,read,digest

FIN='831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc'

def records(name,path,enc):
    if name=='drop':
        assert digest(path)==EXPECTED
        with ZipFile(path) as z:
            rows=json.loads(z.read('drop_dataset/drop_dataset_train.json'))
        for doc in sorted(rows,key=lambda x:sha('153101'+x)):
            if not doc.startswith('nfl_'):continue
            text=rows[doc]['passage'].strip()
            for a,b in itertools.combinations(PAT.finditer(text),2):
                if a[1]==b[1] or a[3]==b[3]:continue
                if not all(text.count(x[1])==1 and len(re.findall(r'(?<!\d)'+x[3]+r'-yard',text))==1
                           and len(enc(' '+x[3]))==1 for x in (a,b)):continue
                # Retain the original clauses. Do not assert that the edited game has a valid score.
                yield doc,text,[x[1]+' '+x[2] for x in (a,b)],[a[3],b[3]],'Game excerpts:','-yard …'
                break
    else:
        assert digest(path)==FIN
        for row in sorted(read(path),key=lambda r:sha('153101'+r['id'])):
            doc='/'.join(row['id'].split('/')[:2])
            tab=row['table']
            source='\n'.join(' | '.join(r) for r in tab)
            found=False
            for j,header in enumerate(tab[0][1:],1):
                if not header or len(header)>50:continue
                valid=[]
                for line in tab[1:]:
                    if len(line)<=j or not re.search('[a-z]',line[0]) or len(line[0])>60:continue
                    if any(s in line[0] for s in ('total','net ','change','percent','%','ratio')):continue
                    number=line[j].replace('$','').strip()
                    if re.fullmatch('[1-9][0-9]{3,8}',number) and source.count(number)==1 and source.count(line[0])==1:
                        valid.append((line[0],number))
                for (x,u),(y,v) in itertools.combinations(valid,2):
                    if len(enc(' '+u))!=len(enc(' '+v)) or len(enc(' '+u))<2:continue
                    yield doc,source,[x+':',y+':'],[u,v],doc+' | '+header,''
                    found=True
                    break
                if found:break

def main():
    p=argparse.ArgumentParser()
    for k in ('archive','fin','tokenizer','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--banks',nargs='+',type=Path,required=True)
    a=p.parse_args()
    tok=Tokenizer.from_file(str(a.tokenizer))
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    result={}
    for name,path in [('drop',a.archive),('finance',a.fin)]:
        rows=[];seen=set()
        for doc,text,keys,nums,lead,end in records(name,path,enc):
            if doc in seen:continue
            seen.add(doc)
            def story(f):
                return enc(lead+''.join('\n'+keys[j]+' '+nums[j^f]+end for j in range(2)))
            h=[story(0),story(1)]
            if Counter(h[0])!=Counter(h[1]):continue
            cues=[enc('\n'+k) for k in keys]
            vs=[enc(' '+u) for u in nums]
            if not all(enc('\n'+k+' '+u)==q+v for k,q in zip(keys,cues) for u,v in zip(nums,vs)):continue
            if int(sha(doc),16)%2:cues.reverse();vs.reverse()
            rows.append(dict(cluster=doc,histories={'correct':enc(text)},h=h,q=cues,v=vs,labels=keys,nums=nums))
            if len(rows)==400:break
        excluded=set();proofs=[]
        for bank in a.banks:
            r=audit(read(bank),{'eval':{'held':rows}},16)
            excluded.update(r['matched_articles_by_split']['held'])
            proofs.append([digest(bank),r['unique_historical_token_streams']])
        keep=[];spans=set()
        for r in rows:
            h=r['histories']['correct']
            s={tuple(h[i:i+16]) for i in range(len(h)-15)}
            if r['cluster'] in excluded or s & spans:continue
            spans.update(s);keep.append(r)
        cases=[]
        for r in keep[10:]:
            others=[x for x in keep[:10] if not set(x['nums'])&set(r['nums']) and not set(x['labels'])&set(r['labels'])]
            if not others:continue
            r['other']=min(others,key=lambda x:abs(len(x['h'][0])-len(r['h'][0])))['h'][0]
            cases.append(r)
            if len(cases)==64:break
        meta=dict(n=len(cases),eligible=len(rows),overlap=len(excluded),unique=len(keep),banks=proofs,
                  sha=digest(path),manifest=sha(json.dumps(cases,sort_keys=True)))
        result[name]=dict(meta=meta,cases=cases)
        print(name,len(rows),len(excluded),len(keep),len(cases),flush=True)
    with a.output.open('x') as f:json.dump(result,f)

if __name__=='__main__':main()
