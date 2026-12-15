"""Article preparation for diagnostic completions from DROP dev. Never export source text."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
from zipfile import ZipFile

from tokenizers import Tokenizer

from .phase12_history_overlap import audit, read


PAT = re.compile(r"""(?<![A-Za-z.'-])([A-Z][A-Za-z.'-]+ [A-Z][A-Za-z.'-]+) ((?:had|got|made|kicked|scored|caught|completed|throwing|ran for|getting|making|kicking|catching|scoring|completing|nailing|nail|nailed|hit|hitting|connecting on|booted|booting|with|threw|adding|added|running for|taking|on|managed|missed|drilled|put through|scampered for|received|caught|throw|getting himself) (?:a|an|his)) ([1-9][0-9]?)-yard""")
EXPECTED = '39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6'


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select(path, tok):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED
    with ZipFile(path) as z:
        data = json.loads(z.read('drop_dataset/drop_dataset_dev.json'))
    def enc(x):
        return tok.encode(x, add_special_tokens=False).ids
    records = []
    for doc in sorted(data, key=lambda k: sha('143011'+k)):
        if not doc.startswith('nfl_'):
            continue
        text = data[doc]['passage'].strip()
        pairs = itertools.combinations(PAT.finditer(text), 2)
        for a,b in pairs:
            if len(a[3]) != len(b[3]) or a[3] == b[3] or a[1] == b[1]:
                continue
            if not all(text.count(m[1]) == 1 and
                       len(re.findall(r'(?<!\d)'+m[3]+r'-yard', text)) == 1
                       for m in (a,b)):
                continue
            if not all(len(enc(' '+m[3])) == 1 for m in (a,b)):
                continue
            changed = text[:a.start(3)]+b[3]+text[a.end(3):b.start(3)]+a[3]+text[b.end(3):]
            orig,swap = enc(text),enc(changed)
            if len(orig)!=len(swap) or len(orig)>640:
                continue
            left,right = enc(' '+a[3]),enc(' '+b[3])
            if [(x,y) for x,y in zip(orig,swap) if x!=y] != [(left[0],right[0]),(right[0],left[0])]:
                continue
            if int(sha(doc+'target'),16)%2:
                a,b=b,a
                left,right=right,left
            cue=enc('\nAccording to the report, '+a[1]+' '+a[2])
            assert a[1]+' '+a[2]+' '+a[3]+'-yard' in text
            assert a[1]+' '+a[2]+' '+b[3]+'-yard' in changed
            records.append(dict(cluster=doc,histories={'correct':orig},swap=swap,cue=cue,
                                options=[left,right],names=[a[1],b[1]],numbers=[a[3],b[3]],
                                later=int(a.start()>b.start())))
            break
    return records


def main():
    p=argparse.ArgumentParser()
    for k in ('archive','tokenizer','output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--banks',nargs='+',type=Path,required=True)
    args=p.parse_args()
    tok=Tokenizer.from_file(str(args.tokenizer))
    rows=select(args.archive,tok)
    excluded=set()
    proofs=[]
    for path in args.banks:
        result=audit(read(path),{'eval':{'held':rows}},16)
        excluded.update(result['matched_articles_by_split']['held'])
        proofs.append([hashlib.sha256(path.read_bytes()).hexdigest(),result['unique_historical_token_streams']])
    seen=set()
    keep=[]
    for r in rows:
        ids=r['histories']['correct']
        spans={tuple(ids[i:i+16]) for i in range(len(ids)-15)}
        if r['cluster'] in excluded or seen & spans:
            continue
        seen.update(spans)
        keep.append(r)
    # Unrelated donor documents are disjoint from the scored population.
    bank=keep[:10]
    cases=[]
    for row in keep[10:]:
        eligible=[x for x in bank if not set(x['names']) & set(row['names'])
                  and not set(row['numbers']) & set(x['numbers'])]
        if not eligible:
            continue
        orig=row['histories']['correct']
        other=min((x['histories']['correct'] for x in eligible),key=lambda z:abs(len(z)-len(orig)))
        cases.append(dict(orig=orig,swap=row['swap'],other=other,cue=row['cue'],
                          options=row['options'],later=row['later']))
    info=dict(eligible=len(rows),excluded=len(excluded),after=len(keep),n=len(cases),
              manifest=sha(json.dumps(cases,sort_keys=True)),banks=proofs,
              later=sum(r['later'] for r in cases))
    with args.output.open('x') as f:
        json.dump(dict(cases=cases,info=info),f)
    print(json.dumps(info))


if __name__=='__main__':
    main()
