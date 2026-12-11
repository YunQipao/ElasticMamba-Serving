"""Read-only execution-side overlap audit; export counts/hashed identities, never old text."""
import argparse
from array import array
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:return json.load(f)


def integer_streams(value):
    if isinstance(value,list):
        if len(value)>=16 and all(type(x) is int for x in value):yield value
        else:
            for item in value:yield from integer_streams(item)
    elif isinstance(value,dict):
        for item in value.values():yield from integer_streams(item)


def audit(bank,fixture,width):
    lookup=defaultdict(set)
    for split,rows in fixture['eval'].items():
        for row in rows:
            ids=row['histories']['correct']
            for i in range(len(ids)-width+1):lookup[tuple(ids[i:i+width])].add((split,row['cluster']))
    streams={};roles=Counter()
    for role,value in bank.items():
        for ids in integer_streams(value):
            key=hashlib.sha256(array('I',ids).tobytes()).digest();streams.setdefault(key,ids);roles[role]+=1
    for _,_,prefix,answer in bank.get('lambada',[]):
        ids=prefix+answer
        if len(ids)>=16:streams.setdefault(hashlib.sha256(array('I',ids).tobytes()).digest(),ids)
    matched=set()
    for ids in streams.values():
        for i in range(len(ids)-width+1):matched.update(lookup.get(tuple(ids[i:i+width]),()))
    return {'unique_historical_token_streams':len(streams),'historical_tokens_in_unique_streams':sum(map(len,streams.values())),
            'stream_counts_by_root_field_before_deduplication':dict(roles),
            'matched_articles_by_split':{split:sorted(article for role,article in matched if role==split) for split in fixture['eval']},
            'scope':'Every >=16-integer token stream in the inherited data bank plus complete LAMBADA prefix+answer; literal windows only, not semantic/pretraining decontamination'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('history','fixture','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    bank,fixture=read(a.history),read(a.fixture)
    result={'bank_sha256':digest(a.history),'fixture_sha256':digest(a.fixture),
            'widths':{str(width):audit(bank,fixture,width) for width in (16,32)},'read_only':True}
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
