"""Bounded pinned TriviaQA column reads and policy-compliant Wiki identity queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import requests
import pyarrow.parquet as pq

from .phase11_nq_metadata import Ranges


class PublicRanges(Ranges):
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n>200*2**20:raise RuntimeError('single column above200MiB bound')
        if n<=4*2**20:return super().read(n)
        pieces=[]
        while n:
            length=min(n,4*2**20);pieces.append(super().read(length));n-=length
        return b''.join(pieces)


def trivia(args):
    index=json.loads(args.index.read_text());args.output.mkdir(parents=True,exist_ok=True)
    columns=(['question','question_id','entity_pages.doc_source','entity_pages.filename','entity_pages.title',
              'search_results.filename','search_results.title','search_results.url'] if args.kind=='metadata' else
             ['question','question_id','entity_pages.filename','entity_pages.title','entity_pages.wiki_context','answer.aliases','answer.value'])
    def one(row):
        url='https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/'+args.revision+'/'+row['path']
        stream=PublicRanges({'size':row['size'],'url':url},args.revision)
        table=pq.ParquetFile(stream,pre_buffer=False).read(columns=columns,use_threads=False)
        values=table.to_pylist();blob=json.dumps(values,sort_keys=True,ensure_ascii=False).encode()
        target=args.output/(args.kind+'-'+row['path'].split('/')[-1]+'.json')
        with target.open('xb') as f:f.write(blob)
        return {'file':row['path'],'rows':len(values),'range_bytes':stream.transferred,'range_requests':stream.calls,
                'selected_column_json_sha256':hashlib.sha256(blob).hexdigest()}
    with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(one,index))
    args.receipt.write_text(json.dumps({'revision':args.revision,'columns':columns,'files':records,
                                      'scope':'Validated HTTP206 column ranges, not full Parquet file hashes'},indent=2)+'\n')


def wiki(args):
    titles=json.loads(args.titles.read_text());args.output.mkdir(parents=True,exist_ok=True)
    agent='ElasticMamba-Serving-Research/0.12 (https://github.com/YunQipao/ElasticMamba-Serving; article provenance audit)'
    def batch(i):
        block=titles[i*50:(i+1)*50];target=args.output/f'{i:04d}.json'
        if target.exists():return json.loads(target.read_text())
        for attempt in range(3):
            try:
                r=requests.get('https://en.wikipedia.org/w/api.php',params={'action':'query','format':'json','redirects':1,
                                   'titles':'|'.join(block),'maxlag':5},headers={'User-Agent':agent},timeout=25)
                r.raise_for_status();value=r.json()
                if 'query' not in value:raise ValueError('API query incomplete')
                record={'requested':block,'response':value}
                with target.open('x') as f:json.dump(record,f,ensure_ascii=False)
                time.sleep(.3);return record
            except Exception:
                if attempt==2:raise
                time.sleep(2+attempt*3)
    with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(batch,range((len(titles)+49)//50)))
    result={};missing=0;redirects=0
    for record in records:
        q=record['response']['query'];links={r['from']:r['to'] for key in ('normalized','converted','redirects') for r in q.get(key,[])}
        pages={r['title']:r for r in q['pages'].values()};redirects+=len(q.get('redirects',[]))
        for raw in record['requested']:
            title=raw;seen=set()
            while title in links and title not in seen:seen.add(title);title=links[title]
            row=pages.get(title)
            if row and 'missing' not in row and row.get('ns')==0:result[raw]={'pageid':row['pageid'],'title':row['title']}
            else:missing+=1
    blob=json.dumps(result,sort_keys=True,ensure_ascii=False).encode()
    target=args.output/'canonical.json'
    with target.open('xb') as f:f.write(blob)
    args.receipt.write_text(json.dumps({'requested':len(titles),'resolved':len(result),'missing':missing,
                                      'redirect_records':redirects,'mapping_sha256':hashlib.sha256(blob).hexdigest(),
                                      'scope':'Snapshot of selected live API responses; archive all responses and verify before use'},indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    t=s.add_parser('trivia');t.add_argument('--index',type=Path,required=True);t.add_argument('--revision',required=True)
    t.add_argument('--kind',choices=('metadata','wikipedia'),required=True)
    w=s.add_parser('wiki');w.add_argument('--titles',type=Path,required=True)
    for parser in (t,w):
        parser.add_argument('--output',type=Path,required=True);parser.add_argument('--receipt',type=Path,required=True)
    args=p.parse_args();(trivia if args.mode=='trivia' else wiki)(args)


if __name__=='__main__':main()
