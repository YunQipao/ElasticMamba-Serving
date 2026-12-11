"""Compile private article exclusions from canonical public metadata and old case IDs.

Canonical input maps original titles to MediaWiki {pageid,title} records. Archive
the exact mapping/response hashes; a live API query is not an immutable release.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import html
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlparse

from .phase9_data import clean_body, digest, file_digest, shingles
from .phase9_eval import read_fixture


def question_key(value):
    return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',html.unescape(value)).casefold())


def title_key(value):
    return unicodedata.normalize('NFC',html.unescape(unquote(value)).replace('_',' ').strip())


def canonical_index(raw):
    out={}
    for title,value in raw.items():
        key=title_key(title)
        if key in out and out[key]['pageid']!=value['pageid']:
            raise ValueError('ambiguous canonical title mapping')
        out[key]=value
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('canonical','nq-metadata','squad-titles','nq','trivia','output','receipt'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--trivia-metadata',type=Path,action='append',required=True)
    p.add_argument('--canonical-extra',type=Path,action='append',default=[])
    p.add_argument('--squad-dev',type=Path)
    p.add_argument('--historical-fixture',type=Path,action='append',required=True)
    p.add_argument('--historical-quality',type=Path,action='append',default=[])
    p.add_argument('--trivia-wikipedia',type=Path,action='append',default=[])
    p.add_argument('--wikipedia-output',type=Path)
    a=p.parse_args();raw_canon=json.loads(a.canonical.read_text())
    for path in a.canonical_extra:raw_canon.update(json.loads(path.read_text()))
    canon=canonical_index(raw_canon)
    def identity(title):
        row=canon.get(title_key(title))
        return 'enwiki:'+str(row['pageid']) if row else None
    nq=defaultdict(set)
    for row in json.loads(a.nq_metadata.read_text()):
        page=identity(row['title'])
        if page:nq[question_key(row['question'])].add(page)
    trivia={};files=defaultdict(set)
    for path in a.trivia_metadata:
        for row in json.loads(path.read_text()):
            trivia[row['question_id']]=row
            for filename,title in zip(row['entity_pages']['filename'],row['entity_pages']['title']):
                page=identity(title)
                if page:files[filename].add(page)
    old=set()
    for path in a.historical_fixture:
        value=read_fixture(path)
        old.update(row['id'] for rows in value['eval'].values() for row in rows)
    for path in a.historical_quality:
        value=json.loads(path.read_text())
        old.update(row['id'] for row in value['scores']['scores']['blind'])
    payload=json.loads(a.squad_titles.read_text())
    titles=payload.get('titles') or [r['title'] for r in payload['data']]
    if a.squad_dev:
        titles += [r['title'] for r in json.loads(a.squad_dev.read_text())['data']]
    excluded={identity(t) for t in titles if identity(t)}
    counts=Counter();cases={};spans=set();unresolved=Counter()
    for source,path in (('naturalquestions',a.nq),('triviaqa',a.trivia)):
        with gzip.open(path,'rt') as handle:
            next(handle)
            for line in handle:
                raw=json.loads(line);rawid=raw.get('id','')
                for q in raw['qas']:
                    key=digest(source+'\n'+q['qid'])
                    matches=nq.get(question_key(q['question']),set()) if source=='naturalquestions' else files.get(rawid.partition('--')[2],set())
                    if source=='triviaqa' and ('/' in rawid.partition('--')[2] or raw['context'].count('[TLE]')!=1):
                        matches=set()
                    if len(matches)==1:cases.setdefault(key,{})[rawid if source=='triviaqa' else '*']={'article':next(iter(matches))}
                    if key not in old:continue
                    excluded.update(matches)
                    if not matches:unresolved[source]+=1
                    if source=='triviaqa':
                        meta=trivia.get(rawid.partition('--')[0],{})
                        for title in meta.get('entity_pages',{}).get('title',[]):
                            page=identity(title)
                            if page:excluded.add(page)
                        for url in meta.get('search_results',{}).get('url',[]):
                            u=urlparse(url)
                            if (u.hostname or '').endswith('wikipedia.org'):
                                page=identity(u.path.partition('/wiki/')[2])
                                if page:excluded.add(page)
                    spans.update(shingles(clean_body(raw['context'])))
                    counts[source+':old_raw_rows']+=1
    original=[];seen=set()
    for path in a.trivia_wikipedia:
        for row in json.loads(path.read_text()):
            ep=row['entity_pages']
            for filename,title,text in zip(ep['filename'],ep['title'],ep['wiki_context']):
                page=identity(title);key=row['question_id']+'--'+filename
                if not page or not text or key in seen:continue
                seen.add(key);qid='original-wikipedia:'+row['question_id'];rawid='p12-original--'+filename
                cases.setdefault(digest('triviaqa\n'+qid),{})[rawid]={'article':page}
                aliases=list(dict.fromkeys([row['answer']['value'],*row['answer']['aliases']]))
                original.append({'id':rawid,'context':'[DOC] [TLE] '+text,
                                 'qas':[{'qid':qid,'question':row['question'],'answers':aliases,
                                         'detected_answers':[{'text':v} for v in aliases]}]})
    if a.wikipedia_output:
        content='\n'.join(json.dumps(r,ensure_ascii=False) for r in [{'header':{'dataset':'TriviaQA-original-wikipedia'}},*original])+'\n'
        with a.wikipedia_output.open('xb') as f:f.write(gzip.compress(content.encode(),mtime=0))
    result={'cases':cases,'excluded_articles':sorted(excluded),'prior_full_shingles':sorted(spans),
            'redirect_scope':'Original-source canonical MediaWiki page IDs and archived redirects; unresolved candidate identities excluded. No pretraining contamination guarantee.'}
    with a.output.open('x') as f:json.dump(result,f,separators=(',',':'))
    receipt={'counts':dict(counts),'known_prior_cases':len(old),'excluded_articles':len(excluded),
             'unresolved_prior_raw_rows':dict(unresolved),'unresolved_squad_titles':sum(identity(t) is None for t in titles),
             'original_wikipedia_rows':len(original),'provenance_sha256':file_digest(a.output),
             'canonical_input_sha256':file_digest(a.canonical),'question_normalization':'NFKC, HTML-unescape, casefold, strip non-word and underscore placeholders',
             'title_normalization':'URL-unquote, HTML-unescape, NFC, underscore-to-space; canonical page ID follows API redirects',
             'scope':'Unresolved old web/multi-snippet rows are conservatively handled through every resolvable original evidence page plus full-passage shingles; do not relabel them as resolved single articles.'}
    receipt['squad_development_release_excluded']=a.squad_dev is not None
    a.receipt.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
