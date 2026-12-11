"""Prospective article-identity/redirect-aware QA compiler; private text outputs only."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from . import phase9_data as data
from .phase9_eval import read_fixture
from .phase9_hard import choose_foils, prior_catalog
from .phase11_benchmark import augment


def write(path, value):
    payload=json.dumps(value,ensure_ascii=False,separators=(',',':')).encode()
    with Path(path).open('xb') as handle:
        handle.write(gzip.compress(payload,mtime=0))


def build(args):
    tok=Tokenizer.from_file(str(args.tokenizer))
    provenance=json.loads(args.provenance.read_text())
    prior=[prior_catalog(tok,read_fixture(path)) for path in args.previous]
    old=tuple(set.union(*parts) for parts in zip(*prior))
    excluded_articles=set(provenance['excluded_articles'])
    old_shingles=old[-1] | set(provenance.get('prior_full_shingles',[]))
    old_questions=old[-2] | set(provenance.get('additional_prior_questions',[]))
    output={'train':{},'eval':{}}
    report={'history_cap':args.length,'excluded_articles':len(excluded_articles),
            'provenance_sha256':data.file_digest(args.provenance),'previous_sha256':[data.file_digest(p) for p in args.previous],
            'uses_model_scores':False,'sources':{},'redirect_scope':provenance['redirect_scope']}
    maps=provenance['cases']
    selected_global=set(excluded_articles)
    for source,path in (('naturalquestions',args.nq),('triviaqa',args.trivia)):
        docs=[];stats=Counter(); identities={}
        with gzip.open(path,'rt') as handle:
            next(handle)
            for line in handle:
                raw=json.loads(line)
                if source=='triviaqa' and raw['context'].count('[TLE]')!=1:
                    stats['multi_snippet_excluded']+=1;continue
                for q in raw['qas']:
                    key=data.digest(source+'\n'+q['qid'])
                    item=maps.get(key,{}).get(raw.get('id',''),maps.get(key,{}).get('*'))
                    if item is None:
                        stats['unresolved_identity']+=1;continue
                    article=item['article']
                    if article in excluded_articles:
                        stats['known_prior_article']+=1;continue
                    aliases=[r['text'] for r in q['detected_answers']]+q['answers']
                    data.MAX_HISTORY=args.length
                    body=data.clean_body(raw['context'])
                    # Benchmark construction may use release spans; models never see labels as query inputs.
                    # Select the release's first visible alias and a seeded target slot, without model scores.
                    match=next((m for alias in aliases if (m:=re.search(data.passage_pattern(alias),body,re.I))),None)
                    if match is None:continue
                    whole=tok.encode(body,add_special_tokens=False)
                    token_at=next((i for i,(_,end) in enumerate(whole.offsets) if end>match.start()),0)
                    desired_slot=(10+int(data.digest('p12-fact-position:'+article+key),16)%81)/100
                    start=max(0,min(max(0,len(whole.ids)-args.length-8),token_at-int(desired_slot*args.length)))
                    body=body[whole.offsets[start][0]:]
                    doc=data.one_document(tok,source,body,article,[(q['qid'],q['question'],aliases)],train=False)
                    if doc is None:continue
                    # Same canonical ID across releases/domains, never a passage-prefix proxy.
                    doc=replace(doc,cluster=article)
                    if doc.id in old[1] or key in old[2] or data.normalize(q['question']) in old_questions:
                        stats['prior_question_or_passage']+=1;continue
                    if data.shingles(doc.text)&old_shingles:
                        stats['prior_content_shingle']+=1;continue
                    docs.append(doc);identities[doc.id]=item
        rows=[];used_questions=set();seen_spans=set(old_shingles)
        # Select disjoint development first, then the frozen article confirmation.
        for split,count in (('development',args.dev_count),('blind',args.count)):
            chosen=[]
            for doc in sorted(docs,key=lambda d:data.digest('p12-article:'+d.cluster+':'+d.id)):
                development_article=int(data.digest('p12-dev:'+doc.cluster),16)%8==0
                if development_article != (split=='development'):continue
                if doc.cluster in selected_global:continue
                question=doc.questions[0]
                if question.id in used_questions:continue
                spans=data.shingles(doc.text)
                if spans&seen_spans:continue
                chosen_foils=choose_foils(tok,doc,question)
                if chosen_foils is None:
                    stats['insufficient_matched_foils']+=1;continue
                _,foils=chosen_foils
                labels=[question.gold,*[f[0] for f in foils]]
                targets=[question.target,*[f[1] for f in foils]]
                order=sorted(range(4),key=lambda i:data.digest('p12-answer:'+question.id+labels[i]))
                row={'id':question.id,'cluster':doc.cluster,'family':doc.id,'source':source,
                     'histories':{'correct':doc.history,'none':[]},'suffix':question.suffix,
                     'choices':[targets[i] for i in order],'gold':order.index(0),
                     'aliases':question.aliases,'counterfactual_gold':None,'continuation':doc.continuation}
                chosen.append((row,doc));selected_global.add(doc.cluster);used_questions.add(question.id);seen_spans.update(spans)
                if len(chosen)==count:break
            if len(chosen)!=count:
                raise ValueError(f'{source} {split}: {len(chosen)} eligible independent articles, requested {count}')
            augment(tok,[r for r,d in chosen],[d for r,d in chosen])
            output['eval'].setdefault(split,[]).extend(r for r,d in chosen)
            rows.extend(chosen)
        report['sources'][source]={'development_articles':args.dev_count,'blind_articles':args.count,
                                  'histories':dict(Counter(len(r['histories']['correct']) for r,d in rows)),
                                  'answer_tokens':dict(Counter(len(r['choices'][r['gold']]) for r,d in rows)),
                                  'selection_counts':dict(stats),'raw_source_sha256':data.file_digest(path)}
    write(args.output,output)
    report['fixture_sha256']=data.file_digest(args.output)
    report['article_identity_cross_split_overlap']=0
    report['development_partition']='Canonical article SHA256 modulo8 equals0; all other buckets reserved for blind, consistent across history lengths.'
    report['tokenizer_sha256']=data.file_digest(args.tokenizer)
    args.receipt.write_text(json.dumps(report,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('tokenizer','provenance','nq','trivia','output','receipt'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--previous',type=Path,action='append',required=True)
    parser.add_argument('--length',type=int,choices=(128,256,512),required=True)
    parser.add_argument('--count',type=int,default=320)
    parser.add_argument('--dev-count',type=int,default=32)
    build(parser.parse_args())


if __name__=='__main__':main()
