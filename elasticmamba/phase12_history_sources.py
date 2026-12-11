"""Conservatively extend article exclusions to all historical QuAC/CoQA releases."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

from .phase12_provenance import canonical_index, title_key
from .phase9_data import file_digest, normalize, shingles


def coqa_title(filename):
    value=filename.removesuffix('.txt')
    repeated=re.fullmatch(r'(.+)\1_[0-9a-f]{32,}',value)
    return repeated[1] if repeated else value


def extend(base, canonical, quac, coqa, squad=None, coqa_labels=None):
    excluded=set(base['excluded_articles']);spans=set(base['prior_full_shingles']);questions=set(base.get('additional_prior_questions',[]));reports={}
    def identity(title):
        value=canonical.get(title_key(title));return 'enwiki:'+str(value['pageid']) if value else None
    for label,root in (squad or {}).items():
        titles={row['title'] for row in root['data']};mapped={identity(t) for t in titles if identity(t)};excluded.update(mapped)
        reports[label]={'published_unique_wikipedia_titles':len(titles),'resolved_unique_articles':len(mapped),
                        'unresolved_titles':sum(identity(t) is None for t in titles),
                        'scope':'Complete published SQuAD article-title exclusion; existing question/text exclusions retained'}
    for label,root in [('quac_validation',quac),*[(coqa_labels[i] if coqa_labels else f'coqa_validation_{i}',v) for i,v in enumerate(coqa)]]:
        titles=set();texts=[];qs=[]
        if label.startswith('quac'):
            for article in root['data']:
                titles.add(article['title']);texts.append(article.get('background',''))
                for paragraph in article['paragraphs']:
                    texts.append(paragraph['context']);qs.extend(q['question'] for q in paragraph['qas'])
        else:
            for row in root['data']:
                if row['source']=='wikipedia':titles.add(coqa_title(row['filename']))
                texts.append(row['story'])
                if isinstance(row.get('dialect_story'),str):texts.append(row['dialect_story'])
                qs.extend(q['input_text'] for q in row['questions'])
        mapped={identity(t) for t in titles if identity(t)};excluded.update(mapped)
        for text in texts:spans.update(shingles(text))
        questions.update(normalize(q) for q in qs)
        reports[label]={'published_unique_wikipedia_titles':len(titles),'resolved_unique_articles':len(mapped),
                        'unresolved_titles':sum(identity(t) is None for t in titles),'contexts':len(texts),'questions':len(qs),
                        'scope':('Additional local variant: conservative exclusion only, not new benchmark ground truth' if 'variant' in label else 'Whole published validation release excluded conservatively, not a claim that every item was evaluated historically')}
    return {**base,'excluded_articles':sorted(excluded),'prior_full_shingles':sorted(spans),'additional_prior_questions':sorted(questions)},reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','quac','output','receipt'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--squad-train',type=Path);p.add_argument('--squad-dev',type=Path);p.add_argument('--overlap-report',type=Path);p.add_argument('--candidate-fixture-sha256');p.add_argument('--canonical',type=Path,action='append',required=True);p.add_argument('--coqa',type=Path,action='append',required=True);a=p.parse_args()
    canonical={}
    for path in a.canonical:canonical.update(json.loads(path.read_text()))
    squad={key:json.loads(path.read_text()) for key,path in [('squad_train',a.squad_train),('squad_dev',a.squad_dev)] if path is not None}
    official_coqa='dfa367a9733ce53222918d0231d9b3bedc2b8ee831a2845f62dfc70701f2540a'
    if file_digest(a.quac)!='09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378':raise ValueError('unverified QuAC release')
    coqa_labels=['coqa_official_validation' if file_digest(path)==official_coqa else f'coqa_additional_local_variant_{i}' for i,path in enumerate(a.coqa)]
    if 'coqa_official_validation' not in coqa_labels:raise ValueError('pinned official CoQA source required')
    base=json.loads(a.input.read_text());value,report=extend(base,canonical_index(canonical),json.loads(a.quac.read_text()),[json.loads(path.read_text()) for path in a.coqa],squad,coqa_labels)
    integrity=None
    if a.overlap_report:
        overlap=json.loads(a.overlap_report.read_text())
        if not a.candidate_fixture_sha256 or overlap['fixture_sha256']!=a.candidate_fixture_sha256:raise ValueError('overlap report/candidate mismatch')
        removed={article for record in overlap['widths'].values() for ids in record['matched_articles_by_split'].values() for article in ids}
        value['excluded_articles']=sorted(set(value['excluded_articles'])|removed)
        integrity={'overlap_report_sha256':file_digest(a.overlap_report),'candidate_fixture_sha256':a.candidate_fixture_sha256,
                   'conservative_token_window_articles_excluded':len(removed),'selection_used_model_scores':False}

    with a.output.open('x') as f:json.dump(value,f,separators=(',',':'))
    receipt={'prior_sources':report,'base_provenance_sha256':file_digest(a.input),'final_provenance_sha256':file_digest(a.output),
             'excluded_articles_before':len(base['excluded_articles']),'excluded_articles_after':len(value['excluded_articles']),
             'full_text_shingles':len(value['prior_full_shingles']),'additional_prior_questions':len(value['additional_prior_questions']),
             'historical_source_input_sha256':{'quac':file_digest(a.quac),**{f'coqa_{i}':file_digest(path) for i,path in enumerate(a.coqa)}},
             'squad_release_sha256':{key:file_digest(path) for key,path in [('train',a.squad_train),('dev',a.squad_dev)] if path is not None},
             'canonical_mapping_sha256':[file_digest(path) for path in a.canonical],
             'literal_token_integrity_exclusion':integrity,'selection_used_model_outcomes':False,'scope':'Public release identity/full-text exclusion supplement; no raw historical private archive transfer'}
    a.receipt.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
