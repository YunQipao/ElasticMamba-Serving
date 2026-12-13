"""Phase12 article compiler plus a prospective literal-token source preflight."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
from . import phase12_benchmark as inherited
from .phase9_eval import read_fixture
from .phase9_data import file_digest


def build(args):
    blocked=set();prior_articles=set()
    for path in args.token_previous:
        fixture=read_fixture(path)
        for rows in fixture['eval'].values():
            for row in rows:
                prior_articles.add(row['cluster']);ids=row['histories']['correct']
                blocked.update(tuple(ids[i:i+16]) for i in range(len(ids)-15))
    original=inherited.data.one_document;rejected={'candidate_documents':0}
    def checked(*values,**keywords):
        doc=original(*values,**keywords)
        if doc is not None and any(tuple(doc.history[i:i+16]) in blocked for i in range(len(doc.history)-15)):
            rejected['candidate_documents']+=1;return None
        return doc
    inherited.data.one_document=checked
    try:inherited.build(args)
    finally:inherited.data.one_document=original
    x=json.loads(args.receipt.read_text());x['token_preflight']={'previous_sha256':[file_digest(p) for p in args.token_previous],'literal_length':16,'excluded_candidate_documents':rejected['candidate_documents'],'uses_model_scores':False}
    fixture=read_fixture(args.output);rows=[r for values in fixture['eval'].values() for r in values]
    assert not prior_articles&{r['cluster'] for r in rows}
    assert not any(tuple(r['histories']['correct'][i:i+16]) in blocked for r in rows for i in range(len(r['histories']['correct'])-15))
    x['token_preflight']['final_overlap_articles']=0
    args.receipt.write_text(json.dumps(x,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tokenizer','provenance','nq','trivia','output','receipt'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--previous',type=Path,action='append',required=True);p.add_argument('--token-previous',type=Path,action='append',required=True)
    p.add_argument('--length',type=int,default=512);p.add_argument('--count',type=int,default=128);p.add_argument('--dev-count',type=int,default=32)
    build(p.parse_args())

if __name__=='__main__':main()
