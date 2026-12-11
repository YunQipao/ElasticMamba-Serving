"""Add a separate reference-answer history without changing primary QA cases."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from .phase9_data import contains, digest, encode
from .phase9_eval import read_fixture


def augment(value,tok):
    counts=Counter()
    for split,rows in value['eval'].items():
        for row in rows:
            history=row['histories']['correct']
            positions=list(range(16,max(17,len(history)-8),8))
            positions.sort(key=lambda k:digest('p12-reference:'+row['id']+str(k)))
            for k in positions:
                cue=tok.decode(history[k-8:k]).strip()
                answer=tok.decode(history[k:k+4]).strip()
                utterance='\nQuestion: Quote the next words after "'+cue+'".\nAnswer: '+answer
                if not any(contains(utterance,alias) for alias in row['aliases']):
                    row['histories']['reference_history']=history+encode(tok,utterance)
                    counts[split]+=1
                    break
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('input','output','receipt','tokenizer'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();value=read_fixture(a.input);counts=augment(value,Tokenizer.from_file(str(a.tokenizer)))
    with a.output.open('xb') as f:f.write(gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0))
    a.receipt.write_text(json.dumps({'original_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),
                                    'augmented_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),
                                    'secondary_reference_history_counts':counts,
                                    'primary_ids_choices_correct_histories_unchanged':True},indent=2)+'\n')


if __name__=='__main__':main()
