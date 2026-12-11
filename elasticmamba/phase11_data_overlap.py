"""Aggregate-only exact token-window audit against inherited language training."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as source:
        return json.load(source)


def audit(streams, rows, width):
    lookup = defaultdict(set)
    for i, row in enumerate(rows):
        ids = row['histories']['correct']
        for start in range(len(ids)-width+1):
            lookup[tuple(ids[start:start+width])].add(i)
    matched = set()
    for ids in streams:
        for start in range(len(ids)-width+1):
            key = tuple(ids[start:start+width])
            if key in lookup:
                matched.update(lookup[key])
    return {'documents_with_any_exact_token_overlap': len(matched), 'total_documents': len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', type=Path, required=True)
    parser.add_argument('--fixtures', nargs='+', required=True, help='LABEL:PATH')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    streams = read(args.language)['language_train']
    output = {'language_training_streams': len(streams), 'language_training_tokens': sum(map(len, streams)),
              'fixtures': {}, 'scope': 'Literal token windows only; no sample removal, model selection or pretraining-contamination guarantee'}
    for item in args.fixtures:
        label, filename = item.split(':', 1)
        path = Path(filename)
        rows = read(path)['eval']['blind']
        output['fixtures'][label] = {
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'overlap_by_window_tokens': {str(width): audit(streams, rows, width) for width in (16, 32)}}
    args.output.write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    main()
