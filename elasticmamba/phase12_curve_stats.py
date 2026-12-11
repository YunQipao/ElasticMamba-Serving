"""Aggregate fixed development curves and qualified wall-budget prefixes."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def summarize(path):
    if not path.is_file():return {'status':'UNTESTED'}
    result={}
    for name,arm in json.loads(path.read_text()).items():
        rows=arm['scores']
        if len(rows)!=len({r['cluster'] for r in rows}) or len(rows)!=32:raise ValueError('not32 independent fixed development articles')
        groups=defaultdict(list)
        for r in rows:groups[r['source']].append(r)
        def means(rows):
            return {'articles':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ('qa_correct','qa_nll','continuation_nll','cue_reconstruction_nll')}}
        result[name]={'layout':arm['layout'],'checkpoint_sha256':arm['checkpoint_sha256'],'fixture_sha256':arm['fixture_sha256'],'basis_sha256':arm['basis_sha256'],'order_sha256':arm['order_sha256'],'overall':means(rows),'sources':{d:means(v) for d,v in sorted(groups.items())}}
    return {'models':result,'scope':'Fixed32 development articles,16/source, repeated across models;5-token continuation/8-token unique-cue reconstruction. No blind endpoint selection, no independent sample-size multiplication, no inference of exact GPU-compute matching from wall-prefix curves.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--curves',type=Path,required=True);p.add_argument('--prefixes',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out={'ghost2_replay':summarize(a.curves),'spectral_wall_prefix':summarize(a.prefixes)}
    a.output.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
