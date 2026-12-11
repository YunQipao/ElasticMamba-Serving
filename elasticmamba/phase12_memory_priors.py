"""Question-agnostic CPU controls for the frozen random-record recall test."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from .phase12_functions import DOMAINS,memory_tasks


def summarize(tok,seed=12047,count=384):
    groups=defaultdict(list)
    for row in memory_tasks(tok,seed,count):
        text=tok.decode(row['history'],skip_special_tokens=False)
        values=DOMAINS[row['domain']][1]
        found=[]
        for label,value in enumerate(values):
            for match in re.finditer(r'(?<!\w)'+re.escape(value)+r'(?!\w)',text):found.append((match.start(),label))
        found.sort()
        if len(found)!=row['load']:raise ValueError('fact-value extraction count mismatch')
        counts=Counter(label for _,label in found);maximum=max(counts.values());ties=[k for k,v in counts.items() if v==maximum]
        groups[row['domain']+':'+row['condition']].append({'first':float(found[0][1]==row['gold']),'last':float(found[-1][1]==row['gold']),
               'majority_uniform_tie_expectation':float(row['gold'] in ties)/len(ties),'fact_load':row['load']})
    return {'seed':seed,'families':count,'endpoints':{k:{'n':len(v),**{m:float(np.mean([r[m] for r in v])) for m in ('first','last','majority_uniform_tie_expectation')}} for k,v in sorted(groups.items())},
            'scope':'Question-agnostic baselines computed from history only; expected uniform random tie resolution. Gold used only for evaluation. Same families repeated at near/far, not independent units. They do not alter frozen 25%-chance, quality or statistical gates.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.write_text(json.dumps(summarize(Tokenizer.from_file(str(a.tokenizer))),indent=2)+'\n')


if __name__=='__main__':main()
