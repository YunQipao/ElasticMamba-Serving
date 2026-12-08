"""CPU audit of literal evaluation window overlap across research phases."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .phase4_data import SEEDS, new_documents
from .pilot_data import book_tokens, tokenizer_from


def historical_tokens(tok,path):
    text=path.read_text(encoding="utf-8-sig",errors="replace")
    starts=list(re.finditer(r"(?m)^\*\*\* START OF [^\n]+\*\*\*.*$",text))
    end=re.search(r"(?m)^\*\*\* END OF [^\n]+\*\*\*.*$",text)
    body=re.sub(r"\s+"," ",text[starts[-1].end():end.start()]).strip()
    return tok.encode(body,add_special_tokens=False).ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer","books","bank","prior-books","phase1-books","phase2-index"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--phase4-role-books",type=int,nargs="+",required=True)
    p.add_argument("--role", choices=("confirmation", "million_confirmation"), default="confirmation")
    p.add_argument("--previous-bank", type=Path)
    p.add_argument("--previous-books", type=Path)
    a=p.parse_args()
    tok=tokenizer_from(a.tokenizer)
    ids=json.loads(a.bank.read_text())["books"]
    rows,_=new_documents(tok,a.books,ids,SEEDS[a.role])
    width=32
    seen=defaultdict(set)

    def shingles(seq):
        return (tuple(seq[i:i+width]) for i in range(len(seq)-width+1))

    for name, item in rows:
        for key in shingles(item.tolist()):
            seen[key].add(name)

    def matches(sequences):
        out={}
        for source,seq in sequences:
            hit={v for key in shingles(seq) for v in seen.get(key,())}
            if hit:
                out[str(source)]=sorted(hit)
        return out

    def text(book_id):
        return historical_tokens(tok,a.prior_books/f"{book_id}.txt")

    prior=[]
    for row in json.loads(a.phase2_index.read_text())["documents"]:
        start=row["offset"]
        prior.append((row["id"],text(row["id"])[start:start+512]))
    audit={role:matches((key,value.tolist()) for key,value in
            book_tokens(a.phase1_books,tok,role)[0].items()) for role in ("calibration","discovery","train")}
    record={"confirmation_documents":len(rows),"literal_token_length":width,
        "phase1_book_roles":audit, "phase2_confirmed_windows":matches(prior),
        "phase4_calibration_discovery_books":matches((i,text(i)) for i in a.phase4_role_books),
        "within_confirmation":sorted({tuple(sorted(v)) for v in seen.values() if len(v)>1})}
    if a.previous_bank:
        previous_ids = json.loads(a.previous_bank.read_text())["books"]
        previous, _ = new_documents(tok, a.previous_books, previous_ids, SEEDS["confirmation"])
        record["previous_confirmation"] = matches((book, row.tolist()) for book, row in previous)
    print(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
