"""Audit 32-token document overlap without exporting text.

Arguments: State Debt root, Phase 5 books, prior corpus, second Phase 4 books,
Phase 2 index and optional book plan. Run from the repository root.
"""
import json
import re
import sys
from pathlib import Path
from tokenizers import Tokenizer
from elasticmamba.phase5_evaluation import documents
from elasticmamba.pilot_data import book_tokens


def main():
    root=Path(sys.argv[1]); books=Path(sys.argv[2]); old=Path(sys.argv[3])
    tok=Tokenizer.from_file(str(root/'assets/models/gpt-neox-20b/tokenizer.json'))
    plan=Path(sys.argv[6]) if len(sys.argv)>6 else Path('research/phase5/book-plan.json')
    roles={k:documents(tok,books,plan,k)[0] for k in ('calibration','discovery','confirmation')}
    train,_=book_tokens(books,tok,'train')
    sources={**roles,"training":[(str(key),x) for key,x in train.items()]}
    paths=[old,old/'diverse',Path(sys.argv[4])]
    history=[]
    for file in (Path('research/phase4/confirmation-books.json'),Path('research/phase4/budget-confirmation-books.json'),Path(sys.argv[5])):
        data=json.loads(file.read_text())
        ids=data.get('books') or [row['id'] for row in data['documents']]
        for key in ids:
            for folder in paths:
                f=folder/f'{key}.txt'
                if not f.is_file(): continue
                text=f.read_text(encoding='utf-8-sig',errors='replace').replace('\r\n','\n')
                markers=list(re.finditer(r'(?m)^\*\*\* START OF [^\n]+\*\*\*.*$',text))
                last=re.search(r'(?m)^\*\*\* END OF [^\n]+\*\*\*.*$',text)
                if markers and last and last.start()>markers[-1].end():
                    content=re.sub(r'\s+',' ',text[markers[-1].end():last.start()]).strip()
                    history.append((str(key),tok.encode(content,add_special_tokens=False).ids))
                break
    sources['historical_roles_found']=history
    width=32
    def shingles(tokens):
        return (tuple(tokens[i:i+width]) for i in range(len(tokens)-width+1))
    heldout={}
    for name,arr in roles['confirmation']:
        for key in shingles(arr.tolist()):
            heldout.setdefault(key,set()).add(name)
    checks={}
    for role,rows in sources.items():
        if role=='confirmation': continue
        matches={}
        for name,array in rows:
            values=array.tolist() if hasattr(array,'tolist') else array
            result={x for key in shingles(values) for x in heldout.get(key,())}
            if result: matches[name]=sorted(result)
        checks[role]={"documents_reviewed":len(rows),"matched_windows":matches}
    row={"heldout_documents":len(roles['confirmation']),"historical_window_scope":"full public books found locally",
         "contiguous_tokens":width,"checks":checks,"within_test_collisions":sum(len(x)>1 for x in heldout.values())}
    print(json.dumps(row,indent=2))


if __name__=="__main__":
    main()
