"""Task scoring for the Phase 5 reference experiments."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .phase4_data import new_documents
from .phase5_data import ROLES


def emit(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False)+"\n")
    temp.replace(path)


def documents(tok, books, plan, role):
    plan = json.loads(Path(plan).read_text())
    ids = plan[role]
    if role == "confirmation":
        ids.extend(plan["confirmation_reserve"])
    docs, ledger = [], []
    for book in ids:
        try:
            rows, metadata = new_documents(tok, books, [book], ROLES[role]+book, length=128)
        except (ValueError, FileNotFoundError):
            continue
        docs.extend(rows)
        ledger.extend(metadata)
        if role == "confirmation" and len(docs) == 24:
            break
    if len(docs) < (24 if role=="confirmation" else len(ids)):
        raise ValueError(f"insufficient {role} texts: {len(docs)}")
    return docs, ledger


@torch.inference_mode()
def score(model, docs, examples, device, *, bases=None, batch=8):
    out = {"language": [], "memory": [], "second_query": []}
    for start in range(0,len(docs),4):
        rows=docs[start:start+4]
        ids=torch.stack([tokens for _,tokens in rows]).to(device)
        ce=F.cross_entropy(model(ids,bases=bases)[:,:-1].transpose(1,2),ids[:,1:],reduction="none")
        out["language"].extend({"id":key,"sum_nll":nll,"tokens":ids.size(1)-1}
                               for (key,_),nll in zip(rows,ce.sum(1).tolist()))
    ordered=sorted(examples,key=lambda r:len(r.ids))
    for start in range(0,len(ordered),batch):
        rows=ordered[start:start+batch]
        ids=torch.nn.utils.rnn.pad_sequence([r.ids for r in rows],batch_first=True)
        ids=F.pad(ids,(0,(-ids.size(1))%64)).to(device)
        choices=torch.tensor([r.options for r in rows],device=device)
        positions=torch.tensor([r.ends for r in rows],device=device)
        result=model(ids,bases=bases,positions=positions,choices=choices)
        for query,key in enumerate(("memory","second_query")[:positions.size(1)]):
            labels=torch.tensor([r.targets[query] for r in rows],device=device)
            scores=result[:,query]
            losses=F.cross_entropy(scores,labels,reduction="none").tolist()
            out[key].extend({"id":r.key,"correct":int(r.targets[query])==int(top),
                             "nll":loss,"prompt_tokens":r.ends[query]+1,"facts":r.count}
                            for r,loss,top in zip(rows,losses,scores.argmax(1).tolist()))
    return out
