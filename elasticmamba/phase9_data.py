"""Compile private, span-verified Phase 9 fixtures from pinned public QA releases."""
import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import string

from tokenizers import Tokenizer


SOURCE_INFO = {
    "squad_train": ("squad", "train", "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
                    "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"),
    "squad_validation": ("squad", "validation", "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
                         "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
    "newsqa_train": ("newsqa", "train", "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/train/NewsQA.jsonl.gz",
                     "f1ccbf2d259ce1094aacde21a53592894248e5778814205dac94f0b086dbe968"),
    "newsqa_validation": ("newsqa", "validation", "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/NewsQA.jsonl.gz",
                          "66bfb10cab2029bbc7d1afaece20c35fac341b1c179d15b70fde22a207f096ae"),
    "naturalquestions_blind": ("naturalquestions", "blind", "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/NaturalQuestionsShort.jsonl.gz",
                               "2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530"),
    "triviaqa_blind": ("triviaqa", "blind", "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/TriviaQA-web.jsonl.gz",
                      "faf8add436de5a5fa81071a4e7190850d7e9a20acc811439e8a127ba8ec25640"),
}
PROMPT = "Passage: "
MAX_HISTORY = 208
TRAIN_ANSWER_TOKENS = 5
EVAL_ANSWER_TOKENS = 8
TAIL_TOKENS = 5
QUESTION_TOKENS = 32
EVAL_DISTANCE_TOKENS = 42
ARTICLE = re.compile(r"\b(a|an|the)\b", re.I)
PUNCTUATION = str.maketrans("", "", string.punctuation)
MARKERS = re.compile(r"\[(?:TLE|DOC|PAR)\]")
WORDS = re.compile(r"\w+", re.UNICODE)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def normalize(text):
    return " ".join(ARTICLE.sub(" ", text.casefold().translate(PUNCTUATION)).split())


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def passage_pattern(value):
    return r"(?<!\w)" + re.escape(value) + r"(?!\w)"


def contains(text, value):
    return bool(re.search(passage_pattern(value), text, re.IGNORECASE))


def signature(text):
    return WORDS.findall(text.casefold())


def shingles(text):
    words = signature(text)
    return {" ".join(words[i:i+16]) for i in range(len(words)-15)}


def clean_body(text):
    return MARKERS.sub("\n", text).strip()


def source_rows(path, source):
    if source == "squad":
        with path.open() as f:
            dataset = json.load(f)
        for article in dataset["data"]:
            for para in article["paragraphs"]:
                questions = [(q["id"], q["question"], [x["text"] for x in q["answers"]]) for q in para["qas"]]
                yield para["context"], article["title"], questions
        return
    with gzip.open(path, "rt") as f:
        header = json.loads(next(f))["header"]
        expected = {"newsqa":"NewsQA", "naturalquestions":"NaturalQuestionsShort", "triviaqa":"TriviaQA-web"}
        if header["dataset"] != expected[source]:
            raise ValueError("MRQA dataset header differs from the configured source")
        for line in f:
            row = json.loads(line)
            question_rows = row["qas"]
            if not question_rows:
                continue
            if source == "newsqa":
                label = question_rows[0]["id"].split("#", 1)[0]
            elif source == "triviaqa" and "--" in row.get("id",""):
                label = row["id"].split("--", 1)[1]
            else:
                label = " ".join(signature(row["context"])[:24])
            questions = []
            for q in question_rows:
                raw_aliases = [item["text"] for item in q["detected_answers"]] + q["answers"]
                questions.append((q["qid"],q["question"],raw_aliases))
            yield row["context"],label,questions


@dataclass
class Question:
    id: str
    rendered: str
    suffix: list
    gold: str
    target: list
    aliases: list


@dataclass
class Document:
    id: str
    cluster: str
    source: str
    text: str
    history: list
    continuation: list
    questions: list


def one_document(tok, source, body, label, qas, *, train):
    clean = clean_body(body)
    whole = tok.encode(PROMPT+clean, add_special_tokens=False)
    n = min(len(whole.ids)-TAIL_TOKENS, MAX_HISTORY)
    if n < 65:
        return None
    # Fix the input window before checking answer availability.
    visible_end = whole.offsets[n-1][1] - len(PROMPT)
    visible = clean[:visible_end]
    limit = TRAIN_ANSWER_TOKENS if train else EVAL_ANSWER_TOKENS
    l = []
    for qid, question, raw_aliases in qas:
        q = " ".join(question.split())
        suffix = encode(tok,f"\nQuestion: {q}\nAnswer:")
        if not 6 <= len(suffix) <= QUESTION_TOKENS:
            continue
        # Keep the original accepted names rather than synthesized first tokens.
        aliases = list(dict.fromkeys(" ".join(str(a).split()) for a in raw_aliases))
        aliases = [a for a in aliases if 1 <= len(a) <= 140 and normalize(a) and
                   re.search(r"[A-Za-z0-9]", a)]
        if any(contains(q,a) for a in aliases):
            continue
        targets = ((a,encode(tok," "+a)) for a in aliases if contains(visible,a))
        acceptable = [(a,t) for a,t in targets if 1 <= len(t) <= limit]
        if not acceptable:
            continue
        # Primary answer determined by release order, not by model score or count.
        answer, target = acceptable[0]
        l.append(Question(digest(source+"\n"+str(qid)),q,suffix,answer,target,aliases))
    if not l:
        return None
    cluster = digest(source+"\n"+normalize(label))
    key = digest(source+"\n"+visible)
    return Document(key,cluster,source,visible,whole.ids[:n],whole.ids[n:n+TAIL_TOKENS],l)


def catalog(tok, path, source, *, train):
    return [d for body, label, qas in source_rows(path,source)
            if (d := one_document(tok,source,body,label,qas,train=train)) is not None]


def choose(documents, wanted, seen_shingles, seen_questions, seen_clusters, *, train):
    # Mix target lengths within sources without consulting model predictions.
    ordered = sorted(documents,key=lambda d:d.id)
    caps = Counter()
    local_questions = set()
    local_spans = set()
    chosen = []
    requested = (wanted//2, wanted-wanted//2) if train else (0,wanted)
    for target_type, goal in enumerate(requested):
        count = 0
        for d in ordered:
            if count == goal:
                break
            if d.cluster in seen_clusters or caps[d.cluster] >= (3 if train else 1):
                continue
            overlap = shingles(d.text)
            if overlap.intersection(seen_shingles) or overlap.intersection(local_spans):
                continue
            def usable(q):
                bucket = 0 if len(q.target) == 1 else 1
                name = normalize(q.rendered)
                return (not train or bucket == target_type) and name not in seen_questions and name not in local_questions
            valid = [q for q in d.questions if usable(q)]
            if not valid:
                continue
            q = sorted(valid,key=lambda q:q.id)[0]
            chosen.append((d,q))
            count += 1
            caps[d.cluster] += 1
            local_spans.update(overlap)
            local_questions.add(normalize(q.rendered))
        if count < goal:
            kind = "single-token" if target_type==0 else "multi-token" if train else "all"
            raise ValueError(f"Requested {goal} {kind} families, found {count}")
    seen_shingles.update(local_spans)
    seen_questions.update(local_questions)
    seen_clusters.update(caps)
    return chosen


def futures(tok, d, question):
    index = len(d.history)//3
    cue = tok.decode(d.history[index-8:index], skip_special_tokens=False).strip()
    rec_suffix = encode(tok, f'\nQuote the next words after "{cue}":')
    if len(rec_suffix)>QUESTION_TOKENS:
        raise RuntimeError("reconstruction prompt exceeds the training sequence contract")
    return {"id":d.id,"cluster":d.cluster,"source":d.source,"history":d.history,
            "futures":{
                "qa":{"suffix":question.suffix,"target":question.target},
                "continuation":{"suffix":[],"target":d.continuation},
                "reconstruction":{"suffix":rec_suffix,"target":d.history[index:index+TAIL_TOKENS]}}}


def candidates(d,q,pool):
    gold = normalize(q.gold)
    aliases = {normalize(a) for a in q.aliases}
    seen = {q.target[0]}
    other = []
    for rival in pool:
        tag = normalize(rival.gold)
        if tag == gold or tag in aliases or rival.target[0] in seen:
            continue
        if contains(q.rendered,rival.gold):
            continue
        other.append(rival)
        seen.add(rival.target[0])
        if len(other)==3:
            break
    if len(other)!=3:
        raise ValueError("candidate distractor pool exhausted")
    # Selection of gold location is predetermined by the question hash.
    order = sorted([q,*other],key=lambda row:digest(d.id+q.id+row.id))
    return [r.gold for r in order],[r.target for r in order],order.index(q)


def replacement(tok,d,q,alternative):
    mentions = sorted((a for a in q.aliases if contains(d.text,a)),key=len,reverse=True)
    if not mentions:
        raise ValueError("No correct alias in the fixed observed passage")
    pattern = "|".join(passage_pattern(a) for a in mentions)
    changed, n = re.subn(pattern,lambda _:alternative,d.text,flags=re.IGNORECASE)
    if n==0 or any(contains(changed,a) for a in mentions):
        return None
    altered = encode(tok,PROMPT+changed)
    if len(altered) > len(d.history)+16:
        return None
    return altered


def evaluation(tok, selected):
    result = []
    distractor = encode(tok,"\nThe note ends here. The reader now checks a separate item in the archive. " * 4)[:EVAL_DISTANCE_TOKENS]
    blank_token, *_ = encode(tok," ")
    for d,q in selected:
        others = [(b,r) for b,r in selected if b.cluster!=d.cluster]
        # Prefer length-matched candidate strings from the same source.
        ranked = sorted((r for _,r in others),
                        key=lambda r:(abs(len(r.target)-len(q.target)),digest("choice"+q.id+r.id)))
        labels, targets, gold = candidates(d,q,[*[r for r in d.questions if r != q],*ranked])
        histories = {"correct":d.history,"none":[],
                     "far":d.history+distractor}
        # Same physical token length, different document, no accepted answer.
        eligible = [b for b,_ in others if not any(contains(b.text,a) for a in q.aliases)]
        if not eligible:
            raise ValueError("No independent unrelated passage")
        wrong = min(eligible,key=lambda x:(abs(len(x.history)-len(d.history)),digest(q.id+x.id)))
        histories["unrelated"] = wrong.history[:len(d.history)] + [blank_token]*max(0,len(d.history)-len(wrong.history))
        counterfactual_target = None
        for rival in range(4):
            if rival==gold or contains(d.text,labels[rival]):
                continue
            altered = replacement(tok,d,q,labels[rival])
            if altered is not None:
                histories["counterfactual"] = altered
                counterfactual_target = rival
                break
        # A second genuinely different question, when supplied by the same article.
        previous = next((p for p in d.questions if p.id!=q.id and p.target[0]!=q.target[0] and
                         normalize(p.gold) not in {normalize(a) for a in q.aliases}),None)
        if previous:
            histories["second_query"] = d.history+previous.suffix+previous.target
        result.append({"id":q.id,"cluster":d.cluster,"family":d.id,"source":d.source,
                       "histories":histories,"suffix":q.suffix,"choices":targets,"gold":gold,
                       "counterfactual_gold":counterfactual_target,"aliases":q.aliases,
                       "continuation":d.continuation})
    return result


def compile_fixture(args):
    tok = Tokenizer.from_file(str(args.tokenizer))
    paths = {k:getattr(args,k) for k in SOURCE_INFO}
    ledger = {}
    for key,path in paths.items():
        source,split,url,expected = SOURCE_INFO[key]
        actual = file_digest(path)
        if actual != expected:
            raise ValueError(f"Unexpected release SHA256 for {key}")
        ledger[key] = {"source":source,"split":split,"public_release":url,"sha256":actual}
    split_data = {"train": {}, "eval":{"validation": [], "blind": []}}
    seen_shingles, seen_questions, seen_clusters = set(),set(),set()
    for key,path in paths.items():
        source,split,*_ = SOURCE_INFO[key]
        training = split=="train"
        n = {"train":args.train_families,"validation":args.validation_families,"blind":args.blind_families}[split]
        documents = catalog(tok,path,source,train=training)
        try:
            chosen = choose(documents,n,seen_shingles,seen_questions,seen_clusters,train=training)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        ledger[key].update({"eligible_documents":len(documents),"selected":len(chosen),
                            "document_clusters":len({d.cluster for d,_ in chosen}),
                            "answer_tokens":dict(Counter(len(q.target) for _,q in chosen)),
                            "history_tokens":sum(len(d.history) for d,_ in chosen)})
        if training:
            split_data["train"][source] = [futures(tok,d,q) for d,q in chosen]
        else:
            cases=evaluation(tok,chosen)
            split_data["eval"][split].extend(cases)
            ledger[key]["conditions"] = dict(Counter(k for r in cases for k in r["histories"]))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    os.umask(0o077)
    if args.output.suffix==".gz":
        with args.output.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as packed:
            with io.TextIOWrapper(packed,encoding="utf8") as f:
                json.dump(split_data,f,separators=(",",":"),ensure_ascii=False)
    else:
        with args.output.open("w") as f:
            json.dump(split_data,f,separators=(",",":"),ensure_ascii=False)
    receipt = {"sources":ledger,"tokenizer_sha256":file_digest(args.tokenizer),
               "fixture_sha256":file_digest(args.output),"max_history":MAX_HISTORY,
               "train_max_answer_tokens":TRAIN_ANSWER_TOKENS,"test_max_answer_tokens":EVAL_ANSWER_TOKENS,
               "lexical_dedup":"document groups, normalized question and exact 16-word observed-prefix shingles"}
    args.receipt.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer","output","receipt",*SOURCE_INFO):
        p.add_argument("--"+key.replace("_","-"),type=Path,required=True)
    for name,default in (("train",640),("validation",40),("blind",128)):
        p.add_argument("--"+name+"-families",type=int,default=default)
    compile_fixture(p.parse_args())


if __name__=="__main__":
    main()
