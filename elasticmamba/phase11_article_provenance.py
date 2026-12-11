"""Reconstruct canonical NQ article identity from pinned public metadata; no model selection."""
from pathlib import Path
import json,gzip,hashlib,unicodedata,html,re,collections,urllib.parse,string
import argparse
parser=argparse.ArgumentParser(description="Metadata-only post-hoc article identity audit. Outputs private hashed case maps separately from the aggregate receipt.")
parser.add_argument('--original-metadata',type=Path,required=True)
parser.add_argument('--mrqa-nq',type=Path,required=True)
parser.add_argument('--historical-fixture',type=Path,action='append',required=True)
parser.add_argument('--historical-quality',type=Path,required=True)
parser.add_argument('--training-fixture',type=Path,required=True)
parser.add_argument('--squad-title-receipt',type=Path,required=True)
parser.add_argument('--primary-fixture',type=Path,required=True)
parser.add_argument('--secondary-fixture',type=Path,required=True)
parser.add_argument('--private-output',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
args.private_output.mkdir(parents=True,exist_ok=True)
normq=lambda q:re.sub(r'[^\w]+','',unicodedata.normalize('NFKC',html.unescape(q)).casefold())
def article(r):
 u=urllib.parse.urlparse(r['url']);q=urllib.parse.parse_qs(u.query)
 title=q.get('title',[''])[0] or urllib.parse.unquote(u.path.partition('/wiki/')[2]) or r['title']
 return (u.hostname or 'en.wikipedia.org').lower().removeprefix('www.')+'\n'+unicodedata.normalize('NFC',html.unescape(title).replace('_',' ').strip())
index=collections.defaultdict(set)
for r in json.load(open(args.original_metadata)):index[normq(r['question'])].add(article(r))
ids={}
with gzip.open(args.mrqa_nq,'rt') as f:
 next(f)
 for line in f:
  for q in json.loads(line)['qas']:
   k=hashlib.sha256(('naturalquestions\n'+q['qid']).encode()).hexdigest();matches=index.get(normq(q['question']),set())
   if len(matches)==1:ids[k]=next(iter(matches))
old={};prior=[]
for name in args.historical_fixture:
 with gzip.open(name,'rt') as f:d=json.load(f)
 prior.extend(r for rows in d['eval'].values() for r in rows if r['source']=='naturalquestions')
p=args.historical_quality;d=json.loads(p.read_text())
prior.extend(r for r in d['scores']['scores']['blind'] if r['source']=='naturalquestions')
old_articles={ids[r['id']] for r in prior if r['id'] in ids}
with gzip.open(args.training_fixture,'rt') as f:fixture=json.load(f)
clusters={r['cluster'] for r in fixture['train']['squad']}
normalize=lambda t:' '.join(re.sub(r'\b(a|an|the)\b',' ',t.casefold().translate(str.maketrans('','',string.punctuation))).split())
squad_payload=json.load(open(args.squad_title_receipt))
squad_titles=squad_payload.get('titles') or [row['title'] for row in squad_payload['data']]
train_titles=[t for t in squad_titles if hashlib.sha256(('squad\n'+normalize(t)).encode()).hexdigest() in clusters]
train_articles={'en.wikipedia.org\n'+unicodedata.normalize('NFC',html.unescape(urllib.parse.unquote(t)).replace('_',' ').strip()) for t in train_titles}
print('prior',len(prior),'mapped',sum(r['id'] in ids for r in prior),'articles',len(old_articles),'training_squad_clusters',len(clusters),'matched_titles',len(train_titles))
report={'prior_nq_cases':len(prior),'prior_nq_mapped_cases':sum(r['id'] in ids for r in prior),'prior_nq_unique_articles':len(old_articles),'training_squad_clusters':len(clusters),'matched_squad_titles':len(train_titles),'cohorts':{}}
for label,path in [('primary',args.primary_fixture),('secondary',args.secondary_fixture)]:
 with gzip.open(path,'rt') as f:allrows=json.load(f)['eval']['blind']
 rows=[r for r in allrows if r['source']=='naturalquestions'];mapping={r['id']:ids[r['id']] for r in rows if r['id'] in ids}
 a=set(mapping.values());new={key:value for key,value in mapping.items() if value not in old_articles|train_articles}
 counts={'cases':len(rows),'mapped_cases':len(mapping),'unique_articles':len(a),'prior_evaluation_article_overlap':len(a&old_articles),'explicit_squad_training_title_overlap':len(a&train_articles),'articles_excluding_both':len(set(new.values())),'cases_excluding_both':len(new)}
 print(label,counts);report['cohorts'][label]=counts
 (args.private_output/(label+'-article-map.json')).write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in mapping.items()}))
 (args.private_output/(label+'-newarticle-ids.json')).write_text(json.dumps(list(new)))
report['scope']='Post-hoc source metadata audit only; no samples, scores or frozen gates altered. Canonical Wikipedia URL/title joins are not redirect resolution or pretraining contamination guarantees.'
args.output.write_text(json.dumps(report,indent=2)+'\n')
