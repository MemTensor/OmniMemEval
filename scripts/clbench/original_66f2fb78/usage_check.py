"""Summarize gaps in token receipts separately from scoring and from API response status."""
from config import *
from collections import Counter
def receipts(ix):
 counts=Counter();same=Counter();affected=Counter();table=[]
 for k,m,a,i in jobs:
  if i+1 not in ix or k=='icl':continue
  wire=rows(location(k,m,a,i)/'wire.jsonl')
  tasks=set();group=k,m,a
  for n,w in enumerate(wire):
   if w['status']!=200 or w.get('usage'):continue
   key=(w['question'],w['action'])
   counts[group]+=1;tasks.add(w['question'])
   if n+1<len(wire) and key==(wire[n+1]['question'],wire[n+1]['action']):same[group]+=1
  affected[group]+=len(tasks)
 for g in sorted(counts):
  k,m,a=g
  table.append([kinds[k],models[m],arms[a],counts[g],affected[g],same[g]])
 return table

def cap_usage(ix,qq):
 results=[]
 for model in models:
  native={(q['run'],q['position']):q for q in qq if q['model']==model and q['arm']=='native'}
  t=Counter()
  for i in ix:
   for w in rows(location('claude',model,'native',i-1)/'wire.jsonl'):
    if w['status']==200:t[i,w['question']]+=(w.get('n_in') or 0)+(w.get('n_out') or 0)
  assert t.keys()==native.keys()
  for c in (1,0):
   selected=[k for k,q in native.items() if q['cap_seen']==c]
   if not selected:continue
   n=len(selected); tokens=sum(t[k] for k in selected)
   reward=sum(native[k]['points'] for k in selected)/(15*n)
   results.append([models[model], '触发' if c else '未触发',n,tokens/1e6,tokens/sum(t.values()),tokens/1e6/n,reward])
 return results
