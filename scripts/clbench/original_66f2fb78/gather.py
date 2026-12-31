"""Offline verification for 70 freshly measured 40-task runs."""
from config import *
from verify import Verify,render
from collections import Counter,defaultdict
import hashlib,statistics,icl_audit,subprocess,native
def icl(v,m,a,i,final):
 p=location('icl',m,a,i)
 sid=read(p/'space.json')['space_id'] if a=='full' else None
 assert sid not in v.historical
 cfg=read(p/'config.json')
 assert cfg['provider_mode']=='litellm_chat' and cfg['memos']==(REV if a=='full' else None)
 result=icl_audit.verify(p,m,i,a,v.used,v.ex,v.spaces,final)
 if not final:return result
 r,q=result
 if sid:assert v.routes[sid]['/product/add']==40 and v.routes[sid]['/product/search']>=40
 state=read(p/'state.json')['traces']
 first={t['j']:(t['qid'],t['prompt']) for t in reversed(state)}
 assert first==v.refs[i]
 r.update(harness='icl',space=sid,api='/v1/chat/completions',actual=','.join(sorted({t['wire']['model'] for t in state})))
 r['calls']+=r['extra_200']
 for x in q:
  if sid:
   eid=x['episode'];assert eid not in v.episodes
   v.episodes.add(eid)
  x.update(harness='icl',drafts=x.pop('experience_drafts'),shown=x.pop('visible'),id=str(x['id']))
 return r,q
def lineage(p,sid,a,q):
 logs=rows(p/'recall.jsonl');display=rows(p/'search.jsonl');tools=rows(p/'tool-input.jsonl')
 seen=set();msgs=set();conversations=set();sizes=[];latencies=[]
 assert len(logs)==len(display)==len(tools)==40
 for rec,ex,t,u in zip(logs,display,tools,q):
  raw=rec['pm']
  assert ex['index']==rec['j']==u['position']
  assert ex['inject']==render(raw,a)
  assert int(a=='full' and ex['inject']!=render(raw,'noexp'))==u['shown']
  assert ('experiences' in ex['hits'])==(a=='full')
  assert ex['query']==rec['query']
  for cat,items in raw.items():
   for obj in items or []:
    if cat=='messages':assert obj['conversation_id'] in conversations and obj['message_id'] in msgs
    else:assert obj['space_id']==sid
    if cat=='episodes':assert obj['id'] in seen
    for src in obj.get('sources') or []:
     assert src['conversation_id'] in conversations
     if src.get('message_id'):assert src['message_id'] in msgs
  seen.add(u['episode']);conversations.add(t['conversation'])
  msgs.update(x['message_id'] for x in t['messages'])
  sizes.append(len(ex['inject']));latencies.append(ex['seconds'])
  u.update(chars=len(ex['inject']),search_seconds=ex['seconds'])
  for field,n in ex['hits'].items():u['hits_'+field]=n
 ms=rows(p/'memory.jsonl')
 return dict(chars=sum(sizes),search_seconds=sum(latencies),write_seconds=sum(t['seconds'] for t in ms),clipped=sum(x>=12000 for x in sizes),formation_running=sum(x['flush'].get('formation',{}).get('reason')=='FORMATION_RUNNING' for x in ms))
def file_history(p,q):
 audit={x['j']:x for x in rows(p/'native-input.jsonl')}
 assert len(q)==len(audit)==40
 # A successful adapter call may return more than one tool at once.
 limit=Counter(t['j'] for t in rows(p/'tool-cap.jsonl') if t['request']==33)
 ungraded=Counter()
 for e in rows(p/'errors.jsonl'):
  if e['error']=='OperatorRestart':
   w=rows(p/'wire.jsonl')[:e['wire_count']]
   ungraded[e['j']]+=sum((t.get('n_in') or 0)+(t.get('n_out') or 0) for t in w if t['question']==e['j'] and t['status']==200)
   assert max(Counter((t['question'],t['action']) for t in w if t['question']<e['j']).values(),default=0)<=32
 for x in q:
  j=x['position'];sn=read(native.snapfile(p,j));t=audit[j]
  assert t['hash']==sn['before'] and set(t['tools'])=={'Read','Write','Edit'}
  x.update(cap_steps=limit[j],cap_seen=int(limit[j]>0),prelimit_tokens=ungraded[j])
  events=list(sn['tools'].values());ok=lambda n:any(z.get('inside') and z.get('ok') and z.get('name') in n for z in events)
  x.update(prior_files=sn['previous_files'],file_count=len(sn['files']),file_change=int(sn['changed']),read_ok=int(ok(['Read'])),write_ok=int(ok(['Write','Edit'])),first_index=int(t['index_line_present']),other_tools=sum(z.get('ok',False) and not z.get('inside',False) for z in events))
  x['read_calls']=sum(z.get('name')=='Read' for z in events)
  x['write_calls']=sum(z.get('name') in ('Write','Edit') for z in events)
  x['tool_failed']=sum(not z.get('ok') for z in events)
  x['offered_placeholder']=sum(z.get('name')=='DeferredToolPlaceholder' for z in events)
  x['prior_used']=int(x['prior_files']>0 and (x['first_index'] or any(z.get('inside') and z.get('ok') and z.get('name')=='Read' and z['path'].removeprefix(native.memory+'/') in native.load_files(p,j-1) for z in events)))
 assert not q[0]['prior_files']
 return dict(cap_steps=sum(limit.values()),cap_seen=len(limit),prelimit_tokens=sum(ungraded.values())) | {field:sum(x[field] if field in ('read_calls','write_calls','tool_failed','offered_placeholder') else bool(x[field]) for x in q) for field in ('read_calls','write_calls','tool_failed','offered_placeholder','prior_files','file_change','write_ok','read_ok','first_index','other_tools','prior_used')}
def load(ix):
 assert REV==read(S/'service.json')['commit']==(D/'revision.txt').read_text().strip()
 assert subprocess.check_output(['git','-C',str(D/'MemOS'),'rev-parse','HEAD'],text=True).strip()==REV
 assert not subprocess.check_output(['git','-C',str(D/'MemOS'),'diff','--name-only','HEAD','--','src'])
 assert all(hashlib.sha256((D/'server'/k).read_bytes()).hexdigest()==h for k,h in read(S/'service.json')['server_files'].items())
 rr=[];qq=[];v=Verify()
 for k,m,a,i in jobs:
  if i+1 not in ix:continue
  p=location(k,m,a,i)
  assert (p/'metrics.json').exists()
  r,q=icl(v,m,a,i,True) if k=='icl' else v.run(k,m,a,i)
  if a=='full':r.update(lineage(p,r['space'],a,q))
  if a=='native':r.update(file_history(p,q))
  r.update(ver='new',produced=sum(x['drafts']>0 for x in q),hit=sum(x['recalled']>0 for x in q),repairs_n=len(set(x['j'] for x in rows(p/'repairs.jsonl'))))
  for x in q:x['ver']='new'
  rr.append(r);qq.extend(q)
 assert len(v.spaces)==6*len(ix) and len(v.episodes)==240*len(ix)
 assert len(rr)==len(ix)*14 and len(qq)==len(ix)*560
 grouped=defaultdict(list); ids=defaultdict(set)
 for x in qq:
  grouped[(x['ver'],x['harness'],x['model'],x['arm'],x['run'])].append(x)
  ids[(x['run'],x['position'])].add(str(x['id']))
  assert x['points']==x['correct']*(15-x['queries'])
 assert len(ids)==40*len(ix) and all(len(x)==1 for x in ids.values())
 for x in rr:
  t=grouped.pop((x['ver'],x['harness'],x['model'],x['arm'],x['run']))
  assert len(t)==40 and len({u['id'] for u in t})==40 and sum(y['points'] for y in t)==x['points']
  assert sum(y['queries'] for y in t)==x['sql'] and sum(y['timeout'] for y in t)==x['sql_timeout']
  assert sum(y['drafts'] for y in t)==x['drafts'] and sum(y['shown'] for y in t)==x['shown']
  assert x['tokens']==x['agent_tokens']+x['emb']+x['chat']
  x['hit']=sum(y['recalled']>0 for y in t);x['produced']=sum(y['drafts']>0 for y in t)
  x['post']=sum(y['points'] for y in t if y['position']>20)/300;x['pre']=sum(y['points'] for y in t if y['position']<=20)/300
 assert not grouped
 return rr,qq,v
def partial_check():
 v=Verify(); n=Counter()
 for k,m,a,i in jobs:
  p=location(k,m,a,i)
  if not (p/('state.json' if k=='icl' else 'actions.jsonl')).exists():continue
  final=(p/'metrics.json').exists()
  obj=icl(v,m,a,i,final) if k=='icl' else v.run(k,m,a,i,final)
  if final:
   if a=='full':lineage(p,obj[0]['space'],a,obj[1])
   if a=='native':file_history(p,obj[1])
   n['final']+=1
  n[k]+=40 if final else obj if k=='icl' else len(obj)
 print(n)
if __name__=='__main__':partial_check()
