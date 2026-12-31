from config import *
from collections import defaultdict,Counter
import statistics as st
levels={'avg':'两模型均值',**models}
def sd(vals):return st.stdev(vals) if len(vals)>1 else None
def select(data,k,m,a):return [x for x in data if (k=='all' or x['harness']==k) and (m=='avg' or x['model']==m) and x['arm']==a]
def scores(items,ix):return [st.mean(t['points'] for t in items if t['run']==i)/6 for i in ix]
def flags(ix):
 mask=defaultdict(set);issues=[];failed=Counter()
 for job in jobs:
  k,m,a,i=job
  if i+1 not in ix:continue
  p=location(*job)
  events=defaultdict(set)
  wire=rows(p/'wire.jsonl')
  for x in wire:
   if x['status']!=200:
    events[x.get('j',x.get('question'))].add('作答请求失败');failed[x['status']]+=1
  for e in rows(p/'errors.jsonl'):
   if e['error']=='OperatorRestart':events[e['j']].add('原生工具循环中断')
   elif k!='icl' and e['error']=='ValueError' and e.get('detail')=='no valid action':
    last=next(x for x in reversed(wire) if x['ts']<=e['ts'])
    events[last['question']].add('动作解析失败重启')
  for e in rows(p/'tool-cap.jsonl'):
   if e['request']==33:events[e['j']].add('工具调用限额')
  for e in rows(p/'network-retries.jsonl'):events[e['j']].add('CLI 重试')
  for f in p.glob('partial-*.json'):
   for x in read(f):events[x['j']].add('未判分重启')
  tr=read(p/'state.json')['traces'] if k=='icl' else rows(p/'actions.jsonl')
  for x in tr:
   if x['action']['action'].strip().upper() not in ('QUERY','ANSWER'):events[x['j']].add('动作被拒')
   if 'exceeded 10s timeout' in x['observation']:events[x['j']].add('SQL 超时')
  for e in rows(p/'memory.jsonl'):
   if not e['status']['memory_views']['project']['metrics']['usage']['complete']:events[e['index']].add('记忆计量不全')
   if e['seconds']>300:events[e['index']].add('写入等待超过 300 秒')
  if k=='icl':
   for x in rows(p/'resumes.jsonl'):
    if x['steps'] and not tr[x['steps']-1]['done']:events[tr[x['steps']-1]['j']].add('题内恢复')
  for j,items in sorted(events.items()):
   assert j in range(1,41)
   mask[k,m,a,i+1,j].update(items)
   issues.append([kinds[k],models[m],arms[a],i+1,j,next(x['qid'] for x in tr if x['j']==j),'、'.join(sorted(items))])
 return mask,issues,failed
def tables(ix,rr,qq):
 out=defaultdict(list)
 mask,issues,failed=flags(ix)
 out['events']=issues
 out['failed']=failed
 for q in qq:q['issues']='、'.join(sorted(mask[q['harness'],q['model'],q['arm'],q['run'],q['position']]))
 for m,ml in levels.items():
  for k,h in [('all','三种 Harness 平均'),*kinds.items()]:
   for a in options(k):
    group=select(rr,k,m,a);count=40*len(group);sc=scores(group,ix)
    assert len(group)==len(ix)*(2 if m=='avg' else 1)*(3 if k=='all' else 1)
    total=lambda f:sum(x.get(f) or 0 for x in group)
    row=[ml,h,arms[a],count,st.mean(sc)/100,sd(sc),total('correct')/count,total('usd'),total('tokens')/1e6,total('agent_tokens')/1e6,total('chat')/1e6,total('emb')/1e6,total('sql'),total('sql_timeout'),total('sql_timeout')/total('sql'),total('pre')/len(group),total('post')/len(group)]
    out['metrics'].append(row)
    if k=='all':continue
    if a=='native':
     out['native'].append(['两模型合计' if m=='avg' else ml,count,total('prior_files'),total('file_change'),total('first_index'),total('read_ok'),total('write_ok'),total('prior_used'),total('other_tools'),total('read_calls'),total('write_calls'),total('tool_failed'),total('offered_placeholder'),total('cap_steps'),total('cap_seen'),total('prelimit_tokens')/1e6,(total('tokens')-total('prelimit_tokens'))/1e6])
    if a=='full':
     out['pm'].append([ml,h,count,total('drafts'),total('drafts')/len(group),total('hit')/count,total('shown')/count,total('search_seconds')/count,total('write_seconds')/count,total('chars')/count,total('clipped')])
    if m!='avg':
     out['health'].append([ml,h,arms[a],count,total('calls'),total('errors'),total('resumes'),total('repairs_n') if k!='icl' else None,total('repairs') if k!='icl' else None,total('dsml') if k!='icl' else None,total('partial') if k!='icl' else None,total('unmetered') if k!='icl' else None,total('sql'),total('sql_timeout'),total('sql_timeout')/total('sql')])
     for r in sorted(group,key=lambda r:r['run']):
      out['rounds'].append([ml,h,arms[a],r['run'],r['reward'],r['correct'],r['usd'],r['tokens']/1e6,r['sql'],r['sql_timeout'],r['points'],r['pre'],r['post'],r.get('drafts',0) if a=='full' else None,r.get('file_change'),r['api'],r.get('actual','')])
   pairs=[('full','none')]+([('native','none'),('full','native')] if k=='claude' else [])
   for a,b in pairs:
    left,right=select(rr,k,m,a),select(rr,k,m,b)
    deltas=[u-v for u,v in zip(scores(left,ix),scores(right,ix))]
    vals=lambda ar:{(x['harness'],x['model'],x['run'],x['position']):x for x in select(qq,k,m,ar)}
    x=vals(a);y=vals(b);assert x.keys()==y.keys()
    wl=wr=both=side=0
    for n in x:
     if x[n]['correct'] and y[n]['correct']:both+=y[n]['queries']-x[n]['queries']
     else:
      side+=x[n]['points']-y[n]['points'];wl+=x[n]['correct'];wr+=y[n]['correct']
    pp=100/(15*len(x))
    assert abs(st.mean(deltas)-(both+side)*pp)<1e-8
    def rel(f):
     den=sum(w[f] for w in right)
     return sum(w[f] for w in left)/den-1 if den else None
    label=arms[a]+' − '+arms[b]
    out['paired'].append([ml,h,label,st.mean(deltas),sd(deltas),sum(z>0 for z in deltas),sum(z==0 for z in deltas),sum(z<0 for z in deltas),wl,wr,side*pp,both*pp,rel('points'),rel('usd'),rel('tokens'),*deltas])
    combined={n:set().union(*(mask[n[0],n[1],g,n[2],n[3]] for g in (a,b))) for n in x}
    kept=[[n for n in x if not(combined[n]-{'SQL 超时'})],[n for n in x if not combined[n]]]
    out['sensitivity'].append([ml,h,label,len(x),st.mean(deltas),*[u for s in kept for u in (len(s),st.mean(x[n]['points']-y[n]['points'] for n in s)/15*100 if s else None)]])
 return out
