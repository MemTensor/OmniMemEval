"""Publish only fully matched schedules, never mix previous answers into the new scores."""
from config import *
from gather import load
from usage_check import receipts,cap_usage
from monitor import publish
from stats import tables,levels
from book import workbook
import sys,hashlib,zipfile,csv,subprocess,re
os.umask(0o077)
R=D/'report'
def narrative(ix,rr,qq,tab):
 n=len(ix)
 title=f'CL-Bench · Database Exploration　|　{REV[:8]}　|　k={n}'
 unlabelled=sum(w.get('usage',{}).get('total_tokens',0) for w in rows(S/'provider-usage.jsonl') if not w.get('space_id'))
 pilot=[t for p in (D/'excluded').glob('*/*/wire.jsonl') for t in rows(p) if t['status']==200]
 pilot_tokens=sum((t.get('n_in') or 0)+(t.get('n_out') or 0) for t in pilot)
 total_fails=sum(tab['failed'].values())
 affected=sum('作答请求失败' in x[-1] for x in tab['events'])
 unmetered=sum((r.get('unmetered') or 0) for r in rr)
 preface=f"全部使用本次新作答。{14*n} 轮 × 40 题，共 {560*n:,} 次。每个模型及条件 {40*n} 次，已完成题序 "+'、'.join(map(str,ix))+'。'
 notes=[
 preface,
 f"官方 MemTensor/MemOS 的 project-memory 提交 {REV}，CL-Bench {BENCH[:8]}，未改动仓库源码。真实 Codex 0.154.0 和 Claude Code 2.1.333。模型为 deepseek-v4.1-flash-1017 与 gpt-6-luna。",
 "ICLSystem 使用官方 run_task，主表每题重置对话。Codex 和 Claude Code 每题新开会话。无记忆禁用客户端记忆，无项目空间，无跨题判分。三种 Harness 同一轮按相同顺序作答，前后 20 题切库，种子 42 只固定题序。",
 "完整记忆通过原生 /product/search 注入前题内容，最多 12,000 字符。每轮一个新空间，首题为空。题末把用户问题、模型动作、SQL 与提交判分的工具结果通过 /product/add 写入。向量模型 bge-m3，1024 维。",
 "每题先等 /product/flush_project_memory 无待关闭 Episode，且 /product/scheduler/status 为 completed。核验每题单独形成一个 Episode 后开始下一题。后台主题整理可能异步继续。",
 "Claude Code 原生组关闭 MemOS，每题清空会话和工作区，只恢复本轮记忆目录。每步提示使用 MEMORY.md，换题时提供上一题判分反馈，可能包含正确答案。Read、Write、Edit 由模型决定。原生组同时测到了提示、工具与反馈的影响。",
 "原生组显式设置 ENABLE_TOOL_SEARCH=false，避免把不可执行的 DeferredToolPlaceholder 暴露给模型。离线检查及每题首次请求均核对工具清单。原生文件快照按题保存，逐题核验上一题文件哈希与本题恢复值。目录外文件每题清空。",
 "原生组单次 CLI 调用前 32 轮可使用文件工具，一轮可调用多个工具。第 33 轮仍未返回动作时关闭本步工具，在同一会话要求提交 JSON。两模型规则相同。此前已计分题均未达到上限。设限时 4 个未判分片段从上个已判分状态重新执行。主表计入中断用量。",
 "ICLSystem 走 LiteLLM Chat。Codex 走 Responses。Claude Code 常规组走 Messages，GPT-6-Luna 原生组为支持文件工具转到 Responses。DeepSeek 的 CLI 关闭 thinking，Codex 的 Luna 使用 low。跨客户端分差包含接口与系统提示影响。",
 "官方 Reward 为答对时 15 减 SQL 次数，答错计 0，每轮满分 600。SQL 超时限 10 秒，超时消耗查询次数。标准差是轮间样本标准差，差值为未舍入分数之差，单位均为百分点。模型及 Harness 均值先按同一轮取平均。",
 "费用和 Tokens 为组内合计。按历史估算，每百万作答 Tokens 的 DeepSeek 为 $0.102，Luna 为 $0.106，记忆生成按 DeepSeek 单价，向量仅计 Tokens。计入有回执的重试和工具调用。按实际计量，未做缓存折扣。",
 f"正式选定轮次作答接口失败 {total_fails} 次，涉及 {affected} 个题次。CLI 有 {unmetered} 次 HTTP 200 未返回用量。服务截至出表时有 {unlabelled/1e6:.3f}M Tokens 无空间标签，可能包含后台任务，未分摊进各组。费用仅供估算。",
 f"预检时占位工具引起调用失败，已将最初四个原生组片段隔离，含 1 次已判分作答，模型回执 {pilot_tokens/1e6:.3f}M Tokens。正式原生组全部从空目录开始。预检不计入正式分数或用量。",
 "正式轮次按上轮同样规则处理 CLI 输出格式错误。未完成判分的片段单独归档，恢复时保留所有已判分结果与对应记忆。异常筛选无法完全消除前题对后题的影响。"
 ]
 metrics=tab['metrics']
 bymodel=[x for x in tab['sensitivity'] if x[0]!='两模型均值' and x[1]=='Claude Code' and x[2]=='完整项目记忆 − 原生记忆']
 assert len(bymodel)==2
 if all(x[8] is not None for x in bymodel):
  notes.append('异常筛选后两个模型剩余题次不同。Claude Code 完整记忆减原生记忆按保留题次合并与按模型等权的方向可能不同。按模型等权的分差为 '+format(sum(x[8] for x in bymodel)/2,'+.2f')+' 个百分点。')
 md=['# '+title,'',preface,'','## 两模型平均结果','',
 '| Harness | 条件 | Reward ± 标准差 | 答对率 | 估算费用 | 总 Tokens | SQL 超时 / 查询 |','|---|---|---:|---:|---:|---:|---:|']
 for v in metrics:
  if v[0]!='两模型均值':continue
  score=f'{v[4]:.2%}'+(f' ± {v[5]:.2f}' if v[5]!=None else '')
  if v[4]==max(x[4] for x in metrics if x[:2]==v[:2]):score='**'+score+'**'
  md.append(f'| {v[1]} | {v[2]} | {score} | {v[6]:.2%} | ${v[7]:.2f} | {v[8]:.2f}M | {v[13]} / {v[12]} |')
 md+=['','三种 Harness 平均仅对比三者共有的两组，费用与 Tokens 为合计。轮间标准差和分差以百分点计。','',
 '## 分模型 Reward','',
 '| 模型 | Harness | 无记忆 | 完整项目记忆 | 原生记忆 | 完整 − 无记忆 | 完整 − 原生 |','|---|---|---:|---:|---:|---:|---:|']
 for m in models.values():
  for k,h in kinds.items():
   cols={r[2]:r[4] for r in metrics if r[:2]==[m,h]}
   vals=[cols.get(arms[a]) for a in arms]
   scores=[('**'+f'{v:.2%}'+'**' if v==max(cols.values()) else f'{v:.2%}') if v!=None else '—' for v in vals]
   md.append('| '+' | '.join([m,h,*scores,f'{(vals[1]-vals[0])*100:+.2f}',f'{(vals[1]-vals[2])*100:+.2f}' if vals[2]!=None else '—'])+' |')
 md+=['','## 同一轮、同一题号配对','',
 '| Harness | 比较 | 平均分差 | 轮次胜 / 平 / 负 | 仅一侧答对的贡献 | 双方答对的查询贡献 | 各轮分差 |','|---|---|---:|---:|---:|---:|---|']
 for r in tab['paired']:
  if r[0]=='两模型均值':
   md.append(f'| {r[1]} | {r[2]} | {r[3]:+.2f} | {r[5]} / {r[6]} / {r[7]} | {r[10]:+.2f} | {r[11]:+.2f} | '+ ' / '.join(f'{a:+.2f}' for a in r[15:])+' |')
 md+=['','## Claude Code 原生记忆使用情况','',
 'DeepSeek 第 1 轮第 7 题在提交第一条 SQL 前成功读取文件 251 次，第 2 轮第 1 题的未判分片段有 258 次 Edit。两段共 426 次请求全部返回 HTTP 200。文件工具在 CLI 内执行，SQL 预算无法拦截重复读写。离线回放确认索引已出现在第 7 题首请求中，脚本每步又提示读写，可能加剧重复。详见压缩包 diagnostics 目录。','',
 '| 模型 | 题次 | 开题时有历史文件 | 文件变化题次 | 首请求含索引文本 | 显式读取成功题次 | 写入成功题次 | Read 调用 | Write / Edit 调用 | 失败工具调用 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in tab['native']:md.append('| '+' | '.join(map(str,[*x[:7],*x[9:12]]))+' |')
 md+=['','首请求含索引文本指首次请求中有此前 MEMORY.md 至少一行长文本匹配，属于可见性证据。显式读取和文件变更单独统计。空目录首次读文件可能失败，工具失败不直接等于答错。','',
 '| 模型 | 触发工具上限步次 | 涉及题次 | 设限时中断片段 Tokens | 扣除该片段后原生总 Tokens |',
 '|---|---:|---:|---:|---:|']
 for x in tab['native']:md.append(f'| {x[0]} | {x[13]} | {x[14]} | {x[15]:.2f}M | {x[16]:.2f}M |')
 md+=['','| 模型 | 工具上限 | 题次 | 用量 | 占本模型原生组 | 每题用量 | Reward |','|---|---|---:|---:|---:|---:|---:|']
 for t in cap_usage(ix,qq):
  md.append(f'| {t[0]} | {t[1]} | {t[2]} | {t[3]:.2f}M | {t[4]:.2%} | {t[5]:.2f}M | {t[6]:.2%} |')
 md+=['','上表按题统计，包含该题未判分尝试的已知用量。读写次数按判分会话计。触发上限由执行路径决定，不能据此估算取消上限的效果。首请求索引匹配与工具执行成功也无法单独证明记忆帮助了回答。']
 if 3 in ix:md+=['','第 3 轮 DeepSeek 原生组第 16 题写入了临时文件 /workspace/answer.txt。换题时清空工作区，只保留原生记忆目录。']
 md+=['','## 完整项目记忆','',
 '| Harness | 题次 | 经验草稿 | 每模型每 40 题平均 | 经验可见题占比 | 平均注入字符 | 检索秒 / 题 | 写入秒 / 题 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for x in tab['pm']:
  if x[0]=='两模型均值':md.append(f'| {x[1]} | {x[2]} | {x[3]} | {x[4]:.2f} | {x[6]:.2%} | {x[9]:.0f} | {x[7]:.2f} | {x[8]:.2f} |')
 md+=['','草稿按每个 Episode 的 S2 抽取记录计数，最终入库前还可能合并。','',
 '## 异常影响','',
 '每个对比仅在配对双方同时排除同模型、同题序、同位置的异常题次。先排除请求失败、中断恢复、原生工具上限、异常动作、记忆计量异常和长等待，再排除 SQL 超时。以下筛选只用于复核。','',
 '| Harness | 比较 | 全量分差 | 排除非 SQL 异常后分差 | 保留题数 | 再排除超时后分差 | 保留题数 |','|---|---|---:|---:|---:|---:|---:|']
 for r in tab['sensitivity']:
  if r[0]=='两模型均值':md.append(f'| {r[1]} | {r[2]} | {r[4]:+.2f} | {r[6]:+.2f} | {r[5]} | {r[8]:+.2f} | {r[7]} |')
 if all(x[8] is not None for x in bymodel):
  md+=['','筛选后各模型保留的题数不同。Claude Code 完整记忆相对原生记忆，'+ '，'.join(f'{x[0]} 保留 {x[7]} 题，分差 {x[8]:+.2f} 个百分点' for x in bymodel) +f'。两模型等权时为 {sum(x[8] for x in bymodel)/2:+.2f} 个百分点。全量结果优先。']
 detail=receipts(ix)
 assert sum(x[3] for x in detail)==unmetered
 if detail:
  md+=['','## 用量缺口','',
   '| Harness | 模型 | 条件 | HTTP 200 无用量 | 涉及题次 | 下一请求仍为同一 CLI 动作 |','|---|---|---|---:|---:|---:|']
  for v in detail:md.append('| '+' | '.join(map(str,v))+' |')
  md+=['','以上响应没有可用的计量回执，未估填 Tokens 或费用。连续请求可能包含重试或工具交互，不能按次数推断费用。正式分数由 SQL 轨迹及最终提交复核。']
 md+=['','## 口径与限制','']+['- '+v for v in notes[1:]]
 return title,notes,'\n'.join(md)+'\n'
def archive(stem,paths,v):
 z=R/(stem+'.zip')
 tmp=R/(stem+'.zip.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as w:
  w.writestr('README.md','''# CL-Bench 三种 Harness 对照

先看同名 Excel 主表与 Markdown，再查逐轮和逐题 CSV。none 为无记忆，full 为完整项目记忆，native 为 Claude Code 文件记忆。全部正式得分来自本次执行。

- run 保存 70 轮。目录 r0 到 r4 对应第 1 到 5 轮。无客户端前缀为 ICLSystem，状态和动作在 state.json 的 traces 中。Codex 和 Claude Code 的计分动作在 actions.jsonl，CLI 输入输出在 turns.jsonl。partial 文件保存中断片段。wire 记录接口、模型及用量。
- 完整组 recall 为原始召回，search 为实际注入，tool-input 为写入体，memory 为完成回执。service 的常规文件仅包含正式空间的日志。unscoped 文件单独保留项目服务未标空间的记录，含预检的建空间和状态轮询，仅供核验，不计入分组费用。
- 原生组 native/qNN.json 保存每题结束时的文件快照、工具执行结果与前后哈希，files 按文件相对路径索引，值经 Base64 编码以保留原字节。native-input 记录首次请求实际工具名和索引文本匹配。原生组不接 MemOS。
- excluded 保存已明确排除的预检片段，不参与正式统计。logs 包含调度和进度。code 为实测脚本和服务启动代码，版本固定在 revision.txt 与各轮 config.json。另附提交中的项目记忆、ICLSystem 与任务源码。复现还需要本地 CLI、依赖、数据库和模型连接。包内不含模型密钥。
''')
  for f in paths:w.write(f,f.name)
  for f in [R/(base+'-native-diagnosis.md'),R/'q7-offline-tool-check.json']:
   w.write(f,'diagnostics/'+f.name)
  for f in [*D.glob('*.py'),*D.glob('*.sh'),*(D/'src').glob('*.py'),*(D/'server').glob('*.py'),D/'revision.txt']:
   w.write(f,'code/'+str(f.relative_to(D)))
  w.writestr('code/compose-template.yaml',re.sub(r'(?m)^([ ]*MOS_EMBEDDER_API_KEY:).*$',r'\1 <set-locally>',(D/'compose.yaml').read_text()))
  for directory,rev,target,paths_in_git in [
      (D/'MemOS',REV,'MemOS',['LICENSE','src/memos/project_memory']),
      (B/'continual-learning-bench',BENCH,'continual-learning-bench',['LICENSE','src/runtime','src/systems/icl','src/tasks/database_exploration'])]:
   filenames=subprocess.check_output(['git','-C',str(directory),'ls-tree','--name-only','-r',rev,'--',*paths_in_git],text=True).splitlines()
   w.writestr('code/'+target+'/revision.txt',rev+'\n')
   for name in filenames:
    if name!='LICENSE' and Path(name).suffix not in ('.py','.json','.md','.yaml','.jinja','.txt'):continue
    w.writestr('code/'+target+'/'+name,subprocess.check_output(['git','-C',str(directory),'show',rev+':'+name]))
  for job in jobs:
   p=location(*job)
   for f in [*p.glob('*.json*'),*(p/'native').glob('q*.json')]:
    if f.suffix in ('.json','.jsonl'):w.write(f,str(f.relative_to(D)))
  for f in [D/'excluded/native_pre_limit.py',*(D/'excluded/placeholder').glob('*/*.json*'),*(D/'excluded/placeholder').glob('*/native/*.json'),*(D/'excluded/placeholder').glob('*.py')]:
   if f.suffix in ('.json','.jsonl','.py'):w.write(f,str(f.relative_to(D)))
  for f in (D/'logs').glob('*.log'):
   if f.name in ('monitor.log','driver.log','startup.log','smoke.log','recovery.log'):w.write(f,'logs/'+f.name)
  w.write(S/'service.json','service/service.json')
  for name in ('provider-usage','routes','s2'):
   lines=[json.dumps(x,ensure_ascii=False) for x in rows(S/(name+'.jsonl')) if x.get('space_id',x.get('space')) in v.spaces]
   w.writestr('service/'+name+'.jsonl','\n'.join(lines)+'\n')
   if name in ('routes','provider-usage'):
    anonymous=[json.dumps(x,ensure_ascii=False) for x in rows(S/(name+'.jsonl')) if not x.get('space_id')]
    w.writestr('service/unscoped-'+name+'.jsonl','\n'.join(anonymous)+'\n')
  w.writestr('code/project-memory-diffstat.txt',subprocess.check_output(['git','-C',str(D/'MemOS'),'diff','--stat','0c0a9048',REV,'--','src/memos/project_memory']))
 with zipfile.ZipFile(tmp) as w:
  assert w.testzip() is None and sum(s.endswith('/metrics.json') for s in w.namelist())==70
  assert sum(s.startswith('run/') and '/native/q' in s for s in w.namelist())==400
  private=[s.partition('：')[2].strip().encode() for s in (B.parent/'api/api.md').read_text().splitlines()[1:] if len(s.partition('：')[2].strip())>=12]
  for name in w.namelist():
   data=w.read(name)
   assert not any(key in data for key in private) and not re.search(rb'sk-[a-zA-Z0-9_\-]{28,}',data),name
 tmp.replace(z)
 return z
def main():
 ix=[i+1 for i in range(5) if all((location(*t)/'metrics.json').exists() for t in jobs if t[3]==i)]
 if '--final' in sys.argv:assert len(ix)==5
 if not ix:return
 rr,qq,v=load(ix)
 table=tables(ix,rr,qq)
 title,notes,md=narrative(ix,rr,qq,table)
 stem=base if len(ix)==5 else base+'-paired-'+str(len(ix))
 paths=[R/(stem+'.md'),R/(stem+'.xlsx')]
 paths[0].write_text(md);workbook(paths[1],ix,title,table,notes)
 for suffix,arr in [('rounds',rr),('questions',qq)]:
  f=R/(stem+'-'+suffix+'.csv')
  with f.open('w',encoding='utf-8-sig',newline='') as fp:
   w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(key for row in arr for key in row)));w.writeheader();w.writerows(arr)
  paths.append(f)
 for f in paths[:2]:publish(f)
 if len(ix)==5:publish(archive(stem,paths,v))
 print('Verified schedules',ix,'rounds',len(rr),'answers',len(qq),'spaces',len(v.spaces),'episodes',len(v.episodes),flush=True)
if __name__=='__main__':main()
