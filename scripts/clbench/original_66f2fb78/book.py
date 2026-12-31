from stats import *
import sys
sys.path.insert(0,str(B/'report/.xlsx-deps'))
import openpyxl,xlsxwriter
def workbook(path,ix,title,data,notes):
 with xlsxwriter.Workbook(path,{'strings_to_urls':False,'strings_to_formulas':False}) as wb:
  top=wb.add_format({'font_size':14,'bold':1,'font_color':'#FFFFFF','bg_color':'#10384B','valign':'vcenter','indent':1})
  hint=wb.add_format({'font_size':10,'font_color':'#193649','bg_color':'#E2F1F5','valign':'vcenter','text_wrap':True,'indent':1})
  h=wb.add_format({'font_size':10,'font_color':'white','bg_color':'#036767','bold':1,'text_wrap':True,'align':'center','valign':'vcenter'})
  formats={}
  def fmt(style,band,bold):
   key=(style,band,bold)
   if key not in formats:formats[key]=wb.add_format({'font_size':10,'valign':'vcenter','align':'center','bold':bold,'num_format':style,'bg_color':'#C6F0DC' if bold else '#EEF5F8' if band else '#FFFFFF','font_color':'#064A39' if bold else '#193649'})
   return formats[key]
  pct='0.00%';d='0.00';usd='"$"0.00';pp='[Red]+0.00;[Color10]-0.00;0.00'
  def put(key,name,heads,widths,style,desc):
   rows=data[key]; assert len(widths)==len(heads)==len(rows[0])
   sheet=wb.add_worksheet(name);sheet.set_zoom(86);sheet.hide_gridlines(2);sheet.freeze_panes(3,2)
   last=len(widths)-1
   sheet.merge_range(0,0,0,last,title+'　/　'+name,top);sheet.set_row(0,35)
   sheet.merge_range(1,0,1,last,desc,hint);sheet.set_row(1,38)
   sheet.set_row(2,36)
   for j,t in enumerate(heads):
    sheet.set_column(j,j,widths[j]);sheet.write(2,j,t,h)
   for i,row in enumerate(rows):
    sheet.set_row(i+3,23)
    for j,val in enumerate(row):
     bold=False
     if key=='metrics' and j in (4,6,7,8):
      vs=[z[j] for z in rows if z[:2]==row[:2]]
      bold=val==(max(vs) if j in (4,6) else min(vs))
     group=2 if key=='health' else 3
     sheet.write(i+3,j,val,fmt(style.get(j,'General'),(i//group)%2,bold))
   sheet.autofilter(2,0,len(rows)+2,last)
  rounds=[f'第 {i} 轮' for i in ix]
  pct_delta='[Red]+0.00%;[Color10]-0.00%;0.00%'
  sh=wb.add_worksheet('主表');sh.set_zoom(86);sh.freeze_panes(4,2);sh.hide_gridlines(2)
  sh.merge_range(0,0,0,10,title,top);sh.set_row(0,36)
  sh.merge_range(1,0,1,10,'7 个条件均为本轮新测。每个 Harness 内最高 Reward、最低费用与最少 Tokens 加粗。Δ 为完整记忆相对无记忆的变化率，红升绿降。',hint);sh.set_row(1,30)
  sh.set_column(0,0,19);sh.set_column(1,1,25)
  sh.merge_range(2,0,3,0,'Harness',h);sh.merge_range(2,1,3,1,'实验组',h)
  for start,ml in zip([2,5,8],[models['ds'],models['luna'],levels['avg']]):
   sh.merge_range(2,start,2,start+2,ml,h)
   for j,label in enumerate(['Reward ↑','估算 USD ↓','Tokens M ↓']):
    sh.set_column(start+j,start+j,15)
    sh.write(3,start+j,label,h)
  sh.set_row(2,28);sh.set_row(3,27)
  ri=4
  for band,(k,kl) in enumerate(kinds.items()):
   ls=list(options(k))
   if k=='claude':ls=['none','native','full']
   sh.merge_range(ri,0,ri+len(ls),0,kl,fmt('General',band%2,False))
   for n,a in enumerate(ls+['diff']):
    sh.set_row(ri,28)
    sh.write(ri,1,arms.get(a,'Δ 完整相对无记忆'),fmt('General',band%2,False))
    for start,ml in zip([2,5,8],[models['ds'],models['luna'],levels['avg']]):
     items={r[2]:r for r in data['metrics'] if r[:2]==[ml,kl]}
     for j,c in enumerate([4,7,8]):
      if a=='diff':
       denom=items[arms['none']][c]
       val=items[arms['full']][c]/denom-1 if denom else None
       opt=False;style=pct_delta
      else:
       val=items[arms[a]][c];style=[pct,usd,d][j]
       opt=val==(max if c==4 else min)(v[c] for v in items.values())
      sh.write(ri,start+j,val,fmt(style,band%2,opt))
    ri+=1
  sh.merge_range(ri+1,0,ri+1,10,'两模型列按 Reward 等权平均、用量相加。原生记忆组仅用于 Claude Code。Luna 原生组的文件工具通过 Responses 适配。详细限制见实验口径。',hint);sh.set_row(ri+1,36)
  put('metrics','完整指标',['模型','Harness','实验组','题次','Reward','标准差 pp','答对率','估算 USD','总 Tokens M','作答 M','记忆生成 M','嵌入 M','SQL','超时','超时率','前 20 题','后 20 题'],[32,23,19,10,13,12,13,13,14,12,12,12,10,10,12,12,12],{4:pct,5:d,6:pct,7:usd,8:d,9:d,10:d,11:d,14:pct,15:pct,16:pct},'标准差为各轮 Reward 的样本标准差，以百分点计。跨模型及 Harness 先按同一题序取均值。总体对比只含三种 Harness 共有的条件。')
  put('paired','配对差值',['模型','Harness','比较','差值 pp','标准差 pp','胜','平','负','仅左对','仅右对','独对贡献 pp','双对查询贡献 pp','Reward 相对','费用相对','Tokens 相对',*rounds],[32,23,31,12,12,8,8,8,10,10,14,15,16,14,14]+[12]*len(ix),{3:pp,4:d,10:pp,11:pp,12:pct_delta,13:pct_delta,14:pct_delta,**{15+i:pp for i in range(len(ix))}},'同模型同题号同轮配对。差值为左减右，逐轮胜平负按 Reward 统计。仅一侧答对时计入独对贡献，两边都对时计入查询差异。')
  put('native','原生记忆核验',['模型','题次','开题有历史文件','文件变化题次','首请求有索引文本','显式读取成功题次','写入成功题次','历史文件可见证据','目录外工具成功题次','读调用','写及编辑调用','失败工具调用','占位工具调用','触发上限步次','涉及题次','设限中断 M','扣除该中断后 M'],[32,10,15,15,16,16,14,16,16,12,13,13,13,14,13,16,16],{15:d,16:d},'历史文件可见证据取两项并集。首个请求出现此前 MEMORY.md 的长文本行，或成功读取上题已存在的文件。首题尚无文件，读取失败会计入工具失败。')
  put('pm','项目记忆核验',['模型','Harness','题次','经验草稿','每轮平均条数','经验召回题占比','实际可见题占比','检索秒每题','写入秒每题','平均注入字符','达到字符上限'],[32,21,11,13,15,16,16,14,14,15,14],{4:d,5:pct,6:pct,7:d,8:d,9:d},'每轮为单个 Harness × 单个模型的 40 题。抽取阶段的经验草稿数量不代表最终去重入库数。写入含等待完成时间。')
  put('rounds','逐轮结果',['模型','Harness','实验组','轮','Reward','答对','估算 USD','Tokens M','SQL','超时','原始分','前 20 题','后 20 题','经验草稿','原生写变更题次','接口','实际模型'],[32,19,19,9,13,9,12,13,10,10,10,13,13,12,15,28,38],{4:pct,6:usd,7:d,11:pct,12:pct},'每行 40 题，每题答对得 15 减 SQL 次数，答错为 0。每轮满分 600。')
  put('health','请求与恢复',['模型','Harness','实验组','题次','HTTP 200','失败请求','断点恢复','格式修复题次','修复次数','DSML 解析','中断片段','无用量','SQL','超时','超时率'],[32,20,19,10,12,12,12,14,12,12,12,12,10,9,14],{14:pct},'每次请求含技术重试。未完成判分的 CLI 尝试写入中断片段，不额外计分。ICLSystem 不适用的字段留空。')
  put('sensitivity','异常影响',['模型','Harness','比较','全量题次','差值 pp','排除非 SQL 异常后题次','差值 pp','再排除 SQL 超时题次','差值 pp'],[32,23,31,12,14,17,14,20,14],{4:pp,6:pp,8:pp},'两条件按模型、题序及题号同时排除事件。先排除接口失败、中断恢复、原生工具上限、异常动作、记忆计量异常及长等待，再排除 SQL 超时。主结果保留所有正式题次。')
  if data['events']:put('events','事件记录',['Harness','模型','实验组','轮','位置','题号','事件'],[20,32,20,9,11,11,68],{},'按对应条件的实际轨迹整理。未标记的普通题次见归档中的 questions.csv。')
  s=wb.add_worksheet('实验口径');s.set_column(0,0,129);s.hide_gridlines(2);s.write(0,0,title,top);s.set_row(0,35)
  for j,t in enumerate(notes,1):s.write(j,0,t,hint);s.set_row(j,49)
 b=openpyxl.load_workbook(path,read_only=True,data_only=True)
 assert b['主表'].max_row==16 and b['逐轮结果'].max_row==3+len(ix)*14
 b.close()
