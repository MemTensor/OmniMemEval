import os,json,time
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent
I=D
H=B/'icl_13be3826_bge'
C=B/'cli_13be3826'
S=I/'state/product'
REV='66f2fb786d60a2a2d13944ba182982a5064f9801'
BENCH='5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26'
kinds={'icl':'ICLSystem','codex':'Codex','claude':'Claude Code'}
models={'ds':'deepseek-v4.1-flash-1017','luna':'gpt-6-luna'}
arms={'none':'无记忆','full':'完整项目记忆','native':'原生记忆'}
def options(k):return ('none','full','native') if k=='claude' else ('none','full')
jobs=[]
for i in range(5):
 for m in ('luna','ds'):jobs.append(('claude',m,'native',i))
 for k in ('codex','icl'):
  for m in ('luna','ds'):
   for a in (('full','none') if (i+int(m=='ds'))%2==0 else ('none','full')):jobs.append((k,m,a,i))
 for m in ('luna','ds'):
  for a in (('none','full') if (i+int(m=='ds'))%2==0 else ('full','none')):jobs.append(('claude',m,a,i))
def location(k,m,a,i):
 return D/'run'/((k+'-' if k!='icl' else '')+f'{m}-{a}-r{i}')
base='CL-Bench-66f2fb78-three-harness-k5'
def read(f):return json.loads(f.read_text())
def rows(p):
 if not p.exists():return []
 return [json.loads(l) for l in p.read_bytes().splitlines(keepends=True) if l.endswith(b'\n')]
def save(f,x):
 tmp=f.with_name(f.name+'.tmp'+str(os.getpid()))
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2))
 tmp.replace(f)
