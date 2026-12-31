"""Run one independent space per harness/model/round/arm. Tasks within a round stay ordered."""
from config import *
import concurrent.futures,subprocess,fcntl,sys,threading,traceback
os.chdir(D);os.umask(0o077)
lk=open('driver.lock','a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
py=B/'continual-learning-bench/.venv/bin/python'
def emit(*s):print(time.strftime('%F %T'),*s,flush=True)
assert REV==read(S/'service.json')['commit']==read(D/'q4-check.json')['commit']
assert read(D/'q4-check.json')['status']['status']=='completed'
assert all(read(D/'q4-check.json')[q]['messages'] for q in ('q4','q7'))
assert len(set(jobs))==70
assert (S/'uds/product.sock').is_socket()
assert not subprocess.check_output(['git','-C',str(D/'MemOS'),'diff','HEAD','--name-only','--','src'])
def run(key):
 k,m,a,i=key;p=location(*key)
 assert p.parent==D/'run' and a in options(k)
 if (p/'metrics.json').exists():return True
 args=['icl_trial.py',m,str(i),a] if k=='icl' else ['trial.py',k,m,a,str(i)]
 with (D/'logs'/(p.name+'.log')).open('a') as fp:
  for retry in range(48):
   while (D/'pause').exists() or int(next(t for t in Path('/proc/meminfo').read_text().splitlines() if t.startswith('MemAvailable')).split()[1])<10*1024**2:
    time.sleep(15)
   if retry:
    # Verify connectivity before retrying after an outage. Never switch provider.
    while True:
     try:
      import socket
      with socket.create_connection(('127.0.0.1',17897),timeout=5):break
     except OSError:time.sleep(15)
   emit('start',p.name,retry)
   status=subprocess.call(['taskset','-c','8-15',str(py),'-Bu',*args],stdout=fp,stderr=subprocess.STDOUT)
   if status==0 and (p/'metrics.json').exists():
    emit('done',p.name);return True
   errors=rows(p/'errors.jsonl');e=errors[-1] if errors else {}
   emit('halt',p.name,status,e.get('error'),e.get('where',e.get('trace',[]))[-3:])
   if (not errors or e.get('error') in ('AssertionError','KeyError','ImportError','TypeError','NameError') or 'model mismatch' in e.get('detail','')) and retry>=1:return False
   time.sleep(min(240,12*(retry+1)))
 return False
def streams():
 for key in jobs:
  yield key
  time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
 good=list(pool.map(run,streams()))
emit('Finished',sum(good),len(good))
if all(good):subprocess.run(['python3','-B',str(D/'report.py'),'--final'],check=True)
