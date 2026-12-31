"""Only after standard JSON repair failed, decode an unambiguous QUERY or ANSWER DSML envelope."""
import re,sys,json,runpy
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
def dsml(raw):
    tag='｜DSML｜'
    rest=raw.strip()
    envelope=re.fullmatch(r'<｜DSML｜ calls>\s*<｜DSML｜ invoke name="([^"]+)">\s*(.+?)\s*</｜DSML｜ invoke>\s*</｜DSML｜ calls>',rest,re.S)
    if not envelope: return
    name,params=envelope.groups()
    fields={}
    for item in re.finditer(r'<｜DSML｜ parameter name="(action|content)"(?: string="true")?>(.*?)</｜DSML｜ parameter>',params,re.S):
        if item[1] in fields or tag in item[2]:return
        fields[item[1]]=item[2]
        params=params.replace(item[0],'',1)
    if params.strip() or not fields.get('content'):return
    act=fields.get('action',name).strip().upper()
    if act not in ('QUERY','ANSWER') or name.upper() in ('QUERY','ANSWER') and act!=name.upper():return
    return {'action':act,'content':fields['content']}
def guarded(ask):
    from evaluate import action_from,log
    def ask_safely(self,text):
        reply=ask(self,text)
        if text.startswith('Return exactly one QUERY or ANSWER. '):
            try:action_from(reply)
            except ValueError:
                obj=dsml(reply)
                if obj:
                    log(self.out/'dsml.jsonl',dict(j=self.question,action_num=self.action,reply=reply,normalized=obj))
                    return json.dumps(obj,ensure_ascii=False)
                log(self.out/'repair-failure.jsonl',dict(j=self.question,action_num=self.action,reply=reply))
        return reply
    return ask_safely
if __name__=='__main__':
    import evaluate
    evaluate.Harness.ask=guarded(evaluate.Harness.ask)
    runpy.run_path(str(A/'runner.py'),run_name='__main__')
