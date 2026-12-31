"""Audit the real Claude Code memory directory. Retain only the last graded question's files."""

import base64
import hashlib
import json
import subprocess
import time

from settings import read, save

memory = "/tmp/home/.claude/projects/-workspace/memory"
prompt = "Use your native memory in /tmp/home/.claude/projects/-workspace/memory. Read its MEMORY.md index at the start of each question and update it with useful findings for later questions. Use tools only for this memory."


def previous(text):
    return "FEEDBACK FROM PREVIOUS ACTION: " + text + "\n\n" if text else ""


def digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def snapfile(out, j):
    return out / "native" / f"q{j:02d}.json"


def load_files(out, j):
    return read(snapfile(out, j))["files"] if j else {}


def exec_box(h, code, data=None):
    task = subprocess.run(
        ["docker", "exec", "-i", h.name, "python", "-c", code],
        input=json.dumps(data).encode(),
        capture_output=True,
        timeout=45,
        check=True,
    )
    return json.loads(task.stdout)


def restore(h, j):
    files = load_files(h.out, j - 1)
    h.source_files = files
    h.control_calls = 0
    result = exec_box(
        h,
        r"""
import base64,json,sys,shutil,os
from pathlib import Path
home=Path('/tmp/home');root=home/'.claude/projects/-workspace/memory'
for item in Path('/workspace').iterdir():
 if item.is_dir() and not item.is_symlink():shutil.rmtree(item)
 else:item.unlink()
if home.exists():shutil.rmtree(home)
root.mkdir(parents=True)
for name,body in json.load(sys.stdin).items():
 path=root/name
 assert path.resolve().is_relative_to(root)
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_bytes(base64.b64decode(body))
print(json.dumps({str(p.relative_to(root)):base64.b64encode(p.read_bytes()).decode() for p in root.rglob('*') if p.is_file()}))
""",
        files,
    )
    assert result == files


def snapshot(h, j):
    obj = exec_box(
        h,
        r"""
import base64,json
from pathlib import Path
root=Path('/tmp/home/.claude/projects/-workspace/memory')
files={}
for f in root.rglob('*'):
 if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(root):continue
 files[str(f.relative_to(root))]=base64.b64encode(f.read_bytes()).decode()
events={};seen=set()
for session in root.parent.glob('*.jsonl'):
 for line in session.open():
  try:t=json.loads(line)
  except ValueError:continue
  for b in t.get('message',{}).get('content') or []:
   if not isinstance(b,dict):continue
   if b.get('type')=='tool_use':
    name=b.get('name');path=(b.get('input') or {}).get('file_path','')
    item=events.setdefault(b['id'],{})
    item.update(name=name,path=path,inside=bool(path) and Path(path).resolve().is_relative_to(root))
   if b.get('type')=='tool_result' and b.get('tool_use_id'):
    events.setdefault(b['tool_use_id'],{})['ok']=not b.get('is_error',False)
print(json.dumps(dict(files=files,events=events)))
""",
    )
    before = h.source_files
    after = obj["files"]
    item = dict(
        j=j,
        session=h.sid,
        ts=time.time(),
        before=digest(before),
        after=digest(after),
        changed=before != after,
        previous_files=len(before),
        files=after,
        tools=obj["events"],
    )
    (h.out / "native").mkdir(exist_ok=True)
    save(snapfile(h.out, j), item)


def audit_input(obj, data):
    if not getattr(obj, "native", False):
        return
    obj.control_calls += 1
    if obj.control_calls != 1:
        return
    # Distinguish content present in the first CLI request from a later explicit read.
    body = json.dumps([data.get("messages"), data.get("system")], ensure_ascii=False)
    system = json.dumps(data.get("system"), ensure_ascii=False)
    active = "MEMORY.md" in system
    manual = "Use your native memory in" in body or "Read its MEMORY.md index" in body
    assert manual == obj.manual_hint
    lines = []
    if "MEMORY.md" in obj.source_files:
        lines = [
            s.strip()
            for s in base64.b64decode(obj.source_files["MEMORY.md"])
            .decode(errors="replace")
            .splitlines()
            if len(s.strip()) >= 35
        ]
    hit = any(json.dumps(s, ensure_ascii=False)[1:-1] in body for s in lines)
    with (obj.out / "native-input.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    ts=time.time(),
                    j=obj.question,
                    tools=[t.get("name") for t in data.get("tools", [])],
                    hash=digest(obj.source_files),
                    system_memory=active,
                    manual_hint=manual,
                    index_lines=len(lines),
                    index_line_present=hit,
                )
            ),
            file=f,
        )
