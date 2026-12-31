"""Record only the counts of Claude Code's native memory tools and files."""

import json
import subprocess
import time

PROBE = """
import json
from collections import Counter
from pathlib import Path
base=Path('/tmp/home/.claude/projects/-workspace')
counts=Counter()
for f in base.glob('*.jsonl'):
    for line in f.open():
        try:d=json.loads(line)
        except ValueError:continue
        for b in d.get('message',{}).get('content',[]):
            if not isinstance(b,dict):continue
            if b.get('type')=='tool_use':counts[b['name']]+=1
            if b.get('type')=='tool_result':counts['errors' if b.get('is_error') else 'ok']+=1
print(json.dumps(dict(tools=counts,files=[str(p.relative_to(base)) for p in (base/'memory').rglob('*.md') if p.is_file()])))
"""


def probe(c, d):
    r = subprocess.run(
        ["docker", "exec", "-i", c, "python", "-"],
        input=PROBE,
        text=True,
        capture_output=True,
    )
    if r.returncode:
        return False
    with (d / "native_audit.jsonl").open("a") as f:
        print(json.dumps(dict(ts=time.time(), **json.loads(r.stdout))), file=f)
    return True
