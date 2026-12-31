"""Record the maintenance exercises using authored turns and real local commands.

Only fixed commands below are executed. Existing transcripts are never executed.
Use python3.12 -B scripts/intervening/record.py --out /tmp/recorded.jsonl
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap

from cases import ISSUES

HERE = Path(__file__).resolve().parent


def source(code):
    return "def transform(x, k):\n" + textwrap.indent(code, "    ") + "\n"


def record(pair):
    number, issue = pair
    seed = number + 100
    prefix = f"{issue.project}/{issue.name}"
    short = issue.name.replace("_", " ")
    with tempfile.TemporaryDirectory(prefix="exercise-") as directory:
        d = Path(directory)
        (d / "exercise.py").write_bytes((HERE / "exercise.py").read_bytes())
        (d / "candidate.py").write_text(source(issue.before), encoding="utf-8")
        (d / "reference.py").write_text(source(issue.reference), encoding="utf-8")
        (d / "settings.py").write_text(
            f"PROJECT = {issue.project!r}\nCASE = {issue.name!r}\nSEED = {seed}\n", encoding="utf-8")
        events = []

        def tool(*args, stdin=None):
            display = "python3 -B " + " ".join(args)
            if stdin is not None:
                display += " <<'PY'\n" + stdin.rstrip() + "\nPY"
            r = subprocess.run([sys.executable, "-B", *args], cwd=d, input=stdin,
                               env={"PYTHONIOENCODING":"utf-8", "PYTHONUTF8":"1", "PYTHONHASHSEED":"0"},
                               timeout=15, text=True, capture_output=True, check=True)
            assert not r.stderr and len(display) < 2950 and len(r.stdout) < 2950, prefix
            events.append(dict(type="tool_call", command=display, output=r.stdout, exit_code=r.returncode))
            return r.stdout

        def view(mode):
            output = tool("exercise.py", mode)
            count = int(re.search(r"page 1 of (\d+)", output).group(1))
            for page in range(2, count+1):
                tool("exercise.py", mode, str(page))
            return output

        def close(request, reply):
            events.append(dict(type="assistant_message", text=reply))
            turn = dict(user=request, events=list(events), final_reply=reply)
            events.clear()
            return turn

        first = [
            f"The {short} exercise in {issue.project} has a regression. {issue.request} Can you reproduce it on the small fixtures?",
            f"I am checking the {issue.project} utilities in {prefix}. {issue.request} Which boundary cases break the current version?",
            f"Please investigate {prefix}. {issue.request} Start by checking the existing behavior against the slower implementation.",
            f"Could you isolate the defect in {prefix}? {issue.request} I would like to see how the input families compare.",
        ][number % 4]
        tool("-", stdin="from pathlib import Path\nfor f in ('settings.py','candidate.py','reference.py'):\n    print(f, Path(f).read_text())\n")
        before = view("summary")
        failures = int(re.search(r"(\d+) failed", before).group(1))
        assert 0 < failures <= 160, prefix
        view("diagnose")
        t1 = close(first, f"{issue.diagnosis} I reproduced the discrepancy on {failures} of the 160 examples.")
        second = [
            "Patch the routine and check all input families. Review the detailed case outputs in case the repair affects a different boundary.",
            "Please implement the correction. Run the verbose comparison for every fixture and confirm the earlier examples still work.",
            "Can you fix it in the local module, then inspect a complete run of the comparison tool?",
            "Make the change and run the entire small regression set with individual results visible.",
        ][(number // 4) % 4]
        script = ("from pathlib import Path\np = Path('candidate.py')\n"
                  f"p.write_text({source(issue.after)!r})\nprint(p.read_text())\n")
        tool("-", stdin=script)
        events.append(dict(type="file_change", changes=[dict(kind="update",path="candidate.py")]))
        assert (d / "candidate.py").read_text() == source(issue.after)
        view("test")
        assert "160 passed, 0 failed" in view("summary")
        tool("exercise.py", "check")
        t2 = close(second, f"I fixed {short} in candidate.py. All ten input families agree with the reference now, including the {failures} earlier mismatches.")
        return dict(id=prefix, turns=[t1,t2])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    options=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal Python mode to run the checks.")
    assert len(ISSUES)==48 and len({s.name for s in ISSUES})==len(ISSUES)
    with ThreadPoolExecutor(max_workers=5) as workers:
        records=list(workers.map(record,enumerate(ISSUES)))
    serialized = "".join(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n" for row in records)
    options.out.write_text(serialized,encoding="utf-8")
    print("Recorded",len(records),"sessions with",
          sum(e["type"]=="tool_call" for r in records for t in r["turns"] for e in t["events"]),"tool calls.")


if __name__=="__main__":
    main()
