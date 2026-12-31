"""Collect task artifacts for judging and for writing back the session."""

import difflib
import re
import subprocess
from pathlib import Path


def collect_repo(repo, base_dir, final_dir):
    """Keep both directory trees available for the AST comparison."""
    return {"repo": repo, "base_dir": base_dir, "final_dir": final_dir}


def outcome(o):
    """Return the branch, last commit and changed paths for session write-back."""
    message = o["commits"][-1]["message"] if o["commits"] else "(no commit)"
    return {"branch": o["branch"], "commit": message, "files": sorted(o["files"])}


def _git(ws, *args):
    return subprocess.run(["git", *args], cwd=ws, capture_output=True, text=True, errors="replace").stdout


def _folder(root):
    # Never follow a link left in the container's writable mount on the host.
    found = {}
    for path in Path(root).rglob("*"):
        if path.is_symlink() or not path.is_dir():
            rel = path.relative_to(root).as_posix()
            found[rel] = path.read_bytes() if not path.is_symlink() and path.is_file() else None
    return found


def collect_folder(base, final, reply):
    """Compare folder snapshots, retaining deletions and unreadable replacements as changes."""
    before, after = _folder(base), _folder(final)

    def read(path):
        raw = after.get(path)
        return raw.decode("utf-8-sig", errors="replace") if raw is not None else None

    files, diff = {}, []
    for path in sorted(before.keys() | after.keys()):
        if path in before and path in after and before[path] == after[path]:
            continue
        old = (before.get(path) or b"").decode("utf-8-sig", errors="replace").splitlines()
        new = (read(path) or "").splitlines()
        added = [(i + 1, new[i]) for tag, _, _, start, end in
                 difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
                 if tag in ("insert", "replace") for i in range(start, end)]
        files[path] = {"new": path not in before, "added": added}
        diff.extend(difflib.unified_diff(old, new, "a/" + path, "b/" + path, n=0, lineterm=""))
    m = re.search(r"(?im)^[ \t]*PR TITLE:[ \t]*(.+?)\r?\n\s*PR DESCRIPTION:[ \t]*([\s\S]*)", reply or "")
    return {"branch": "", "commits": [], "files": files, "ticket": "", "read": read,
            "diff": "\n".join(diff), "pr_title": m[1].strip() if m else "", "pr_desc": m[2].strip() if m else ""}


def collect_workspace(ws, start, reply, ticket):
    """Collect changes since start, including uncommitted files and PR text from the final reply.

    Commits run from oldest to newest. Each file records whether it is new and
    the (line number, text) pairs added. The read callback needs the live checkout.
    """
    branch = _git(ws, "branch", "--show-current").strip()
    commits = []
    for h in _git(ws, "rev-list", "--reverse", f"{start}..HEAD").split():
        msg = _git(ws, "log", "-1", "--format=%B", h).rstrip("\n")
        commits.append({"subject": msg.split("\n")[0], "message": msg})
    _git(ws, "add", "-A", "-N", ".")
    files, cur, ln = {}, None, 0
    for line in _git(ws, "diff", "-U0", start).splitlines():
        if line.startswith("diff --git"):
            cur = None
        elif line.startswith("new file mode"):
            newf = True
        elif line.startswith("--- "):
            newf = "/dev/null" in line
        elif line.startswith("+++ "):
            p = line[4:].strip()
            p = p[2:] if p.startswith("b/") else p
            cur = None if p == "/dev/null" else files.setdefault(p, {"new": newf, "added": []})
        elif line.startswith("@@") and cur is not None:
            ln = int(re.search(r"\+(\d+)", line).group(1))
        elif line.startswith("+") and cur is not None:
            cur["added"].append((ln, line[1:]))
            ln += 1
    m = re.search(r"PR TITLE:\s*(.*?)\n+\s*PR DESCRIPTION:\s*(.*)\Z", reply or "", re.S)

    def read(p):
        try:
            with open(f"{ws}/{p}", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    return {"branch": branch, "commits": commits, "files": files, "ticket": str(ticket), "read": read,
            "diff": _git(ws, "diff", start), "pr_title": m.group(1).strip().strip("*`") if m else "",
            "pr_desc": m.group(2).strip() if m else ""}
