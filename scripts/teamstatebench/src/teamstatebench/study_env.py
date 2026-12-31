"""Compare prepared, external benchmark inputs with the study's initial files."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from . import data, runner
from .study_io import checksum


def input_errors(root, timelines):
    records = json.loads((Path(root) / "environments/paper_inputs.json").read_bytes())
    workspaces = {data.workspace(t) for t in timelines}
    env = Path(runner.ENV)
    errors = []

    def check_git(folder, ref, expected):
        if not (folder / ".git").is_dir():
            errors.append(f"Missing git checkout {folder}")
            return

        def git(*args):
            return subprocess.check_output(["git", "-C", str(folder), *args], text=True,
                                           env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).strip()

        if git("rev-parse", ref) != expected or git("status", "--porcelain", "-uno"):
            errors.append(f"Wrong {ref} or tracked changes in {folder}")

    for file, sha in records["files"].items():
        if file.startswith("db/"):
            if "db" not in workspaces:
                continue
            path = runner.db_file(runner.DB_PATH, Path(file).name)
        elif {"db", "snapshot"} & workspaces:
            path = env / file
        else:
            continue
        if not path.is_file() or checksum(path) != sha:
            errors.append(f"Missing or different file {path}. Expected SHA-256 {sha}")

    for repo in sorted({t["repo"] for t in timelines if data.workspace(t) == "repo"}):
        check_git(env / "repos" / repo, "HEAD", records["repositories"][repo])
    ids = {t["slots"][s]["instance_id"] for t in timelines if data.workspace(t) == "snapshot"
           for s in t["tests"]}
    for iid in sorted(ids):
        check_git(env / "snap" / iid, "HEAD^{tree}", records["snapshot_trees"][iid])
    return errors
