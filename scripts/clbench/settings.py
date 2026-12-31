"""The fixed experiment profile. Supply credentials only at run time."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor/benchmark"
sys.path.insert(0, str(VENDOR))
load_dotenv(ROOT / ".env", interpolate=False)
os.environ.update(
    LITELLM_LOCAL_MODEL_COST_MAP="True",
    LITELLM_TELEMETRY="False",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
if not __debug__:
    raise RuntimeError("请关闭 -O 和 PYTHONOPTIMIZE，以启用轨迹和版本校验")
REV = "66f2fb786d60a2a2d13944ba182982a5064f9801"
BENCH = "5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26"
VERSION = "2.1.333"
models = {"ds": "deepseek-v4.1-flash-1017", "luna": "gpt-6-luna"}
labels = {
    "none": "无记忆",
    "full": "完整项目记忆",
    "native": "原生记忆",
}
BASE = {m: os.getenv(m.upper() + "_BASE", "").strip().rstrip("/") for m in models}
KEY = {m: os.getenv(m.upper() + "_KEY", "").strip() for m in models}
binary = os.getenv("CLAUDE_BIN", "").strip() or shutil.which("claude") or "bin/claude"
CLAUDE = (ROOT / Path(binary).expanduser()).resolve()
S = ROOT / "state/product"
DATA = VENDOR / "data/database_exploration"
DB = {
    "products.db": "edf8ee80ff125de0bfd6c37a1d185efa9e3037ce28eb1bd1d32ae0829bd264a6",
    "products_drifted.db": "a53d523f70604be0e4328f3722417895250ac35e1127cc504b609576aee70fad",
}


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def rows(p):
    if not p.exists():
        return []
    with p.open("rb") as fp:
        return [json.loads(line) for line in fp if line.endswith(b"\n")]


def save(f, x):
    tmp = f.with_name(f.name + ".tmp" + str(os.getpid()))
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(f)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


kinds = {"icl": "ICLSystem", "codex": "Codex", "claude": "Claude Code"}
versions = {"icl": "litellm_chat", "codex": "0.154.0", "claude": VERSION}
pairs = [
    (h, a)
    for h in kinds
    for a in (("none", "native", "full") if h == "claude" else ("none", "full"))
]
CODEX = (ROOT / Path(os.getenv("CODEX_BIN") or "bin/codex").expanduser()).resolve()


def path_for(batch, h, m, a, i):
    return batch / (("" if h == "icl" else h + "-") + f"{m}-{a}-r{i}")


def config_for(h, m, a, i):
    nat = a == "native"
    cfg = dict(
        arm=a,
        harness=h,
        version=versions[h],
        model=models[m],
        benchmark=BENCH,
        memos=REV if a == "full" else None,
        embedding="bge-m3" if a == "full" else None,
        run_index=i,
        seed=42,
        schedule="default",
        limit=15,
        reset_between_instances=True,
        native_memory=nat,
        project_memory=a == "full",
        omit_on_retrieval=[],
        client_hashes={f.name: sha(f) for f in ROOT.glob("*.py")},
        base_hash=hashlib.sha256(BASE[m].encode()).hexdigest(),
    )
    if nat:
        cfg.update(
            enable_tool_search=False,
            retain="memory directory only",
            previous_verdict=True,
            manual_memory_prompt=a == "native",
            tool_round_limit=32,
        )
    return cfg
