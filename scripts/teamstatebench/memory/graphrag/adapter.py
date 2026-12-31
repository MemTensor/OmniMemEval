"""Isolated Microsoft GraphRAG 3.3.0 standard indexes; local-search context is the memory."""

import collections, hashlib, threading, time, os, re, shutil, subprocess, sys, json
from pathlib import Path as P
from _common import api_key, llm_model, emb_model, topk
from teamstatebench.config import MEMORY
from teamstatebench.study_io import write_json
import yaml

SLOTS = threading.BoundedSemaphore(6)


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def initialize(target):
    # The server used a fresh "graphrag init" with exactly these two model arguments.
    from importlib.metadata import version

    if version("graphrag") != "3.3.0":
        raise RuntimeError("Use graphrag==3.3.0")
    from graphrag.cli.initialize import initialize_project_at

    target.mkdir(parents=True)
    initialize_project_at(path=target, force=False, model=llm_model(), embedding_model=emb_model())
    # Check the templates the paper used. No downloaded or pre-built project index.
    check_prompts(target)
    return target


def check_prompts(target):
    expected = {
        "community_report_graph.txt": "28c329ad48eb3ee6ad50e88dd185f0e341c241e09c90327b5a2107d676c802a4",
        "community_report_text.txt": "1622c6e0c6cc4951f5a5e63ea49aa9cf39ecd71a3aecaa5bdd6c2fa209aa455b",
        "extract_graph.txt": "d6686e5b8f9fa583e287a8544e3fda81c1eab5aa777020ac9a2e1cb7c525d4d1",
        "local_search_system_prompt.txt": "52f26f5642a62127245f49ab2e8787a3f143cbb77f74123d834172591f9e9fd5",
        "summarize_descriptions.txt": "4f4e4e14a709fb3579197a79f0fab5b786462fbefb216105da89a692b7fb4018",
    }
    for name, sha in expected.items():
        if hashlib.sha256((target / "prompts" / name).read_bytes()).hexdigest() != sha:
            raise ValueError("Unexpected GraphRAG template: " + name)


class Graph:
    volatile = True

    def __init__(self):
        self.root = P(os.environ["TSB_MEM_DIR"]).resolve()
        self.template = initialize(self.root / "template")
        self.docs = collections.defaultdict(dict)

    def write(self, group_id, session_id, date, messages):
        sid = re.sub(r"-p\d+$", "", session_id)
        assert re.fullmatch("[A-Za-z0-9_.-]+", sid)
        self.docs[group_id].setdefault(sid, []).append(
            "\n".join(m["content"].replace(chr(0), "") for m in messages)
        )

    def query(self, group_id, text):
        w = self.root / group_id
        docs = self.docs[group_id]
        assert docs
        w.mkdir(parents=True, exist_ok=True)
        (w / "input").mkdir(exist_ok=True)
        settings = w / "settings.yaml"
        if not settings.exists():
            src = self.template
            shutil.copytree(src / "prompts", w / "prompts", dirs_exist_ok=True)
            cfg = yaml.safe_load((src / "settings.yaml").read_text())
            for which in ["completion", "embedding"]:
                v = cfg[which + "_models"]["default_" + which + "_model"]
                v.update(api_base=os.environ["TSB_BASE_URL"], api_key="${GRAPHRAG_API_KEY}")
                v["retry"].update(max_retries=5)
            cfg.update(concurrent_requests=10)
            # GraphRAG 3.3.0 defaults to 3072 even when initialized with the small encoder.
            cfg["vector_store"]["vector_size"] = MEMORY["embedding_dimensions"]
            cfg["chunking"].update(size=3072, overlap=100)
            cfg["extract_graph"].update(
                max_gleanings=0,
                entity_types=["organization", "person", "project", "software", "file", "task", "event"],
            )
            cfg["local_search"].update(top_k_entities=topk())
            settings.write_text(yaml.safe_dump(cfg, sort_keys=False))
        assert {p.stem for p in (w / "input").glob("*.txt")} <= set(docs)
        pre = {}
        for sid, parts in docs.items():
            a = w / "input" / (sid + ".txt")
            v = "\n".join(parts)
            pre[sid] = digest(v)
            if not a.exists():
                a.write_text(v)
            else:
                assert digest(a.read_bytes().decode("utf-8")) == pre[sid]
        key = digest(json.dumps([pre, text], sort_keys=True))
        req = w / (key + ".request.json")
        out = w / (key + ".response.json")
        write_json(req, dict(query=text, history=pre))
        with SLOTS:
            for i in range(3):
                if out.is_file():
                    break
                print("GRAPH_INDEX", group_id, key[:12], len(pre), i, flush=True)
                with (w / (key + ".worker.log")).open("a") as log:
                    cmd = [
                        sys.executable,
                        "-uB",
                        str(P(__file__).resolve().parents[1] / "_study/graph_worker.py"),
                        str(w),
                        key,
                    ]
                    proc = subprocess.run(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=w,
                        timeout=21600,
                        env=dict(os.environ, GRAPHRAG_API_KEY=api_key()),
                    )
                if proc.returncode == 0 and out.exists():
                    break
                print("GRAPH_INDEX_RETRY", group_id, key[:12], i, proc.returncode, flush=True)
                time.sleep(10 * (i + 1))
        if not out.exists():
            raise RuntimeError("GraphRAG failed. Inspect " + str(w / (key + ".worker.log")))
        res = json.loads(out.read_text())
        assert res["key"] == key and res["answer"].strip() and digest(res["answer"]) == res["sha256"]
        print("GRAPH_READY", group_id, len(pre), res["sizes"], flush=True)
        return res["answer"]


def create():
    return Graph()
