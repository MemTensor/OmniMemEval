"""MemoryArena API MemoRAG for a growing timeline. All history partitions are queried."""

import collections, os, hashlib, json, pathlib
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
import tiktoken
from _study.memorag.arena_memo import MemoRAG, Memory
from _common import llm_model, emb_model, topk

DS, EMB = llm_model(), emb_model()
from teamstatebench.study_io import write_json


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()


class Adapter:
    volatile = True

    def __init__(self):
        self.client = OpenAI(
            base_url=os.environ["TSB_BASE_URL"],
            api_key=os.environ["TSB_API_KEY"],
            timeout=520,
            max_retries=3,
        )
        self.root = pathlib.Path(os.environ["TSB_MEM_DIR"])
        self.docs = collections.defaultdict(list)
        self.rag = {}
        self.enc = tiktoken.get_encoding("o200k_base")
        self.jobs = ThreadPoolExecutor(24)

    def close(self):
        self.jobs.shutdown(wait=True)

    def write(self, group_id, session_id, date, messages):
        self.docs[group_id].append("\n".join(m["content"].replace(chr(0), "") for m in messages))

    def query(self, group_id, text):
        assert self.docs[group_id]
        folder = self.root / group_id
        data = "\n\n".join(self.docs[group_id])
        sha = digest(data)
        qid = digest(sha + "|" + text)
        receipt = folder / "queries" / (qid + ".json")
        if receipt.exists():
            return json.loads(receipt.read_text())["answer"]
        if group_id not in self.rag:
            self.rag[group_id] = MemoRAG(
                mem_model_name_or_path=DS,
                ret_model_name_or_path=EMB,
                retrieval_chunk_size=2048,
                api_client=self.client,
                ret_hit=3,
            )
        m = self.rag[group_id]
        # Split only the clue generator's input. No dropped prefix and no truncation of the search corpus.
        tokens = self.enc.encode_ordinary(data)
        spans = []
        lo = 0
        while lo < len(tokens):
            hi = min(lo + 96000, len(tokens))
            while True:
                try:
                    piece = self.enc.decode(tokens[lo:hi], errors="strict")
                    break
                except UnicodeDecodeError:
                    hi -= 1
            assert hi > lo
            spans.append(piece)
            lo = hi
        assert "".join(spans) == data

        def clue(args):
            i, block, mode = args
            dest = folder / "clues" / (qid + "-" + str(i) + "-" + mode + ".json")
            if dest.exists():
                return json.loads(dest.read_text())["value"]
            mem = Memory(DS, api_client=self.client)
            mem.memorize(block)
            try:
                val = getattr(mem, mode)(text)
            except Exception as exc:
                if getattr(exc, "status_code", 0) == 400 and len(block) > 64000:
                    mid = len(block) // 2
                    val = "\n".join(
                        clue((str(i) + x, b, mode)) for x, b in [("a", block[:mid]), ("b", block[mid:])]
                    )
                else:
                    raise
            write_json(dest, dict(value=val, block_sha256=digest(block)))
            return val

        jobs = [
            self.jobs.submit(clue, (i, b, kind))
            for kind in ("recall", "rewrite")
            for i, b in enumerate(spans)
        ]
        m.memorize(data)
        replies = [j.result() for j in jobs]
        n = len(spans)
        assert any(x.strip() for x in replies), "empty memory responses"
        q, _ = m._prepare_retrieval_query(text, "\n".join(replies[:n]), "\n".join(replies[n:]), False)
        ans = m._retrieve(q)
        # Same top-12 budget as the original two raw-history retrievers.
        indices = sorted(set(m.retriever.I.ravel().tolist()))
        assert len(indices) == len(ans)
        if len(indices) > topk():
            score = collections.Counter()
            for row in m.retriever.I:
                for rank, j in enumerate(row):
                    score[int(j)] += 1 / (61 + rank)
            indices = sorted(sorted(indices, key=lambda i: (-score[i], i))[:topk()])
            ans = [m.retrieval_corpus[i].strip() for i in indices]
        value = "\n".join(ans)
        assert value.strip()
        write_json(
            receipt,
            dict(
                prefix_sha256=sha,
                question=digest(text),
                history_tokens=len(tokens),
                partitions=n,
                queries=len(q),
                chunks=len(m.retrieval_corpus),
                indices=indices,
                answer=value,
                sha256=digest(value),
            ),
        )
        print("MEMO_READY", group_id, len(tokens), n, len(q), len(indices), flush=True)
        return value


def create():
    return Adapter()
