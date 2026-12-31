"""Offline tests for the Cortex client. Small stand-in programs play cortex and Claude Code, so neither is needed."""
import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from client_factory.cortex_client import CortexClient, _parts
from client_factory.registry import SUPPORTED_LIBS, create_client
from utils.ingest_helpers import inject_time, session_id_kwargs
from utils.search_helpers import dispatch_search
from utils.streaming import delete_user_data

# `object add` keeps the file, `embed` counts, `context-pack` returns the lines that share a word with the query.
CORTEX = textwrap.dedent(r'''
    #!PYTHON
    import json, os, pathlib, sys
    args = sys.argv[1:]
    data = pathlib.Path(os.environ["CORTEX_DATA_DIR"]); data.mkdir(exist_ok=True)
    with (data / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"args": args, "secrets": [k for k in os.environ if k.endswith("API_KEY")]}) + "\n")
    after = lambda name: args[args.index(name) + 1]
    report = {}
    if args[1:3] == ["object", "add"]:
        with (data / (after("--workspace-id") + ".jsonl")).open("a") as f:
            f.write(pathlib.Path(after("--file")).read_text())
    if args[1:3] == ["object", "context-pack"]:
        file = data / (after("--workspace-id") + ".jsonl")
        words = {w.strip("?.,").lower() for w in after("--query").split()}
        rows = [json.loads(l) for l in file.read_text().splitlines()] if file.exists() else []
        text = "\n".join(r["text"] for r in rows if words & {w.strip("?.,").lower() for w in r["text"].split()})
        report = {"context": text[:int(after("--max-context-chars"))], "search_mode": "session_rank_semantic" if "--semantic" in args else "session_rank"}
    print(json.dumps({"report": report}))
''').lstrip()

# Asks for one more search the first time, then answers with what it was told.
CLAUDE = textwrap.dedent(r'''
    #!PYTHON
    import json, pathlib, sys
    system = pathlib.Path(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read_text()
    for n, line in enumerate(sys.stdin):
        text = json.loads(line)["message"]["content"][0]["text"]
        said = "SEARCH: teal" if n == 0 else ("FITS: likes teal\nADVICE: none" if "FITS:" in system else "Because of this.\nANSWER: teal\nEVIDENCE: " + str("teal curtains" in text))
        if "ANSWER: \"." in system and n:
            said = "Because of this.\nANSWER: teal"
        print(json.dumps({"type": "result", "result": said, "modelUsage": {"stand-in": {}}}), flush=True)
''').lstrip()


class TestCortexClient(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.copy()
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        for name, text in (("cortex", CORTEX), ("claude", CLAUDE)):
            file = root / name
            file.write_text(text.replace("PYTHON", sys.executable, 1))
            file.chmod(file.stat().st_mode | stat.S_IXUSR)
        for key in [k for k in os.environ if k.startswith("CORTEX_")]:
            del os.environ[key]
        os.environ.update(CORTEX_PROGRAM=str(root / "cortex"), CORTEX_WORK_DIR=str(root / "work"), CORTEX_BRIEFER_PROGRAM=str(root / "claude"), ANSWER_API_KEY="secret")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        self._tmp.cleanup()

    def filled(self, user="u1"):
        client = create_client("cortex")
        messages = [{"role": "user", "content": "I painted the kitchen teal."}, {"role": "assistant", "content": "Nice: teal curtains would fit."}]
        client.add(messages, user, session_key="s1")
        return client

    def calls(self, client, user="u1"):
        return [json.loads(l) for l in (client.place(user) / "data/calls.jsonl").read_text().splitlines()]

    def test_registered_with_time_and_session(self):
        self.assertIn("cortex", SUPPORTED_LIBS)
        self.assertIsInstance(create_client("cortex"), CortexClient)
        self.assertEqual(session_id_kwargs("cortex", "s1"), {"session_key": "s1"})
        from datetime import datetime, timezone
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(inject_time(messages, datetime(2024, 1, 2, tzinfo=timezone.utc), "cortex"), {})
        self.assertTrue(messages[0]["chat_time"].startswith("2024-01-02"))

    def test_add_is_not_stored_twice_and_sees_no_key(self):
        client = self.filled()
        self.filled()
        calls = self.calls(client)
        self.assertEqual(sum(c["args"][1:3] == ["object", "add"] for c in calls), 2)
        self.assertFalse(any(c["secrets"] for c in calls))

    def test_search_returns_both_sides_and_keeps_users_apart(self):
        client = self.filled()
        context, _, answer, raw = dispatch_search("cortex", client, "Which teal?", "u1", 20, question_date="2024/05/30 (Thu) 10:00")
        self.assertIn("painted the kitchen teal", context)
        self.assertIn("teal curtains", raw)
        self.assertIsNone(answer)
        self.assertIn("2024-05-30", self.calls(client)[-1]["args"])
        self.assertEqual(client.search("Which teal?", "u2"), [])

    def test_vectors_can_wait_for_the_first_search(self):
        os.environ["CORTEX_EMBED_AT"] = "search"
        client = self.filled()
        embeds = lambda: sum(c["args"][1:3] == ["object", "embed"] for c in self.calls(client))
        self.assertEqual(embeds(), 0)
        client.search("teal", "u1")
        client.search("teal", "u1")
        self.assertEqual(embeds(), 1)

    def test_briefer_modes(self):
        os.environ["CORTEX_BRIEFER"] = "claude"
        client = self.filled()
        self.assertIn("EVIDENCE: True", client.search("Which color?", "u1")[0])  # the second look found the curtains
        os.environ["CORTEX_BRIEFER_MODE"] = "answer"
        context, _, answer, _ = dispatch_search("cortex", create_client("cortex"), "Which color?", "u1", 20)
        self.assertEqual(answer, "teal")
        self.assertIn("Because of this", context)
        os.environ["CORTEX_BRIEFER_MODE"] = "profile"
        self.assertTrue(create_client("cortex").search("Which color?", "u1")[0].startswith("FITS:"))

    def test_long_messages_and_long_sessions_are_split(self):
        text = "line one\n" * 300 + "é" * 3000
        parts = [p for _, p in _parts(text, 1000)]
        self.assertEqual("".join(parts), text)
        self.assertLessEqual(max(len(p.encode()) for p in parts), 1000)
        os.environ["CORTEX_DOC_MESSAGES"] = "2"
        client = create_client("cortex")
        client.add([{"role": "user", "content": f"note {n}"} for n in range(5)], "long", session_key="s")
        self.assertEqual(sum(c["args"][1:3] == ["object", "add"] for c in self.calls(client, "long")), 3)

    def test_odd_characters_are_escaped(self):
        client = create_client("cortex")
        client.add([{"role": "user", "content": "a\ufeffb\x85c"}], "odd", session_key="s")
        raw = next(client.place("odd").glob("*-user.jsonl")).read_text(encoding="utf-8")
        self.assertNotIn("\ufeff", raw)
        self.assertTrue(json.loads(raw)["text"].endswith("a\ufeffb\x85c"))

    def test_delete_through_the_harness_removes_one_user_only(self):
        client = self.filled("u1")
        self.filled("u2")
        self.assertEqual(delete_user_data("cortex", client, "u1"), (True, None))
        self.assertFalse(client.place("u1").exists())
        self.assertEqual(client.search("teal", "u1"), [])
        self.assertIn("painted the kitchen teal", client.search("Which teal?", "u2")[0])

    def test_deleting_an_absent_store_is_safe_and_repeatable(self):
        client = self.filled("u2")
        self.assertEqual(delete_user_data("cortex", client, "never-stored"), (True, None))
        self.filled("u1")
        for _ in range(3):
            self.assertEqual(delete_user_data("cortex", client, "u1"), (True, None))
        self.assertFalse(client.place("u1").exists())
        self.assertIn("painted the kitchen teal", client.search("Which teal?", "u2")[0])

    def test_a_failed_delete_is_reported_and_leaves_the_other_user_alone(self):
        client = self.filled("u1")
        self.filled("u2")
        kept = sorted(p.name for p in client.place("u1").iterdir())
        with mock.patch("os.unlink", side_effect=PermissionError(13, "Permission denied")):
            with self.assertRaises(PermissionError):
                delete_user_data("cortex", client, "u1")
            ok, error = delete_user_data("cortex", client, "u1", skip_errors=True)
            self.assertFalse(ok)
            self.assertIn("Permission denied", error)
        self.assertEqual(sorted(p.name for p in client.place("u1").iterdir()), kept)  # nothing was reported as deleted, and nothing was
        self.assertIn("painted the kitchen teal", client.search("Which teal?", "u2")[0])
        self.assertEqual(delete_user_data("cortex", client, "u1"), (True, None))  # once the fault is gone
        self.assertEqual(client.search("teal", "u1"), [])
        self.assertIn("painted the kitchen teal", client.search("Which teal?", "u2")[0])

    def test_a_store_that_is_still_there_after_delete_is_an_error(self):
        client = self.filled("u1")
        with mock.patch("shutil.rmtree", side_effect=FileNotFoundError(2, "a file went while the folder was read")):
            with self.assertRaisesRegex(OSError, "could not be deleted"):
                delete_user_data("cortex", client, "u1")
        self.assertIn("painted the kitchen teal", client.search("Which teal?", "u1")[0])

    def test_program_failure(self):
        client = self.filled()
        Path(os.environ["CORTEX_PROGRAM"]).write_text(f"#!{sys.executable}\nimport sys; print('no'); sys.exit(3)\n")
        with self.assertRaisesRegex(RuntimeError, "ended with 3"):
            client.add([{"role": "user", "content": "x"}], "u3", session_key="s")


if __name__ == "__main__":
    unittest.main()
