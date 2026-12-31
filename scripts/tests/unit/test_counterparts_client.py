"""Unit tests for the Counterparts client: configuration, registration, add/search/delete, user isolation
and failures.

The bun bridge is replaced by a small Python stand-in with the same three commands (run as
``<python> src/bridge.ts ...``), so these tests run offline and need neither bun nor a store.
"""

import json
import os
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from client_factory.registry import SUPPORTED_LIBS, create_client

STAND_IN = textwrap.dedent('''
    import json, os, shutil, sys
    cmd = sys.argv[1]
    d = sys.argv[sys.argv.index("--dir") + 1]
    path = os.path.join(d, "turns.json")
    if cmd == "add":
        req = json.load(sys.stdin)
        if req["turns"][0]["text"] == "FAIL":
            print("writer gave no usable JSON", file=sys.stderr)
            sys.exit(1)
        os.makedirs(d, exist_ok=True)
        rows = json.load(open(path)) if os.path.exists(path) else []
        rows.append(req)
        json.dump(rows, open(path, "w"))
        print(json.dumps({"ok": True, "session": req["session_key"]}))
    elif cmd == "search":
        req = json.load(sys.stdin)
        q = req["query"]
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "searches.jsonl"), "a") as log:
            log.write(json.dumps(req) + "\\n")
        if q == "FAIL":
            sys.exit(2)
        top_k = int(sys.argv[sys.argv.index("--top-k") + 1])
        rows = json.load(open(path)) if os.path.exists(path) else []
        hits = [f"{r['chat_time']} {t['speaker']}: {t['text']}" + (f" [{t['blip_caption']}]" if t.get("blip_caption") else "")
                for r in rows for t in r["turns"] if q in t["text"]]
        print(json.dumps({"ok": True, "text": "\\n".join(hits[:top_k]), "ids": [], "pages": 1}))
    elif cmd == "delete":
        shutil.rmtree(d, ignore_errors=True)
        print(json.dumps({"ok": True}))
''')


class TestCounterpartsClient(unittest.TestCase):
    def setUp(self):
        self.bridge = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.bridge, "src"))
        with open(os.path.join(self.bridge, "src", "bridge.ts"), "w", encoding="utf-8") as f:
            f.write(STAND_IN)
        self._saved = {k: os.environ.get(k) for k in ("COUNTERPARTS_BRIDGE", "COUNTERPARTS_STATE_DIR", "COUNTERPARTS_BUN", "COUNTERPARTS_WRITER")}
        os.environ["COUNTERPARTS_BRIDGE"] = self.bridge
        os.environ["COUNTERPARTS_STATE_DIR"] = tempfile.mkdtemp()
        os.environ["COUNTERPARTS_BUN"] = sys.executable

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _session(self, text, caption=None):
        m = {"role": "user", "name": "Caroline", "content": f"Caroline: {text}"}
        if caption:
            m["image_caption"] = caption
        return [m, {"role": "assistant", "name": "Melanie", "content": "Melanie: Nice!"}]

    def test_registered(self):
        self.assertIn("counterparts", SUPPORTED_LIBS)

    def test_missing_configuration_fails_clearly(self):
        del os.environ["COUNTERPARTS_BRIDGE"]
        with self.assertRaisesRegex(ValueError, "COUNTERPARTS_BRIDGE"):
            create_client("counterparts")

    def test_add_then_search(self):
        client = create_client("counterparts")
        client.add(self._session("I went to a support group", caption="a rainbow flag"), "u1",
                   speakers=("Caroline", "Melanie"), session_key="session_1", chat_time="2023-05-08T13:56:00+00:00")
        found = client.search("support group", "u1", top_k=20)
        self.assertIn("Caroline: I went to a support group", found)
        self.assertIn("a rainbow flag", found)
        self.assertIn("2023-05-08", found)

    def test_users_are_isolated_and_delete_is_per_user(self):
        client = create_client("counterparts")
        client.add(self._session("I paint lakes"), "u1", speakers=("Caroline", "Melanie"), session_key="session_1")
        client.add(self._session("I paint lakes"), "u2", speakers=("Caroline", "Melanie"), session_key="session_1")
        client.delete("u1")
        self.assertEqual(client.search("paint", "u1"), "")
        self.assertIn("paint", client.search("paint", "u2"))

    def test_speakers_default_from_names(self):
        client = create_client("counterparts")
        client.add(self._session("hello"), "u3", session_key="session_1")
        with open(os.path.join(os.environ["COUNTERPARTS_STATE_DIR"], "u3", "turns.json")) as f:
            self.assertEqual(json.load(f)[0]["speaker_a"], "Caroline")

    def test_failures_raise(self):
        client = create_client("counterparts")
        with self.assertRaisesRegex(RuntimeError, "add failed"):
            client.add(self._session("FAIL"), "u1", speakers=("Caroline", "Melanie"), session_key="session_1")
        with self.assertRaisesRegex(RuntimeError, "search failed"):
            client.search("FAIL", "u1")

    def test_beam_sessions_each_get_their_own_key_and_date(self):
        """BEAM ingestion, as run_beam_eval.sh calls it: each session reaches the bridge under its own
        session_key (not "session_0" for all, which the bridge would skip as already written), dated by its
        time_anchor through chat_time, with the user and assistant roles as the speakers."""
        from datetime import datetime, timezone
        from beam.beam_ingestion import ingest_session
        from utils.ingest_helpers import session_id_kwargs

        self.assertEqual(session_id_kwargs("counterparts", "s"), {"session_key": "s"})
        client = create_client("counterparts")
        user = "beam_exp_user_v_1"
        days = (datetime(2024, 3, 15, tzinfo=timezone.utc), datetime(2024, 4, 5, tzinfo=timezone.utc))
        for i, day in enumerate(days):
            msgs = [
                {"role": "user", "content": f"question {i} ->-> {i + 1},1", "time_anchor": day.strftime("%B-%d-%Y")},
                {"role": "assistant", "content": f"answer {i}", "time_anchor": "None"},
            ]
            ingest_session(client, msgs, "counterparts", user, f"{user}_session_{i}", day)
        with open(os.path.join(os.environ["COUNTERPARTS_STATE_DIR"], user, "turns.json")) as f:
            rows = json.load(f)
        self.assertEqual([r["session_key"] for r in rows], [f"{user}_session_0", f"{user}_session_1"])
        self.assertEqual([r["chat_time"] for r in rows], ["2024-03-15T00:00:00+00:00", "2024-04-05T00:00:00+00:00"])
        self.assertEqual([t["speaker"] for t in rows[0]["turns"]], ["user", "assistant"])
        self.assertEqual(rows[1]["turns"][1]["text"], "answer 1")

    def test_lme_sessions_go_in_time_order_with_their_own_keys_and_dates(self):
        """LongMemEval ingestion, as run_lme_eval.sh calls it: a haystack out of time order reaches the bridge
        in time order (ties keep dataset order), each session under its dataset index's key, dated by its
        haystack date through chat_time, with user and assistant as the speakers and the text unchanged."""
        import pandas as pd
        from longmemeval.lme_ingestion import ingest_conv

        os.environ["COUNTERPARTS_WRITER"] = "lme"
        df = pd.DataFrame([{
            "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/18 (Thu) 09:00", "2023/05/20 (Sat) 02:21"],
            "haystack_sessions": [
                [{"role": "user", "content": "third"}, {"role": "assistant", "content": "ok", "has_answer": True}],
                [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}],
                [{"role": "user", "content": "fourth"}, {"role": "assistant", "content": ""}],
            ],
        }])
        with tempfile.TemporaryFile("a+") as records:
            ingest_conv(df, "v", 0, "counterparts", set(), records)
            records.seek(0)
            self.assertEqual(records.read().split(), ["0_1", "0_0", "0_2"])
        user = "lme_exper_user_v_0"
        with open(os.path.join(os.environ["COUNTERPARTS_STATE_DIR"], user, "turns.json")) as f:
            rows = json.load(f)
        self.assertEqual([r["session_key"] for r in rows],
                         [f"{user}_lme_exper_session_{i}" for i in (1, 0, 2)])
        self.assertEqual([r["chat_time"] for r in rows],
                         ["2023-05-18T09:00:00+00:00", "2023-05-20T02:21:00+00:00", "2023-05-20T02:21:00+00:00"])
        self.assertEqual([[t["speaker"] for t in r["turns"]] for r in rows], [["user", "assistant"]] * 2 + [["user"]])
        self.assertEqual(rows[1]["turns"][0]["text"], "third")

    def test_lme_search_sends_the_question_date_only_in_lme_mode(self):
        """lme_search.py passes question_date to the dispatch; the client gives it to the bridge as the clock
        in LME mode only, so LoCoMo, BEAM and HaluMem searches send what they sent before."""
        from utils.search_helpers import dispatch_search

        client = create_client("counterparts")
        log = os.path.join(os.environ["COUNTERPARTS_STATE_DIR"], "u1", "searches.jsonl")
        dispatch_search("counterparts", client, "q", "u1", 20, question_date="2023/05/30 (Tue) 23:40")
        os.environ["COUNTERPARTS_WRITER"] = "lme"
        dispatch_search("counterparts", client, "q", "u1", 20, question_date="2023/05/30 (Tue) 23:40")
        dispatch_search("counterparts", client, "q", "u1", 20)
        with open(log) as f:
            sent = [json.loads(line) for line in f]
        self.assertEqual(sent, [{"query": "q"}, {"query": "q", "question_date": "2023/05/30 (Tue) 23:40"}, {"query": "q"}])

    def test_unsupported_user_ids_are_refused_before_the_bridge_runs(self):
        """Ids that a character map or a case-insensitive filesystem could merge with another id are refused,
        for add, search and delete, before any store is touched."""
        client = create_client("counterparts")
        state = os.environ["COUNTERPARTS_STATE_DIR"]
        for bad in ("..", ".", "", "a/b", "a:b", "a b", "CaseUser", "u1/../u2", "-x", "u1.", "x" * 201):
            with self.subTest(user_id=bad):
                with self.assertRaisesRegex(ValueError, "unsupported user_id"):
                    client.add(self._session("hello"), bad, speakers=("Caroline", "Melanie"), session_key="s")
                with self.assertRaisesRegex(ValueError, "unsupported user_id"):
                    client.search("hello", bad)
                with self.assertRaisesRegex(ValueError, "unsupported user_id"):
                    client.delete(bad)
        self.assertEqual(os.listdir(state), [])

    def test_accepted_ids_map_to_themselves(self):
        """The ids the harness builds are stored under their own names, so run store paths are unchanged."""
        from client_factory.counterparts_client import _safe_user

        for ok in ("locomo_exp_user_0_speaker_a_v1", "beam_exp_user_om19-beam-048_1",
                   "hm_exp_user_v_6106afc1-6ad6-c821-3f0f-b491e3e0b833", "lme_exper_user_v_0", "u1.2"):
            with self.subTest(user_id=ok):
                self.assertEqual(_safe_user(ok), ok)

    def test_delete_through_the_harness_removes_one_user_only(self):
        from utils.streaming import delete_user_data

        client = create_client("counterparts")
        for user in ("u1", "u1_", "u1.2", "u10"):
            client.add(self._session("I paint lakes"), user, speakers=("Caroline", "Melanie"), session_key="session_1")
        self.assertEqual(delete_user_data("counterparts", client, "u1"), (True, None))
        self.assertEqual(client.search("paint", "u1"), "")
        for user in ("u1_", "u1.2", "u10"):
            self.assertIn("paint", client.search("paint", user))

    def test_delete_failure_and_timeout_raise(self):
        import subprocess

        client = create_client("counterparts")
        with open(os.path.join(self.bridge, "src", "bridge.ts"), "w", encoding="utf-8") as f:
            f.write("import sys, time\nif sys.argv[1] == 'delete': sys.exit(3)\ntime.sleep(5)\n")
        with self.assertRaisesRegex(RuntimeError, "delete failed"):
            client.delete("u1")
        client._timeout = 0.5
        with self.assertRaises(subprocess.TimeoutExpired):
            client.search("x", "u1")

    def test_locomo_session_is_added_once_to_speaker_a_with_time_and_captions(self):
        """LoCoMo ingestion: one add per session, to the speaker-A store, both speakers' turns in order with the
        session time and the shared photo's caption; speaker B's store gets nothing."""
        from locomo.locomo_ingestion import ingest_session

        client = create_client("counterparts")
        meta = {"session_date": "1:56 pm on 8 May, 2023", "conv_idx": 0, "session_key": "session_1",
                "speaker_a": "Caroline", "speaker_b": "Melanie",
                "speaker_a_user_id": "u_a", "speaker_b_user_id": "u_b"}
        session = [{"speaker": "Caroline", "text": "Look at this!", "blip_caption": "a rainbow flag"},
                   {"speaker": "Melanie", "text": "Nice!"}]
        ingest_session(client, session, "counterparts", meta)
        state = os.environ["COUNTERPARTS_STATE_DIR"]
        self.assertEqual(os.listdir(state), ["u_a"])
        with open(os.path.join(state, "u_a", "turns.json")) as f:
            rows = json.load(f)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["speaker_a"], rows[0]["speaker_b"], rows[0]["session_key"]),
                         ("Caroline", "Melanie", "session_1"))
        self.assertTrue(rows[0]["chat_time"].startswith("2023-05-08T13:56"))
        self.assertEqual(rows[0]["turns"], [{"speaker": "Caroline", "text": "Look at this!", "blip_caption": "a rainbow flag"},
                                            {"speaker": "Melanie", "text": "Nice!"}])

    def test_env_template_has_placeholders_only_and_the_reported_settings(self):
        from pathlib import Path

        from dotenv import dotenv_values

        template = Path(__file__).resolve().parents[3] / "env_examples/.env.counterparts"
        values = dict(dotenv_values(template, interpolate=False))
        for key, value in values.items():
            if key.endswith(("_KEY", "_BRIDGE", "_STATE_DIR")):
                with self.subTest(key=key):
                    self.assertRegex(value, r"^<[A-Z_]+>$")
        self.assertEqual(values["COUNTERPARTS_WRITER_MODEL"], "claude-opus-5-5")
        self.assertEqual(values["COUNTERPARTS_WRITER_TRANSPORT"], "claude-p")
        self.assertEqual((values["ANSWER_MODEL"], values["EVAL_MODEL"], values["TOPK"]),
                         ("gpt-4.1-mini-2025-04-14", "gpt-4o-mini-2024-07-18", "20"))
        # Every Counterparts setting of the reported runs (paths aside) is in the template: the
        # LoCoMo run's as active lines, the BEAM, HaluMem and LongMemEval runs' in that benchmark's commented block.
        reported = {
            "LoCoMo": {"COUNTERPARTS_WRITER_MODEL": "claude-opus-5-5", "COUNTERPARTS_WRITER_TRANSPORT": "claude-p"},
            "BEAM": {"COUNTERPARTS_WRITER": "beam", "COUNTERPARTS_LIVE_WRITES": "on", "COUNTERPARTS_TIMEOUT": "21600",
                     "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1"},
            "HaluMem": {"COUNTERPARTS_WRITER": "beam", "COUNTERPARTS_LIVE_WRITES": "on", "COUNTERPARTS_PERSON_LINES": "on",
                        "COUNTERPARTS_OWNER_NAMES": "<PATH_TO_OWNER_NAMES_JSON>", "COUNTERPARTS_KEEP_EMPTY_PAGE": "on",
                        "COUNTERPARTS_TIMEOUT": "21600", "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1"},
            "LongMemEval-S": {"COUNTERPARTS_WRITER": "lme", "COUNTERPARTS_WRITER_MODEL": "claude-opus-5-6",
                              "COUNTERPARTS_SEARCH_AGAIN": "3", "COUNTERPARTS_SEARCH_MODEL": "claude-opus-5-6",
                              "COUNTERPARTS_TIMEOUT": "21600", "COUNTERPARTS_REQUIRE_EXPLICIT_DIR": "1"},
        }
        blocks, current = {}, None
        for raw in template.read_text(encoding="utf-8").splitlines():
            if raw.startswith("# ---"):
                current = next((b for b in ("BEAM", "HaluMem", "LongMemEval-S") if f"{b} only" in raw), None)
                continue
            if current and raw.startswith("# COUNTERPARTS_"):
                key, _, rest = raw[2:].partition("=")
                blocks.setdefault(current, {})[key] = rest.split("#")[0].strip().strip('"')
        for bench, settings in reported.items():
            got = values if bench == "LoCoMo" else blocks.get(bench, {})
            for key, value in settings.items():
                with self.subTest(bench=bench, key=key):
                    self.assertEqual(got.get(key), value)

if __name__ == "__main__":
    unittest.main()
