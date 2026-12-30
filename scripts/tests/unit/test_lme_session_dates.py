"""LongMemEval ingestion: a conversation must have one date per session.

A missing or extra date fails before any session is written or checkpointed, in
the non-streaming path (``lme_ingestion``) and the per-session streaming path
(``lme_streaming``), for Counterparts and for a backend in dataset order.
"""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from longmemeval import lme_ingestion, lme_streaming  # noqa: E402
from utils.streaming import load_marker_set  # noqa: E402

SESSIONS = [
    [{"role": "user", "content": "session 0"}, {"role": "assistant", "content": "ok"}],
    [{"role": "user", "content": "session 1"}, {"role": "assistant", "content": "ok"}],
]
MATCHING = ["2023/05/18 (Thu) 09:00", "2023/05/19 (Fri) 12:00"]
# The extra date is the latest, so a time sort leaves it until both sessions are written.
MISMATCHED = {"missing": MATCHING[:1], "extra": MATCHING + ["2023/05/20 (Sat) 02:21"]}
FRAMES = ("counterparts", "mem0")
CASES = [(frame, kind) for frame in FRAMES for kind in MISMATCHED]


def _frame(dates):
    return pd.DataFrame([{"haystack_dates": dates, "haystack_sessions": SESSIONS}])


class TestLmeSessionDates(unittest.TestCase):
    def _assert_clear(self, caught, dates):
        message = str(caught.exception)
        self.assertIn("Conversation 0", message)
        self.assertIn(f"haystack_sessions has {len(SESSIONS)} entries", message)
        self.assertIn(f"haystack_dates has {len(dates)}", message)

    def test_ingestion_fails_before_cleanup_or_any_write(self):
        for frame, kind in CASES:
            dates = MISMATCHED[kind]
            with self.subTest(frame=frame, dates=kind):
                records = io.StringIO()
                with mock.patch("client_factory.create_client") as create_client, \
                        mock.patch.object(lme_ingestion, "ingest_session") as ingest, \
                        mock.patch.object(lme_ingestion, "fsync_write_line") as checkpoint:
                    with self.assertRaises(ValueError) as caught:
                        lme_ingestion.ingest_conv(_frame(dates), "v", 0, frame, set(), records, clear=True)
                self._assert_clear(caught, dates)
                create_client.assert_not_called()  # so no existing memory was deleted either
                ingest.assert_not_called()
                checkpoint.assert_not_called()

    def test_streaming_fails_before_any_write_or_checkpoint(self):
        for frame, kind in CASES:
            dates = MISMATCHED[kind]
            with self.subTest(frame=frame, dates=kind):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "added_parts.txt"
                    added = set()
                    with mock.patch.object(lme_streaming, "ingest_session") as ingest:
                        with self.assertRaises(ValueError) as caught:
                            lme_streaming.add_conversation(
                                _frame(dates), 0, frame, "v", object(), "per-session",
                                added_parts_path=path, added_parts=added,
                            )
                    self._assert_clear(caught, dates)
                    ingest.assert_not_called()
                    self.assertEqual(added, set())
                    self.assertFalse(path.exists())

    def test_resume_fails_even_when_every_session_is_checkpointed(self):
        done = {"0_0", "0_1"}
        for frame, kind in CASES:
            dates = MISMATCHED[kind]
            with self.subTest(frame=frame, dates=kind):
                with mock.patch("client_factory.create_client") as create_client:
                    with self.assertRaises(ValueError):
                        lme_ingestion.ingest_conv(_frame(dates), "v", 0, frame, set(done), io.StringIO())
                create_client.assert_not_called()
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "added_parts.txt"
                    path.write_text("0_0\n0_1\n")
                    with self.assertRaises(ValueError):
                        lme_streaming.add_conversation(
                            _frame(dates), 0, frame, "v", object(), "per-session",
                            added_parts_path=path, added_parts=load_marker_set(path),
                        )
                    self.assertEqual(load_marker_set(path), done)

    def test_matching_counts_write_every_session(self):
        for frame in FRAMES:
            with self.subTest(frame=frame):
                with mock.patch("client_factory.create_client"), \
                        mock.patch.object(lme_ingestion, "ingest_session") as ingest, \
                        mock.patch.object(lme_ingestion, "fsync_write_line") as checkpoint:
                    lme_ingestion.ingest_conv(_frame(MATCHING), "v", 0, frame, set(), io.StringIO())
                self.assertEqual(ingest.call_count, 2)
                self.assertEqual([c.args[1] for c in checkpoint.call_args_list], ["0_0", "0_1"])
                with mock.patch.object(lme_streaming, "ingest_session") as ingest:
                    lme_streaming.add_conversation(_frame(MATCHING), 0, frame, "v", object(), "per-session")
                self.assertEqual(ingest.call_count, 2)


if __name__ == "__main__":
    unittest.main()
