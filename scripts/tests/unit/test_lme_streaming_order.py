"""LongMemEval streaming ingestion: the order sessions are added in.

Counterparts rejects a session dated before one it already holds, so the
streaming path adds its sessions in time order, as ``lme_ingestion.py`` does.
Session keys and checkpoints keep the dataset index; other backends keep
dataset order.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from longmemeval import lme_streaming  # noqa: E402
from longmemeval.lme_ingestion import session_order  # noqa: E402
from utils.streaming import load_marker_set  # noqa: E402

# Dataset order is not time order, and sessions 0 and 2 share a timestamp.
DATES = [
    "2023/05/20 (Sat) 02:21",
    "2023/05/18 (Thu) 09:00",
    "2023/05/20 (Sat) 02:21",
    "2023/05/19 (Fri) 12:00",
]
TIME_ORDER = [1, 3, 0, 2]
USER = "lme_exper_user_v_0"


def _frame():
    sessions = [
        [{"role": "user", "content": f"session {i}"}, {"role": "assistant", "content": "ok"}]
        for i in range(len(DATES))
    ]
    return pd.DataFrame([{"haystack_dates": DATES, "haystack_sessions": sessions}])


class DateCheckingStore:
    """Stands in for ``ingest_session``: records each add and, like the
    Counterparts bridge, refuses a session dated before the latest one held."""

    def __init__(self, fail_on_call=None):
        self.added = []  # (session index, date)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def __call__(self, session, date, user_id, session_id, frame, client):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("interrupted")
        if self.added and date < self.added[-1][1]:
            raise ValueError(f"{session_id} is dated before a session already written")
        prefix = f"{user_id}_lme_exper_session_"
        assert session_id.startswith(prefix), session_id
        idx = int(session_id[len(prefix):])
        assert session[0]["content"] == f"session {idx}", "session text and key disagree"
        self.added.append((idx, date))

    @property
    def order(self):
        return [idx for idx, _ in self.added]


def _add(store, frame, **kwargs):
    with mock.patch.object(lme_streaming, "ingest_session", store):
        return lme_streaming.add_conversation(_frame(), 0, frame, "v", object(), "per_session", **kwargs)


class TestLmeStreamingOrder(unittest.TestCase):
    def test_session_order_sorts_for_counterparts_only(self):
        self.assertEqual(session_order("counterparts", DATES), TIME_ORDER)
        self.assertEqual(session_order("mem0", DATES), [0, 1, 2, 3])
        self.assertEqual(session_order("counterparts", []), [])

    def test_dataset_order_fails_the_date_check(self):
        """The check the tests below rely on does catch the unsorted order."""
        store = DateCheckingStore()
        with self.assertRaises(ValueError):
            _add(store, "mem0")

    def test_counterparts_adds_out_of_order_dates_in_time_order(self):
        store = DateCheckingStore()
        _add(store, "counterparts")
        self.assertEqual(store.order, TIME_ORDER)

    def test_equal_timestamps_keep_dataset_order(self):
        store = DateCheckingStore()
        _add(store, "counterparts")
        self.assertLess(store.order.index(0), store.order.index(2))
        self.assertEqual(store.added[2][1], store.added[3][1])

    def test_other_backends_keep_dataset_order(self):
        seen = []
        with mock.patch.object(
            lme_streaming, "ingest_session",
            lambda session, date, user_id, session_id, frame, client: seen.append(session_id),
        ):
            lme_streaming.add_conversation(_frame(), 0, "mem0", "v", object(), "per_session")
        self.assertEqual(seen, [f"{USER}_lme_exper_session_{i}" for i in range(4)])

    def test_checkpoints_keep_dataset_indices_and_resume_in_time_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "added_parts.txt"

            first = DateCheckingStore(fail_on_call=3)
            with self.assertRaises(RuntimeError):
                _add(first, "counterparts", added_parts_path=path, added_parts=set())
            self.assertEqual(first.order, TIME_ORDER[:2])
            self.assertEqual(load_marker_set(path), {"0_1", "0_3"})

            # The resumed run holds what the first wrote, and adds only the rest.
            resumed = DateCheckingStore()
            resumed.added = list(first.added)
            _add(resumed, "counterparts", added_parts_path=path, added_parts=load_marker_set(path))
            self.assertEqual(resumed.order, TIME_ORDER)
            self.assertEqual(resumed.calls, 2)
            self.assertEqual(load_marker_set(path), {"0_0", "0_1", "0_2", "0_3"})

            # A third run has nothing left to add.
            again = DateCheckingStore()
            _add(again, "counterparts", added_parts_path=path, added_parts=load_marker_set(path))
            self.assertEqual(again.calls, 0)


if __name__ == "__main__":
    unittest.main()
