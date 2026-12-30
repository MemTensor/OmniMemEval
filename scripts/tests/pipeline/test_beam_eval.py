"""BEAM judge replies: scoring, failed judge calls, and resume. No model calls."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from beam import beam_eval, beam_metric
from beam.beam_common import STATUS_SKIPPED, STATUS_SUCCESS

USER = "beam_exp_user_v1_1"
FULL = '{"score": 1.0, "reason": "ok"}'
ZERO = '{"score": 0.0, "reason": "missing"}'
REASON_ONLY = '{"reason":"score: 1.0 would be too high"}'


def _positions(*values):
    return json.dumps(
        {"positions": [{"event": f"e{i}", "position": v} for i, v in enumerate(values)]}
    )


class FakeJudge:
    """Answers by the rubric text found in the prompt and records what was asked."""

    def __init__(self, replies):
        self.replies = {
            marker: list(reply) if isinstance(reply, tuple) else reply
            for marker, reply in replies.items()
        }
        self.asked = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, temperature):
        prompt = messages[-1]["content"]
        marker = next(m for m in self.replies if m in prompt)
        self.asked.append(marker)
        reply = self.replies[marker]
        if isinstance(reply, list):
            reply = reply.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
        )


class TestItemScore(unittest.TestCase):
    def test_readable_scores(self):
        cases = {
            FULL: 1.0,
            '{"score": 0.5, "reason": "partly"}': 0.5,
            ZERO: 0.0,
            '```json\n{"score": 1.0, "reason": "ok"}\n```': 1.0,
            'My verdict:\n{"score": 0.5, "reason": "partly"}\nDone.': 0.5,
            'Score notes:\n{"score": 0.0, "reason": "not score: 1.0"}': 0.0,
            'The set {a: 1} is right.\n{"score": 1.0, "reason": "ok"}': 1.0,
            '[{"score": 1.0, "reason": "ok"}]': 1.0,
            '{"score": 1.0, "reason": "two\nlines"}': 1.0,
            '{"score": 0.0, "reason": "not {\\"score\\": 1.0}"}': 0.0,
            # Plain text.
            "score: 0.5": 0.5,
            "Score: 0.5": 0.5,
            "My verdict is score = 1": 1.0,
            'score: 1.0 - it returns {} and {"a": 1} correctly': 1.0,
            # Cut off, or not valid JSON, with the score field intact.
            '{"score": 1.0, "reason": "cut off': 1.0,
            '{"score": "0.5", "reason": "score: 1.0 would': 0.5,
            '{"reason": "score: 0.0 is too harsh", "score": 1.0': 1.0,
            '{"score": 1.0, "reason": "it says "hi" {twice}"}': 1.0,
            '{"score": 1.0, "reason": "ok",}': 1.0,
        }
        for reply, expected in cases.items():
            with self.subTest(reply=reply):
                self.assertEqual(beam_eval._extract_item_score(reply)[0], expected)

    def test_number_written_as_text_is_a_score(self):
        cases = {
            '{"score": "1.0", "reason": "ok"}': 1.0,
            '{"score": "0.5", "reason": "partly"}': 0.5,
            '{"score": "0", "reason": "missing"}': 0.0,
            '{"score": "1.0", "reason": "score: 0 would be too harsh"}': 1.0,
            '{"score": "1.0", "reason": "set {a} is correct"}': 1.0,
        }
        for reply, expected in cases.items():
            with self.subTest(reply=reply):
                score, reason = beam_eval._extract_item_score(reply)
                self.assertEqual(score, expected)
                self.assertEqual(reason, json.loads(reply)["reason"])

    def test_unreadable_reply_is_an_error_not_a_zero(self):
        for reply in (
            "",
            "The response fully satisfies this criterion.",
            '{"score": ',
            '{"reason": "ok"}',
            '{"score": null, "reason": "ok"}',
            '{"score": "high", "reason": "ok"}',
            '{"score": "0,5", "reason": "ok"}',
        ):
            self.assert_unreadable(reply)

    def assert_unreadable(self, reply):
        with self.subTest(reply=reply):
            with self.assertRaisesRegex(ValueError, "could not extract judge score"):
                beam_eval._extract_item_score(reply)

    def test_score_in_the_reason_is_not_the_grade(self):
        for reply in (
            REASON_ONLY,
            "Score: " + REASON_ONLY,
            "Score rationale: " + REASON_ONLY,
            '{reason: "score: 1.0 would be too high"}',
            '{"reason": "score: 1.0 would be',
            '{"score": null, "reason": "score: 1.0 would be too high"}',
            '{"reason": "the answer shows {"score": 1.0} only"}',
            "{'score': 0.0, 'reason': 'score: 1.0 would be too high'}",
        ):
            self.assert_unreadable(reply)

    def test_value_that_is_not_a_grade_is_an_error(self):
        for value in ("true", "NaN", '"nan"', "Infinity", "-1", "5", "[1.0]"):
            self.assert_unreadable('{"score": %s, "reason": "ok"}' % value)
        # Cut off inside the number: this could have been 0.5.
        self.assert_unreadable('{"score": 0')
        self.assert_unreadable('{"score": 0.')

    def test_scores_that_disagree_are_an_error(self):
        for reply in (
            '{"score": 0.0, "score": 1.0}',
            ZERO + "\n" + FULL,
            "score: 1.0 would be too high, so score: 0.5",
        ):
            self.assert_unreadable(reply)
        self.assertEqual(beam_eval._extract_item_score(FULL + "\n" + FULL)[0], 1.0)


class TestEventOrdering(unittest.TestCase):
    def _judge(self, reply, events=("alpha", "beta", "gamma")):
        return asyncio.run(
            beam_eval._judge_event_ordering(
                FakeJudge({events[0]: reply}), "judge", "q", list(events), "answer"
            )
        )

    def test_readable_positions(self):
        cases = {
            (1, 2, 3): 1.0,
            (3, 2, 1): 0.0,
            (-1, -1, -1): 0.0,
            # One of three events found: coverage 1/3, halved.
            (1, -1, -1): 1 / 6,
            # Other text may come between the events.
            (2, 5, 9): 1.0,
            # Two events in one place: 2 of 3 pairs in order, tau-b = 2 / sqrt(6).
            (1, 1, 2): (2 / 6**0.5 + 1) / 2,
        }
        for positions, expected in cases.items():
            with self.subTest(positions=positions):
                score, _, detected = self._judge(_positions(*positions))
                self.assertAlmostEqual(score, expected)
                self.assertEqual(detected, list(positions))

    def test_positions_written_as_text(self):
        score, _, detected = self._judge(_positions("1", "2", "-1"))
        # Both found events are in order: 1.0 * coverage 2/3.
        self.assertAlmostEqual(score, 2 / 3)
        self.assertEqual(detected, [1, 2, -1])

    def test_positions_inside_other_text(self):
        reply = _positions(1, 2, 3)
        for wrapped in (
            f"```json\n{reply}\n```",
            f"The set {{a: 1}} is in order.\n{reply}\nDone.",
            reply.replace("e0", "deploy {a} [v1]}"),
            reply.replace("e0", "two\nlines"),
            reply[:-1] + ', "notes": "ok"}',
        ):
            with self.subTest(reply=wrapped):
                score, _, detected = self._judge(wrapped)
                self.assertEqual((score, detected), (1.0, [1, 2, 3]))

    def test_unreadable_reply_is_an_error_not_a_zero(self):
        for reply in (
            "",
            "All three events appear in the right order.",
            '{"positions": [{"event": "alpha", "position": 1}',
            '{"positions": [{"event": "alpha" "position": 1}]}',
            '{"events": []}',
            _positions(1, None, 3),
            _positions("first", "second", "third"),
            # Not one position per event.
            '{"positions": []}',
            '{"positions": [{"event": "alpha"}, {"event": "beta"}, {"event": "gamma"}]}',
            '{"positions": [1, 2, 3]}',
            _positions(1, 2),
            _positions(1, 2, 3, 4),
            # Neither a 1-based position nor -1.
            _positions(0, 1, 2),
            _positions(-2, 1, 2),
            _positions(1.5, 2, 3),
            _positions(True, 2, 3),
            _positions(float("nan"), float("nan"), float("nan")),
            # Two different answers.
            _positions(1, 2, 3) + _positions(3, 2, 1),
            '{"positions": [], "positions": [{"position": 1}, {"position": 2}, {"position": 3}]}',
        ):
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(
                    ValueError, "could not extract event positions"
                ):
                    self._judge(reply)


class TestEvaluationRun(unittest.TestCase):
    """Runs beam_eval.main on two questions: q0 has four points, q1 one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.results = "results/beam/lib-v1"
        os.makedirs(self.results)
        self.write_responses(
            [
                self.response(0, ["point A", "point B", "point C", "point D"]),
                self.response(1, ["point E"]),
            ]
        )

    @staticmethod
    def response(idx, rubric, dimension="fact_recall"):
        return {
            "key": f"{USER}__q{idx}",
            "conv_id": "1",
            "question_idx": idx,
            "question": f"question {idx}",
            "answer": "an answer",
            "golden_answer": "gold",
            "rubric": rubric,
            "dimension": dimension,
            "scale": "100k",
            "status": STATUS_SUCCESS,
        }

    def write_responses(self, responses):
        with open(f"{self.results}/lib_beam_responses.json", "w") as f:
            json.dump({USER: responses}, f)

    def write_ordering_question(self):
        self.write_responses(
            [
                self.response(0, ["event A", "event B"], "event_ordering"),
                self.response(1, ["point E"]),
            ]
        )

    def run_eval(self, replies, *, skip=False, num_runs=1):
        """Return (exit code, judged records by question, status file, judge)."""
        judge = FakeJudge(replies)
        code = 0
        with mock.patch.object(beam_eval, "load_env"), mock.patch(
            "utils.llm_client.create_async_openai_client",
            return_value=(judge, "judge"),
        ):
            try:
                asyncio.run(
                    beam_eval.main("lib", "v1", 2, num_runs, skip_failed_judge=skip)
                )
            except SystemExit as exc:
                code = exc.code
        with open(f"{self.results}/lib_beam_judged.json") as f:
            self.judged = json.load(f)
        with open(f"{self.results}/lib_beam_eval_status.json") as f:
            status = json.load(f)
        records = {r["question_idx"]: r for r in self.judged[USER]}
        return code, records, status, judge

    ONE_EMPTY = {
        "point A": FULL,
        "point B": FULL,
        "point C": FULL,
        "point D": "",
        "point E": FULL,
    }
    ALL_READABLE = {**ONE_EMPTY, "point D": FULL}

    def test_failed_judge_call_stops_the_step_and_is_judged_again(self):
        code, records, status, _ = self.run_eval(self.ONE_EMPTY)
        self.assertEqual(code, 1)
        self.assertEqual(list(records), [1])
        self.assertEqual(records[1]["nugget_score"], 1.0)
        self.assertEqual([f["key"] for f in status["failed_users"]], [f"{USER}__q0"])
        self.assertEqual(status["skipped_records"], [])
        self.assertIn(
            "could not extract judge score",
            status["failed_users"][0]["error"]["message"],
        )

        code, records, status, judge = self.run_eval(self.ALL_READABLE)
        self.assertEqual(code, 0)
        self.assertEqual(
            sorted(judge.asked), ["point A", "point B", "point C", "point D"]
        )
        self.assertEqual(records[0]["nugget_score"], 1.0)
        self.assertEqual(status["failed_users"], [])

    def test_skip_switch_records_the_failure_and_leaves_it_out_of_the_score(self):
        code, records, status, _ = self.run_eval(self.ONE_EMPTY, skip=True)
        self.assertEqual(code, 0)
        self.assertEqual(records[0]["status"], STATUS_SKIPPED)
        self.assertEqual(records[0]["skip_reason"], "eval_failed")
        self.assertNotIn("nugget_score", records[0])
        self.assertEqual(status["failed_users"], [])
        self.assertEqual([r["key"] for r in status["skipped_records"]], [f"{USER}__q0"])
        overall = beam_metric.calculate_scores(self.judged)["overall"]
        self.assertEqual(overall["total_questions"], 1)
        self.assertEqual(overall["nugget_score_mean"], 1.0)

        # Kept while the switch is on, judged again once it is off.
        _, records, _, judge = self.run_eval(self.ALL_READABLE, skip=True)
        self.assertEqual(judge.asked, [])
        self.assertEqual(records[0]["status"], STATUS_SKIPPED)
        code, records, _, judge = self.run_eval(self.ALL_READABLE)
        self.assertEqual(code, 0)
        self.assertNotIn("point E", judge.asked)
        self.assertEqual(records[0]["nugget_score"], 1.0)

    def test_real_zero_is_kept_as_a_score(self):
        replies = {**self.ALL_READABLE, "point D": ZERO, "point E": ZERO}
        code, records, _, _ = self.run_eval(replies)
        self.assertEqual(code, 0)
        self.assertEqual(records[0]["nugget_score"], 0.75)
        self.assertEqual(records[1]["nugget_score"], 0.0)

        code, _, _, judge = self.run_eval(self.ALL_READABLE)
        self.assertEqual((code, judge.asked), (0, []))

    def test_one_unreadable_run_of_several_fails_the_question_once(self):
        replies = {**self.ALL_READABLE, "point E": (FULL, "")}
        code, records, status, _ = self.run_eval(replies, num_runs=2)
        self.assertEqual(code, 1)
        self.assertEqual(list(records), [0])
        self.assertEqual([f["key"] for f in status["failed_users"]], [f"{USER}__q1"])

    def test_unreadable_event_ordering_is_judged_again(self):
        self.write_ordering_question()
        code, records, status, _ = self.run_eval({"event A": "", "point E": FULL})
        self.assertEqual(code, 1)
        self.assertEqual(list(records), [1])
        self.assertEqual([f["key"] for f in status["failed_users"]], [f"{USER}__q0"])

        code, records, _, judge = self.run_eval(
            {"event A": _positions(1, 2), "point E": FULL}
        )
        self.assertEqual((code, judge.asked), (0, ["event A"]))
        self.assertEqual(records[0]["nugget_score"], 1.0)

    def check_failed_skipped_and_judged_again(self, marker, malformed, readable):
        """q0 has one bad reply; q1 scores 0.5, so any grade for q0 moves the mean."""
        bad = {marker: malformed, "point E": '{"score": 0.5, "reason": "partly"}'}
        good = {**bad, marker: readable}

        code, records, status, _ = self.run_eval(bad)
        self.assertEqual((code, list(records)), (1, [1]))
        self.assertEqual([f["key"] for f in status["failed_users"]], [f"{USER}__q0"])
        code, records, _, judge = self.run_eval(good)
        self.assertEqual((code, judge.asked), (0, [marker]))
        self.assertEqual(records[0]["nugget_score"], 1.0)

        os.remove(f"{self.results}/lib_beam_judged.json")
        code, records, _, _ = self.run_eval(bad, skip=True)
        self.assertEqual((code, records[0]["status"]), (0, STATUS_SKIPPED))
        overall = beam_metric.calculate_scores(self.judged)["overall"]
        self.assertEqual(overall["total_questions"], 1)
        self.assertEqual(overall["nugget_score_mean"], 0.5)
        code, records, _, judge = self.run_eval(good)
        self.assertEqual((code, judge.asked), (0, [marker]))
        self.assertEqual(records[0]["nugget_score"], 1.0)

    def test_score_only_in_the_reason_fails_the_question(self):
        self.write_responses([self.response(0, ["point A"]), self.response(1, ["point E"])])
        self.check_failed_skipped_and_judged_again("point A", REASON_ONLY, FULL)

    def test_empty_position_list_fails_the_question(self):
        self.write_ordering_question()
        self.check_failed_skipped_and_judged_again(
            "event A", '{"positions":[]}', _positions(1, 2)
        )

    def test_entries_without_a_position_fail_the_question(self):
        self.write_ordering_question()
        self.check_failed_skipped_and_judged_again(
            "event A",
            '{"positions":[{"event":"event A"},{"event":"event B"}]}',
            _positions(1, 2),
        )

    def test_absent_events_are_a_real_zero(self):
        self.write_ordering_question()
        code, records, _, _ = self.run_eval(
            {"event A": _positions(-1, -1), "point E": FULL}
        )
        self.assertEqual((code, records[0]["nugget_score"]), (0, 0.0))
        self.assertEqual(records[0]["run_positions"], [[-1, -1]])
        code, _, _, judge = self.run_eval({"event A": "", "point E": ""})
        self.assertEqual((code, judge.asked), (0, []))

    def test_quoted_score_with_braces_in_the_reason_passes_at_once(self):
        self.write_responses([self.response(0, ["point A"])])
        code, records, status, judge = self.run_eval(
            {"point A": '{"score":"1.0","reason":"set {a} is correct"}'}
        )
        self.assertEqual((code, judge.asked), (0, ["point A"]))
        self.assertEqual(records[0]["nugget_score"], 1.0)
        self.assertEqual(
            records[0]["rubric_item_scores"][0]["run_reasons"], ["set {a} is correct"]
        )
        self.assertEqual(status["failed_users"], [])


if __name__ == "__main__":
    unittest.main()
