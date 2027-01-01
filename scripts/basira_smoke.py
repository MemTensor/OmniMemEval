"""Opt-in two-user check on a disposable Basira Cloud space. No model or judge."""

import argparse
import json
import sys
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client_factory import create_client
from utils.search_helpers import dispatch_search
from utils.streaming import delete_user_data

FACT = "dispatch.code"
QUERY = "What is my dispatch code?"
CODES = ("AMBER17", "COBALT86", "JADE42")
TOP_K = 5


def _write_code(client, user, code, revision, timestamp):
    # Explicit, source-supplied revisions for this fixture only. Normal ingestion
    # stores raw turns and never infers a fact from a reference answer.
    eid = client.entity_id(user)
    candidate = f"dispatch.{revision}"
    claim = dict(
        claim_key=FACT, candidate_id=candidate, content=f"My dispatch code is {code}.",
        confidence=1.0, epistemic_status="observed", provenance_key=candidate,
        valid_time_ms=timestamp, decision_time_ms=timestamp, belief_time_ms=timestamp,
    )
    if revision > 1:
        claim.update(declared_revision=True, reason="Dispatch code changed", evidence=candidate)
    ack = client.api.write_assertion(claim, entity_id=eid)
    expected = dict(status="completed", entity_id=eid, memory_space_id=client.space,
                    claim_key=FACT, revision=revision, candidate_id=candidate)
    if any(ack.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Unexpected assertion receipt")


def _deleted_read(client, eid, top_k):
    from basira_client import BasiraError

    try:
        options = {"depth": "adaptive"} if top_k == "adaptive" else {"limit": top_k}
        client.api.recall(QUERY, entity_id=eid, **options)
    except BasiraError as exc:
        if exc.status in (403, 404):
            return exc.status
        raise
    raise RuntimeError("The deleted entity still allows recall")


def run(client, top_k=TOP_K, settle_seconds=0):
    a, b = [uuid.uuid4().hex for _ in range(2)]
    markers = ("ORCHID92", "MAPLE73")
    first, second, updated = CODES
    start = int(time.time() * 1000) - 60_000
    report = {"claim": FACT}
    if top_k == "adaptive":
        report["depth"] = top_k
    else:
        report["top_k"] = top_k
    report["settle_seconds"] = settle_seconds
    missing = []

    def check(user, query, expected, allowed, forbidden):
        _, _, _, raw = dispatch_search("basira", client, query, user, top_k)
        found = [value for value in allowed if value in raw]
        if any(value != expected for value in found) or any(value in raw for value in forbidden):
            raise RuntimeError("Unexpected stale value or cross-user result")
        if not found:
            # Finish the other checks, but never turn a missing fact into a pass.
            missing.append(expected)
            return None
        return found[0]

    with ExitStack() as cleanup:
        for i, user in enumerate((a, b)):
            cleanup.callback(delete_user_data, "basira", client, user)
            client.add([{"role": "user", "content": f"My parcel label is {markers[i]}."}],
                       user, session_key="same-session")
        if client.entity_id(a) == client.entity_id(b):
            raise RuntimeError("Users must have distinct entities")
        report["labels"] = [
            check(user, "What is my parcel label?", markers[i], markers, ())
            for i, user in enumerate((a, b))
        ]
        _write_code(client, a, first, 1, start)
        _write_code(client, b, second, 1, start)

        def read_pair(value_a):
            if settle_seconds:
                time.sleep(settle_seconds)
            return {
                "A": check(a, QUERY, value_a, CODES, [markers[1]]),
                "B": check(b, QUERY, second, CODES, [markers[0]]),
            }

        report["initial"] = read_pair(first)
        _write_code(client, a, updated, 2, start + 30_000)
        report["after_update"] = read_pair(updated)
        old_id = client.entity_id(a)
        delete_user_data("basira", client, a)
        report["after_delete_A"] = {
            "A": "deletion receipt verified",
            "A_recall_status": _deleted_read(client, old_id, top_k),
            "B": check(b, QUERY, second, CODES, [markers[0]]),
        }
    report["cleanup"] = "both deletion receipts verified"
    if missing:
        raise RuntimeError(f"Missing expected values {missing}. Observations {json.dumps(report)}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True,
                        help="Use API credits and create/delete two new test entities")
    parser.add_argument("--adaptive", action="store_true",
                        help="Use native adaptive recall on every read instead of the default limit of 5")
    parser.add_argument("--settle-seconds", type=int, default=0,
                        help="Wait before each pair of code reads after writes, without retrying misses")
    args = parser.parse_args()
    if args.settle_seconds < 0:
        parser.error("--settle-seconds cannot be negative")
    client = create_client("basira")
    try:
        report = run(client, top_k="adaptive" if args.adaptive else TOP_K,
                     settle_seconds=args.settle_seconds)
        print(json.dumps(report, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
