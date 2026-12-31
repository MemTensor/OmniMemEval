"""Run the first CL-Bench Database Exploration question with Qwen and MemOS.

This is a paid connectivity check. Its result is separate from the 40-question
benchmark and the two-model reference matrix in scripts/clbench.
"""

import argparse
import hashlib
import json
import os
import sys
from contextlib import chdir
from dataclasses import replace
from pathlib import Path

import httpx
from openai import OpenAI

# Use the same vendored task, harness and tool encoding as clbench/icl_trial.py.
# The standalone command takes credentials from the process, not the full matrix.
CL = Path(__file__).resolve().parents[1] / "clbench"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
sys.path.insert(0, str(CL))
from settings import BENCH, DATA, DB, VENDOR, sha

if VENDOR != CL / "vendor/benchmark":
    raise ImportError("Expected the CL-Bench vendored source tree")

import litellm
from evaluate import question_text
from icl_formatting import as_tools
from src.runtime.runner import run_task
from src.systems.icl import ICLSystem
from src.systems.utils.provider_adapters import ProviderTurnClient, ProviderTurnResult
from src.systems.utils.structured_output import (
    schema_to_prompt_instruction,
    validate_with_coercion,
)
from src.tasks.database_exploration.task import DatabaseExploration
from src.usage import build_usage_event_from_response

litellm.suppress_debug_info = True
MODEL = "qwen3.8-flash"


class QwenChat(ProviderTurnClient):
    """Keep the official ICL context loop and supply a stateless Chat transport."""

    def __init__(self, client, output):
        super().__init__(model="openai/" + MODEL, openai_store=False)
        self.state.continuity_mode = "chat_completion_fallback"
        self.client = client
        self.output = output
        self.receipts = []

    def respond_structured(self, *, messages, response_schema):
        # Use the benchmark's prompt-based schema on OpenAI-compatible gateways.
        last = dict(messages[-1])
        last["content"] += schema_to_prompt_instruction(response_schema)
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[*messages[:-1], last],
            extra_body={"enable_thinking": False},
            max_tokens=1024,
            stream=False,
        )
        usage = response.usage
        if response.model != MODEL:
            raise ValueError("The gateway did not return the requested Qwen model")
        if not (
            usage
            and usage.prompt_tokens > 0
            and usage.completion_tokens > 0
            and usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
        ):
            raise ValueError("Missing or inconsistent Chat Completions usage")
        receipt = {
            "model": response.model,
            "id": response.id,
            "usage": usage.model_dump(),
        }
        self.receipts.append(receipt)
        with (self.output / "cl_requests.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(receipt), file=log)

        action = validate_with_coercion(
            response.choices[0].message.content or "", response_schema
        )
        event = build_usage_event_from_response(
            model=self.model, response=response, provider="openai"
        )
        return ProviderTurnResult(action, action.model_dump_json(), [event])


class FirstQuestion(DatabaseExploration):
    """Keep the original 1/40 prompt and stop on the first official verdict."""

    def build_canonical_run_state(self):
        super().build_canonical_run_state()
        self.turns = []

    def step(self, response):
        if response.metadata.get("llm_error"):
            raise RuntimeError("No valid model action was received")
        step = super().step(response)
        action = response.action
        op = action.action.strip().upper()
        self.turns.append((op, action.content, step.observation.content))
        if step.observation.instance_complete:
            return replace(step, done=True, next_query=None)
        if len(self.turns) > self.max_queries_per_question:
            raise RuntimeError("No verdict within the single-question action budget")
        return step

    def writeback(self, question):
        messages = [{"role": "user", "content": question}]
        for op, content, feedback in self.turns:
            if len(feedback) > 5000:
                feedback = feedback[:5000] + "\n[truncated in memory]"
            messages.append({"role": "assistant", "content": f"{op}: {content}"})
            messages.append({"role": "user", "content": feedback})
        for message in messages:
            message["content"] = message["content"].replace("\x00", r"\x00")
        return as_tools(messages)


def run_sample(db, output, client, memory):
    if sha(db) != DB["products.db"]:
        raise ValueError(
            "Expected the original CL-Bench products.db (SHA-256 mismatch)"
        )
    task = FirstQuestion(schedule="default", run_index=0, seed=42)
    # The default schema-drift variant copies this file to a temporary database.
    # Preserve its relative paths to both question sets during reset.
    task.db_path = db.resolve()
    chat = QwenChat(client, output)
    system = ICLSystem(model=chat.model, openai_store=False)
    system._provider_client = chat
    try:
        with chdir(VENDOR):
            query = task.reset()
        first = json.loads((CL / "reference/order.json").read_text(encoding="utf-8"))[
            "0"
        ][0]
        if (
            query.instance_id != "1"
            or query.instance_index != 0
            or hashlib.sha256(query.prompt.encode()).hexdigest()
            != first["prompt_sha256"]
            or len(task.instances) != 40
            or task.max_queries_per_question != 15
        ):
            raise RuntimeError("Unexpected CL-Bench schedule")
        if Path(query.metadata["db_path"]).samefile(db):
            raise RuntimeError("Refusing to query the source database")
        question = question_text(query.prompt)
        if memory.search(question):
            raise RuntimeError(
                "Expected an empty project space before the first question"
            )
        result = run_task(task, system, initial_query=query, show_progress=False)
    except BaseException:
        # run_task closes and removes the temporary DB only on success.
        task.evaluate()
        raise

    metrics = result.metrics
    if metrics["total_questions"] != 1 or len(result.instance_outcomes) != 1:
        raise RuntimeError("Expected exactly one scored CL-Bench question")
    outcome = result.instance_outcomes[0]
    session = f"{memory.space_id}-q1"
    summary = {
        "benchmark": BENCH,
        "schedule": "default",
        "seed": 42,
        "run_index": 0,
        "qid": outcome.instance_id,
        "harness": "ICLSystem",
        "model": MODEL,
        "requests": len(chat.receipts),
        "tokens": sum(r["usage"]["total_tokens"] for r in chat.receipts),
        "queries": metrics["total_queries"],
        "correct": outcome.success,
        "points": int(15 - outcome.raw_metric_value),
        "reward": metrics["score"],
        "space_id": memory.space_id,
        "session_id": session,
    }
    # Keep the verdict and actions even if a later memory operation fails.
    messages = task.writeback(question)
    (output / "cl_verdict.json").write_text(
        json.dumps({"summary": summary, "messages": messages}, indent=2),
        encoding="utf-8",
    )
    if metrics["total_queries"] == 0 or task.turns[-1][0] != "ANSWER":
        raise RuntimeError("Expected an exploratory query and a submitted answer")
    memory.add(session, messages)
    recalled = memory.search(question)
    if not recalled.strip():
        raise RuntimeError("Could not recall the first question in its project space")
    summary.update(initial_hits=0, recalled_chars=len(recalled))
    (output / "cl_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New private results directory"
    )
    parser.add_argument("--db", type=Path, default=DATA / "products.db")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error(
            "Provide --db /path/to/products.db or run CL-Bench data setup first"
        )
    if not os.getenv("OPENAI_API_BASE") or not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_BASE and OPENAI_API_KEY")
    from project_memory import ProjectMemory

    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_API_BASE"],
        http_client=httpx.Client(trust_env=False),
        max_retries=0,
        timeout=120,
    ) as client:
        memory = ProjectMemory("clbench", output)
        print(json.dumps(run_sample(args.db, output, client, memory)))


if __name__ == "__main__":
    main()
