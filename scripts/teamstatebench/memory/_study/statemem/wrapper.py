from __future__ import annotations

from typing import Callable, Optional, Protocol

from .prompts import CONTROL_PROMPT, WRAPPER_PROMPT, WRAPPER_SYSTEM_PROMPT


class MemoryBackend(Protocol):
    def ingest(self, text: str) -> None: ...
    def search(self, query: str, k: int = 10) -> list[str]: ...


def render_transcript(turns: list[dict], max_chars: int = 400_000) -> str:
    lines = [f"[turn {i}] {t.get('speaker', '?')}: {t['content']}"
             for i, t in enumerate(turns) if t.get("content")]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = "...(earliest turns truncated)...\n" + text[-max_chars:]
    return text


def render_chunks(chunks: list[str]) -> str:
    return "\n".join(f"- {c}" for c in chunks) or "(no memories)"


def parse_answer(output: str) -> str:
    output = output or ""
    for line in reversed(output.splitlines()):
        if line.strip().upper().startswith("ANSWER:"):
            return line.split(":", 1)[1].strip()
    return output.strip().splitlines()[-1] if output.strip() else ""


class StateMemWrapper:
    """Single-call state wrapper over any memory or retrieval backend.

    The backend ingests every turn as usual. At answer time its retrieved
    chunks are appended to the transcript and one LLM call traces the state
    history relevant to the question, resolves it, and answers.
    ``control=True`` swaps in the length- and cost-matched control prompt.
    """

    def __init__(
        self,
        llm: Callable[[str], str],
        backend: Optional[MemoryBackend] = None,
        system_prompt: str = WRAPPER_SYSTEM_PROMPT,
        retrieval_k: int = 10,
        chunks_are_excerpts: bool = False,
        control: bool = False,
    ) -> None:
        self.llm = llm
        self.backend = backend
        self.system_prompt = system_prompt
        self.retrieval_k = retrieval_k
        self.chunks_are_excerpts = chunks_are_excerpts
        self.control = control
        self.turns: list[dict] = []
        self.last_output: Optional[str] = None

    def reset(self) -> None:
        self.turns = []
        self.last_output = None

    def ingest(self, content: str, speaker: str = "user") -> None:
        self.turns.append({"speaker": speaker, "content": content})
        if content and self.backend is not None:
            self.backend.ingest(content)

    def build_prompt(self, question: str, chunks: Optional[list[str]] = None) -> str:
        transcript = render_transcript(self.turns)
        if chunks is not None:
            header = ("## Retrieved excerpts (from the retrieval system):" if self.chunks_are_excerpts
                      else "## Retrieved memories (from the memory system):")
            transcript = f"{transcript}\n\n{header}\n{render_chunks(chunks)}"
        template = CONTROL_PROMPT if self.control else WRAPPER_PROMPT
        return template.format(system_prompt=self.system_prompt, question=question,
                               transcript=transcript)

    def respond(self, question: str, chunks: Optional[list[str]] = None) -> str:
        if chunks is None and self.backend is not None:
            chunks = self.backend.search(question, k=self.retrieval_k)
        self.last_output = self.llm(self.build_prompt(question, chunks))
        return parse_answer(self.last_output)
