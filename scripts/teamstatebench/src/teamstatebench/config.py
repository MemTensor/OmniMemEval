"""Load the task models and memory presets without importing any adapter SDK."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import NamedTuple

from .study_io import require


def checkout() -> Path:
    # Editable installs resolve from src/. A wheel can also run inside a checkout.
    for root in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (root / "configs/agents/models.json").is_file() and (root / "data").is_dir():
            return root
    raise RuntimeError("Run tsb from a TeamStateBench checkout with configs/ and data/.")


ROOT = checkout()
AGENTS = json.loads((ROOT / "configs/agents/models.json").read_bytes())
MODELS = AGENTS["models"]
DEFAULT_MODEL = MODELS[AGENTS["default"]]
MEMORY = json.loads((ROOT / "configs/memory/settings.json").read_bytes())
MEMORY_MODEL = MODELS[MEMORY["llm"]]
EMBEDDING = MEMORY["embedding"]
CHAT_KEYS = frozenset({"mem0", "letta", "hindsight", "state", "everos", "graphrag", "memorag"})
EMBEDDING_KEYS = frozenset({"mem0", "hindsight", "everos", "graphrag", "dense", "memorag"})


class Config(NamedTuple):
    label: str
    adapter: str
    environment: str = "base"
    model: str = DEFAULT_MODEL
    memory_model: str = MEMORY_MODEL
    embedding_model: str = EMBEDDING

    def with_models(self, key, task=None, chat=None, embedding=None):
        """Resolve per-run overrides without mutating the paper registry."""
        custom = self.environment == "custom"
        require(chat is None or custom or key in CHAT_KEYS, f"{key} does not use a memory LLM.")
        require(embedding is None or custom or key in EMBEDDING_KEYS, f"{key} does not use embeddings.")
        for role, name in (("task", task), ("memory", chat), ("embedding", embedding)):
            if name is not None:
                require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./:-]*", name),
                        f"Invalid {role} model ID.")
        label = self.label
        if self.adapter == "long_context/adapter.py" and task and task != self.model:
            label = "Long Context (120K)"
        if key == "dense" and embedding and embedding != self.embedding_model:
            label = "Dense Retrieval"
        return self._replace(label=label, model=task or self.model, memory_model=chat or self.memory_model,
                             embedding_model=embedding or self.embedding_model)

    def models(self, key):
        """Only expose roles used by the adapter. Plugins may use either or both."""
        custom = self.environment == "custom"
        return {"task": self.model,
                "memory": self.memory_model if custom or key in CHAT_KEYS else None,
                "embedding": self.embedding_model if custom or key in EMBEDDING_KEYS else None}


def load_presets(path: Path, models: dict) -> tuple[dict[str, Config], dict[str, tuple]]:
    """Preserve the order of methods and the family averages used for reporting."""
    groups = json.loads(path.read_bytes())
    configs, families = {}, {}
    for family, methods in groups.items():
        if family != "Controls":
            families[family] = tuple(methods)
        for key, row in methods.items():
            require(re.fullmatch(r"[a-z0-9_-]+", key) and key not in configs,
                    f"Invalid or duplicate memory key {key!r} in {path}")
            require(row["agent"] in models, f"Unknown agent for {key} in {path}")
            model = models[row["agent"]]
            require(re.fullmatch(r"[A-Za-z0-9_./:-]+", model), f"Invalid model ID for {key}")
            require(re.fullmatch(r"[a-z0-9_-]+", row["environment"]), f"Invalid environment for {key}")
            adapter = row["adapter"]
            if key in ("none", "oracle"):
                require(adapter == key and family == "Controls", f"Invalid control {key}")
            else:
                require(re.fullmatch(r"[a-z0-9_]+/[a-z0-9_]+\.py", adapter),
                        f"Use a memory adapter path relative to memory/ for {key}")
            configs[key] = Config(row["label"], adapter, row["environment"], model)
    return configs, families


CONFIGS, FAMILIES = load_presets(ROOT / "configs/memory/presets.json", MODELS)
