from __future__ import annotations

import os
from typing import Optional

STRUCTURED_SYSTEM = (
    "You are a precise structured-output assistant. Always respond "
    "with valid JSON that conforms exactly to the schema given in "
    "the user message."
)

STRUCTURED_SYSTEM_VLLM = (
    "You are a precise structured-output assistant. Always respond "
    "with valid JSON. When asked for a list, wrap it as "
    '{"items": [...]} — the items field contains the requested '
    "list of objects."
)


class ChatLLM:
    """Minimal ``prompt -> str`` client for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        system: Optional[str] = None,
        json_mode: bool = False,
        temperature: Optional[float] = 0.0,
        extra_body: Optional[dict] = None,
        timeout: float = 3600.0,
    ) -> None:
        from openai import OpenAI
        self.model = model
        self.system = system
        self.json_mode = json_mode
        self.temperature = temperature
        self.extra_body = extra_body
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                              base_url=base_url, timeout=timeout, max_retries=3)

    def __call__(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        kwargs: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def deepseek(model: str = "deepseek-v4-flash", thinking: bool = False) -> ChatLLM:
    return ChatLLM(
        model=model,
        base_url="https://api.deepseek.com",
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        system=STRUCTURED_SYSTEM,
        json_mode=thinking,
        extra_body=None if thinking else {"thinking": {"type": "disabled"}},
    )


def vllm(model: str = "Qwen/Qwen3.5-9B", base_url: str = "http://localhost:8000/v1",
         structured: bool = True) -> ChatLLM:
    return ChatLLM(
        model=model,
        base_url=os.environ.get("VLLM_BASE_URL", base_url),
        api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        system=STRUCTURED_SYSTEM_VLLM if structured else None,
        json_mode=structured,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
