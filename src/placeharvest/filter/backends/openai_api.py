"""mode=api, provider=openai.

One Responses API call per batch. When the SDK/model supports structured output,
the contract JSON schema is enforced server-side; otherwise we instruct JSON-only
and rely on the runner's defensive parser. Reads OPENAI_API_KEY via the SDK.
"""

from __future__ import annotations

from typing import Optional

from ..contract import RESULT_JSON_SCHEMA
from .base import AgentBackend

DEFAULT_MAX_TOKENS = 4096


class OpenAiApiBackend(AgentBackend):
    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ):
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover - guarded by factory preflight
            raise ImportError(
                "the openai SDK is required for --mode api --provider openai. "
                "Install with: pip install placeharvest[openai]"
            ) from e

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.label = f"api/openai {model}"
        self._client = OpenAI(timeout=timeout)
        self._in_tokens = 0
        self._out_tokens = 0

    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        # Use the Responses API with a JSON-schema text format to force valid
        # contract output. Fall back to plain text if the format is rejected.
        kwargs = dict(
            model=self.model,
            instructions=system_prompt,
            input=batch_json,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )
        try:
            resp = self._client.responses.create(
                **kwargs,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "batch_result",
                        "strict": True,
                        "schema": RESULT_JSON_SCHEMA,
                    }
                },
            )
        except Exception:
            resp = self._client.responses.create(**kwargs)

        usage = getattr(resp, "usage", None)
        if usage is not None:
            self._in_tokens += getattr(usage, "input_tokens", 0) or 0
            self._out_tokens += getattr(usage, "output_tokens", 0) or 0

        text = getattr(resp, "output_text", None)
        if text:
            return text
        # Manual extraction fallback for older SDK shapes.
        chunks: list[str] = []
        for item in getattr(resp, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                t = getattr(content, "text", None)
                if t:
                    chunks.append(t)
        return "".join(chunks)

    def usage(self) -> Optional[dict]:
        return {"input_tokens": self._in_tokens, "output_tokens": self._out_tokens}
