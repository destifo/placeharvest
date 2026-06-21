"""mode=api, provider=anthropic — the default, cheapest, simplest path.

One ``messages.create`` per batch with a low temperature for label stability.
Reads ANTHROPIC_API_KEY from the environment via the SDK.
"""

from __future__ import annotations

from typing import Optional

from .base import AgentBackend

DEFAULT_MAX_TOKENS = 4096


class AnthropicApiBackend(AgentBackend):
    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ):
        try:
            from anthropic import Anthropic
        except ImportError as e:  # pragma: no cover - guarded by factory preflight
            raise ImportError(
                "the anthropic SDK is required for --mode api --provider anthropic. "
                "Install with: pip install placeharvest[anthropic]"
            ) from e

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.label = f"api/anthropic {model}"
        self._client = Anthropic(timeout=timeout)
        self._in_tokens = 0
        self._out_tokens = 0

    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": batch_json}],
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self._in_tokens += getattr(usage, "input_tokens", 0) or 0
            self._out_tokens += getattr(usage, "output_tokens", 0) or 0

        parts = [
            block.text
            for block in resp.content
            if getattr(block, "type", None) == "text"
        ]
        return "".join(parts)

    def usage(self) -> Optional[dict]:
        return {"input_tokens": self._in_tokens, "output_tokens": self._out_tokens}
