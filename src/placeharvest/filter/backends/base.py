"""AgentBackend ABC + factory(mode, provider, model).

A single interface with four concrete implementations behind it; all
orchestration, batching, retry, validation, and merge code is shared and
backend-agnostic. The factory also runs the preflight check for the chosen
combo so missing pieces fail with a precise message.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ...config import DEFAULT_MODELS, ConfigError, validate_filter_matrix


class AgentBackend(ABC):
    """Transport for one batch: send JSON + system prompt, return raw text out."""

    #: Display label, e.g. "api/anthropic claude-sonnet-4-6".
    label: str = "backend"

    @abstractmethod
    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        """Send one batch; return the model's raw textual output.

        The expected output is the contract JSON, but parsing/validation is the
        runner's job — a backend returns the raw text exactly as produced.
        """
        raise NotImplementedError

    def usage(self) -> Optional[dict]:
        """Cumulative token usage if the backend tracks it, else None."""
        return None


def make_backend(
    mode: str,
    provider: str,
    model: Optional[str] = None,
    *,
    cli_bare: bool = True,
    check_runtime: bool = True,
) -> AgentBackend:
    """Construct the backend for a (mode, provider), validating the combo first."""
    validate_filter_matrix(
        mode, provider, cli_bare=cli_bare, check_runtime=check_runtime
    )
    resolved = model or DEFAULT_MODELS[(mode, provider)]

    if mode == "api" and provider == "anthropic":
        from .anthropic_api import AnthropicApiBackend

        return AnthropicApiBackend(resolved)
    if mode == "api" and provider == "openai":
        from .openai_api import OpenAiApiBackend

        return OpenAiApiBackend(resolved)
    if mode == "cli" and provider == "anthropic":
        from .claude_cli import ClaudeCliBackend

        return ClaudeCliBackend(resolved, bare=cli_bare)
    if mode == "cli" and provider == "openai":
        from .codex_cli import CodexCliBackend

        return CodexCliBackend(resolved)

    raise ConfigError(f"unsupported mode/provider: {mode}/{provider}")
