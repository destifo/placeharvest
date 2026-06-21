"""mode=cli, provider=anthropic — headless Claude Code (`claude -p`).

Batch JSON is piped via stdin to avoid argv quoting issues. Output is the JSON
wrapper from ``--output-format json``; the contract JSON lives in its
``.result`` field.

``--bare`` skips local config discovery for reproducibility but requires
ANTHROPIC_API_KEY in env; pass ``bare=False`` to ride a logged-in Max session.
"""

from __future__ import annotations

import json
import subprocess
from typing import Optional

from .base import AgentBackend

DEFAULT_TIMEOUT = 180


class ClaudeCliBackend(AgentBackend):
    def __init__(self, model: str, *, bare: bool = True, timeout: int = DEFAULT_TIMEOUT):
        self.model = model
        self.bare = bare
        self.timeout = timeout
        self.label = f"cli/anthropic {model}"

    def _build_cmd(self, system_prompt: str) -> list[str]:
        cmd = [
            "claude",
            "-p",
            "--output-format",
            "json",
            "--model",
            self.model,
            "--max-turns",
            "1",
            "--allowedTools",
            "",
            "--append-system-prompt",
            system_prompt,
        ]
        if self.bare:
            cmd.append("--bare")
        return cmd

    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        cmd = self._build_cmd(system_prompt)
        proc = subprocess.run(
            cmd,
            input=batch_json,
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude exited {proc.returncode}: {proc.stderr.strip()[:500]}"
            )
        # The wrapper is JSON; the model's contract output is in .result.
        try:
            wrapper = json.loads(proc.stdout)
        except json.JSONDecodeError:
            # Some versions stream plain text on the result; return as-is.
            return proc.stdout
        if isinstance(wrapper, dict) and "result" in wrapper:
            return wrapper["result"] or ""
        return proc.stdout

    def usage(self) -> Optional[dict]:
        return None
