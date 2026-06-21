"""mode=cli, provider=openai — headless Codex (`codex exec`).

Prefers ``--output-schema`` + ``-o`` to get validated structured output straight
to a file, skipping JSONL scraping. If that path yields nothing, falls back to
scanning the JSONL event stream for the final agent message.

CODEX_API_KEY is set per-invocation only (never exported globally); a logged-in
Codex session is also valid auth.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from ..contract import RESULT_JSON_SCHEMA
from .base import AgentBackend

DEFAULT_TIMEOUT = 180


class CodexCliBackend(AgentBackend):
    def __init__(self, model: str, *, timeout: int = DEFAULT_TIMEOUT):
        self.model = model
        self.timeout = timeout
        self.label = f"cli/openai {model}"

    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            schema_path = tdir / "contract.schema.json"
            out_path = tdir / "out.json"
            schema_path.write_text(json.dumps(RESULT_JSON_SCHEMA))

            # The system prompt and the batch are combined into the single prompt
            # delivered on stdin; Codex has no separate system-prompt flag.
            prompt = f"{system_prompt}\n\nINPUT BATCH:\n{batch_json}"

            cmd = [
                "codex",
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--ask-for-approval",
                "never",
                "--model",
                self.model,
                "--output-schema",
                str(schema_path),
                "-o",
                str(out_path),
            ]

            # CODEX_API_KEY only for this invocation, never exported globally.
            env = dict(os.environ)
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )

            if out_path.exists():
                content = out_path.read_text().strip()
                if content:
                    return content

            if proc.returncode != 0:
                raise RuntimeError(
                    f"codex exited {proc.returncode}: {proc.stderr.strip()[:500]}"
                )

            # Fallback: scan the JSONL stream for the final agent message text.
            return _extract_from_jsonl(proc.stdout)

    def usage(self) -> Optional[dict]:
        return None


def _extract_from_jsonl(stream: str) -> str:
    """Return the text of the last agent_message / item.completed event."""
    last_text = ""
    for line in stream.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        etype = evt.get("type") or evt.get("event")
        if etype in ("agent_message", "item.completed"):
            text = (
                evt.get("text")
                or (evt.get("message") or {}).get("text")
                or (evt.get("item") or {}).get("text")
            )
            if text:
                last_text = text
    if not last_text:
        raise RuntimeError("no agent message found in codex JSONL output")
    return last_text
