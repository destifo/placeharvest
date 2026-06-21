"""Configuration: env vars + profile YAML, and validation of the filter matrix.

Two credential domains live here:

  * The fetcher reads only ``GOOGLE_MAPS_API_KEY``.
  * The filter reads whichever credential its configured ``(mode, provider)``
    needs — or none, in ``cli`` mode riding a logged-in session.

The mode/provider matrix is validated eagerly with precise error messages so
impossible combinations fail at startup rather than mid-run.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

VALID_MODES = ("api", "cli")
VALID_PROVIDERS = ("anthropic", "openai")

DEFAULT_MODELS: dict[tuple[str, str], str] = {
    ("api", "anthropic"): "claude-sonnet-4-6",
    ("api", "openai"): "gpt-5.1",
    ("cli", "anthropic"): "sonnet",
    ("cli", "openai"): "gpt-5.1",
}


class ConfigError(Exception):
    """Raised for any misconfiguration that should fail fast with a clear message."""


@dataclass
class FilterConfig:
    mode: str = "api"
    provider: str = "anthropic"
    model: Optional[str] = None
    batch_size: int = 50
    target: Optional[str] = None
    cli_bare: bool = True

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return DEFAULT_MODELS[(self.mode, self.provider)]


@dataclass
class FetchConfig:
    regions: list[str] = field(default_factory=list)
    queries_default: list[str] = field(default_factory=list)
    queries_by_region: dict[str, list[str]] = field(default_factory=dict)
    max_depth: int = 3


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader: only sets vars not already in the environment.

    Avoids a hard python-dotenv dependency. Lines are ``KEY=VALUE``; blanks and
    ``#`` comments are skipped; existing env vars win.
    """
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_profile(path: str | os.PathLike | None) -> dict[str, Any]:
    """Load a profile YAML into a plain dict (empty dict if no path)."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"profile not found: {path}")
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"profile must be a YAML mapping: {path}")
    return data


def require_google_key(env: Optional[dict[str, str]] = None) -> str:
    """Return GOOGLE_MAPS_API_KEY or fail fast — the only secret the fetcher reads."""
    env = env if env is not None else dict(os.environ)
    key = env.get("GOOGLE_MAPS_API_KEY")
    if not key:
        raise ConfigError(
            "GOOGLE_MAPS_API_KEY is not set. Export it or put it in a .env file. "
            "It is the only secret the fetcher reads."
        )
    return key


def validate_filter_matrix(
    mode: str,
    provider: str,
    *,
    cli_bare: bool = True,
    env: Optional[dict[str, str]] = None,
    check_runtime: bool = True,
) -> None:
    """Reject impossible (mode, provider) combos early, naming the missing piece.

    Validation has two layers:
      1. enum membership (always checked);
      2. runtime preflight (binary on PATH for cli; SDK extra installed + key
         present for api) — skipped when ``check_runtime=False`` so config can
         be validated in environments without the credential (e.g. tests).
    """
    env = env if env is not None else dict(os.environ)

    if mode not in VALID_MODES:
        raise ConfigError(f"--mode must be one of {VALID_MODES}, got {mode!r}")
    if provider not in VALID_PROVIDERS:
        raise ConfigError(
            f"--provider must be one of {VALID_PROVIDERS}, got {provider!r}"
        )

    if not check_runtime:
        return

    if mode == "cli" and provider == "anthropic":
        if shutil.which("claude") is None:
            raise ConfigError(
                "--mode cli --provider anthropic requires the 'claude' binary on "
                "PATH. Install Claude Code, or use --mode api."
            )
        if cli_bare and not env.get("ANTHROPIC_API_KEY"):
            raise ConfigError(
                "--mode cli --provider anthropic with --cli-bare requires "
                "ANTHROPIC_API_KEY. Set it, or pass --no-cli-bare to ride a "
                "logged-in `claude` session."
            )
    elif mode == "cli" and provider == "openai":
        if shutil.which("codex") is None:
            raise ConfigError(
                "--mode cli --provider openai requires the 'codex' binary on PATH. "
                "Install Codex, or use --mode api."
            )
        # CODEX_API_KEY is set per-invocation; a logged-in session is also valid,
        # so we cannot reliably preflight the credential here.
    elif mode == "api" and provider == "anthropic":
        if not _module_available("anthropic"):
            raise ConfigError(
                "--mode api --provider anthropic requires the anthropic SDK. "
                "Install it with: pip install placeharvest[anthropic]"
            )
        if not env.get("ANTHROPIC_API_KEY"):
            raise ConfigError(
                "--mode api --provider anthropic requires ANTHROPIC_API_KEY."
            )
    elif mode == "api" and provider == "openai":
        if not _module_available("openai"):
            raise ConfigError(
                "--mode api --provider openai requires the openai SDK. "
                "Install it with: pip install placeharvest[openai]"
            )
        if not env.get("OPENAI_API_KEY"):
            raise ConfigError(
                "--mode api --provider openai requires OPENAI_API_KEY."
            )


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def build_filter_config(
    *,
    profile: Optional[dict[str, Any]] = None,
    mode: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    batch_size: Optional[int] = None,
    target: Optional[str] = None,
    cli_bare: Optional[bool] = None,
) -> FilterConfig:
    """Merge profile ``filter:`` block with CLI flags (flags win)."""
    pf = (profile or {}).get("filter", {}) or {}
    return FilterConfig(
        mode=(mode or pf.get("mode") or "api"),
        provider=(provider or pf.get("provider") or "anthropic"),
        model=(model or pf.get("model")),
        batch_size=int(batch_size or pf.get("batch_size") or 50),
        target=(target or pf.get("target")),
        cli_bare=(pf.get("cli_bare", True) if cli_bare is None else cli_bare),
    )


def resolve_queries(
    region: str,
    *,
    cli_queries: Optional[list[str]] = None,
    profile: Optional[dict[str, Any]] = None,
) -> list[str]:
    """Resolve search terms for a region, per precedence in the spec §3.3.

    Precedence: CLI ``--query`` (repeatable) wins outright; else the profile's
    ``queries:`` block (``default`` merged with a per-region list); else error.
    """
    if cli_queries:
        return list(dict.fromkeys(cli_queries))  # dedup, preserve order

    qblock = (profile or {}).get("queries", {}) or {}
    if isinstance(qblock, list):  # a bare list applies to all regions
        terms = list(qblock)
    else:
        terms = list(qblock.get("default", []) or [])
        terms += list(qblock.get(region, []) or [])

    terms = list(dict.fromkeys(terms))
    if not terms:
        raise ConfigError(
            f"no search terms for region {region!r}. Pass --query (repeatable) or "
            "define a queries: block in the profile. The package has no default term."
        )
    return terms
