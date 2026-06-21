"""Tests for the backend factory and the filter-matrix runtime preflight.

These are hermetic: no real anthropic/openai SDKs and no claude/codex binaries
are required. The runtime preflight is driven by monkeypatching
``placeharvest.config.shutil.which`` and ``placeharvest.config._module_available``
and by passing a controlled ``env`` dict, so each branch of
``validate_filter_matrix`` is exercised in isolation.
"""

import pytest

from placeharvest import config
from placeharvest.config import ConfigError, validate_filter_matrix
from placeharvest.filter.backends.base import make_backend
from placeharvest.filter.backends.claude_cli import ClaudeCliBackend
from placeharvest.filter.backends.codex_cli import CodexCliBackend


# --- enum validation (always checked) -------------------------------------


def test_invalid_mode_rejected_by_enum():
    with pytest.raises(ConfigError, match="--mode must be one of"):
        validate_filter_matrix("nope", "anthropic", env={}, check_runtime=False)


def test_invalid_provider_rejected_by_enum():
    with pytest.raises(ConfigError, match="--provider must be one of"):
        validate_filter_matrix("api", "nope", env={}, check_runtime=False)


# --- cli / anthropic ------------------------------------------------------


def test_cli_anthropic_missing_claude_binary(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: None)
    with pytest.raises(ConfigError, match=r"'claude' binary on\s+PATH"):
        validate_filter_matrix("cli", "anthropic", env={}, check_runtime=True)


def test_cli_anthropic_bare_without_api_key(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: "/usr/bin/claude")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        validate_filter_matrix(
            "cli", "anthropic", cli_bare=True, env={}, check_runtime=True
        )


def test_cli_anthropic_bare_with_api_key_passes(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: "/usr/bin/claude")
    # Should not raise: binary present and key present.
    validate_filter_matrix(
        "cli",
        "anthropic",
        cli_bare=True,
        env={"ANTHROPIC_API_KEY": "sk-test"},
        check_runtime=True,
    )


def test_cli_anthropic_no_bare_skips_key_check(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: "/usr/bin/claude")
    # --no-cli-bare rides a logged-in session, so no key is required.
    validate_filter_matrix(
        "cli", "anthropic", cli_bare=False, env={}, check_runtime=True
    )


# --- cli / openai ---------------------------------------------------------


def test_cli_openai_missing_codex_binary(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: None)
    with pytest.raises(ConfigError, match="codex"):
        validate_filter_matrix("cli", "openai", env={}, check_runtime=True)


def test_cli_openai_with_codex_binary_passes(monkeypatch):
    monkeypatch.setattr(config.shutil, "which", lambda _name: "/usr/bin/codex")
    # No credential preflight for codex (per-invocation key / logged-in session).
    validate_filter_matrix("cli", "openai", env={}, check_runtime=True)


# --- api / anthropic ------------------------------------------------------


def test_api_anthropic_missing_sdk(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: False)
    with pytest.raises(ConfigError, match=r"pip install placeharvest\[anthropic\]"):
        validate_filter_matrix(
            "api",
            "anthropic",
            env={"ANTHROPIC_API_KEY": "sk-test"},
            check_runtime=True,
        )


def test_api_anthropic_sdk_present_without_key(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: True)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        validate_filter_matrix("api", "anthropic", env={}, check_runtime=True)


def test_api_anthropic_sdk_and_key_passes(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: True)
    validate_filter_matrix(
        "api",
        "anthropic",
        env={"ANTHROPIC_API_KEY": "sk-test"},
        check_runtime=True,
    )


# --- api / openai ---------------------------------------------------------


def test_api_openai_missing_sdk(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: False)
    with pytest.raises(ConfigError, match=r"pip install placeharvest\[openai\]"):
        validate_filter_matrix(
            "api", "openai", env={"OPENAI_API_KEY": "sk-test"}, check_runtime=True
        )


def test_api_openai_sdk_present_without_key(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: True)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        validate_filter_matrix("api", "openai", env={}, check_runtime=True)


def test_api_openai_sdk_and_key_passes(monkeypatch):
    monkeypatch.setattr(config, "_module_available", lambda _name: True)
    validate_filter_matrix(
        "api", "openai", env={"OPENAI_API_KEY": "sk-test"}, check_runtime=True
    )


# --- make_backend routing (no preflight) ----------------------------------
#
# The anthropic/openai SDKs are not installed in the test venv, so routing to
# an api backend surfaces as the backend's own ImportError — which confirms the
# factory selected the right concrete class without us needing the SDK present.


def test_make_backend_api_anthropic_routes_to_anthropic_backend():
    with pytest.raises(ImportError, match="anthropic SDK"):
        make_backend("api", "anthropic", check_runtime=False)


def test_make_backend_api_openai_routes_to_openai_backend():
    with pytest.raises(ImportError, match="openai SDK"):
        make_backend("api", "openai", check_runtime=False)


def test_make_backend_cli_anthropic_constructs_without_sdk():
    backend = make_backend("cli", "anthropic", "sonnet", check_runtime=False)
    assert isinstance(backend, ClaudeCliBackend)
    assert backend.label == "cli/anthropic sonnet"


def test_make_backend_cli_openai_constructs_without_sdk():
    backend = make_backend("cli", "openai", "gpt-5.1", check_runtime=False)
    assert isinstance(backend, CodexCliBackend)
    assert backend.label == "cli/openai gpt-5.1"


def test_make_backend_cli_anthropic_uses_default_model():
    backend = make_backend("cli", "anthropic", check_runtime=False)
    assert isinstance(backend, ClaudeCliBackend)
    # DEFAULT_MODELS[("cli", "anthropic")] is "sonnet".
    assert backend.label == "cli/anthropic sonnet"


def test_make_backend_invalid_combo_raises_config_error():
    with pytest.raises(ConfigError, match="--mode must be one of"):
        make_backend("bogus", "anthropic", check_runtime=False)
