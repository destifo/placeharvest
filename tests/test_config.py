"""Tests for placeharvest.config."""

from __future__ import annotations

import os

import pytest

from placeharvest.config import (
    DEFAULT_MODELS,
    ConfigError,
    build_filter_config,
    load_dotenv,
    load_profile,
    require_google_key,
    resolve_queries,
    validate_filter_matrix,
)


# --- resolve_queries -------------------------------------------------------


def test_resolve_queries_cli_wins_dedup_order_preserved():
    queries = resolve_queries(
        "berlin",
        cli_queries=["cafe", "bar", "cafe", "park"],
        profile={"queries": {"default": ["ignored"]}},
    )
    assert queries == ["cafe", "bar", "park"]


def test_resolve_queries_profile_default_merged_with_region():
    profile = {"queries": {"default": ["cafe"], "berlin": ["club", "cafe"]}}
    assert resolve_queries("berlin", profile=profile) == ["cafe", "club"]


def test_resolve_queries_bare_list_applies_to_all_regions():
    profile = {"queries": ["cafe", "bar"]}
    assert resolve_queries("anywhere", profile=profile) == ["cafe", "bar"]


def test_resolve_queries_raises_when_nothing_supplied():
    with pytest.raises(ConfigError):
        resolve_queries("berlin")

    with pytest.raises(ConfigError):
        resolve_queries("berlin", profile={"queries": {"default": []}})


# --- require_google_key ----------------------------------------------------


def test_require_google_key_returns_from_env_dict():
    assert require_google_key(env={"GOOGLE_MAPS_API_KEY": "abc123"}) == "abc123"


def test_require_google_key_raises_when_absent():
    with pytest.raises(ConfigError):
        require_google_key(env={})


# --- build_filter_config ---------------------------------------------------


def test_build_filter_config_defaults():
    cfg = build_filter_config()
    assert cfg.mode == "api"
    assert cfg.provider == "anthropic"
    assert cfg.batch_size == 50


def test_build_filter_config_flags_override_profile():
    profile = {
        "filter": {
            "mode": "cli",
            "provider": "anthropic",
            "model": "from-profile",
            "batch_size": 10,
            "target": "profile-target",
        }
    }
    cfg = build_filter_config(
        profile=profile,
        mode="api",
        provider="openai",
        model="from-flag",
        batch_size=99,
        target="flag-target",
    )
    assert cfg.mode == "api"
    assert cfg.provider == "openai"
    assert cfg.model == "from-flag"
    assert cfg.batch_size == 99
    assert cfg.target == "flag-target"


def test_build_filter_config_uses_profile_when_no_flags():
    profile = {"filter": {"mode": "cli", "provider": "openai", "batch_size": 7}}
    cfg = build_filter_config(profile=profile)
    assert cfg.mode == "cli"
    assert cfg.provider == "openai"
    assert cfg.batch_size == 7


def test_resolved_model_falls_back_to_default_models():
    cfg = build_filter_config(mode="cli", provider="anthropic")
    assert cfg.model is None
    assert cfg.resolved_model() == DEFAULT_MODELS[("cli", "anthropic")]


def test_resolved_model_respects_explicit_model():
    cfg = build_filter_config(model="my-model")
    assert cfg.resolved_model() == "my-model"


# --- validate_filter_matrix ------------------------------------------------


@pytest.mark.parametrize(
    "mode,provider",
    [
        ("api", "anthropic"),
        ("api", "openai"),
        ("cli", "anthropic"),
        ("cli", "openai"),
    ],
)
def test_validate_filter_matrix_accepts_valid_combos(mode, provider):
    # check_runtime=False skips binary/SDK/key preflight.
    validate_filter_matrix(mode, provider, check_runtime=False)


def test_validate_filter_matrix_rejects_invalid_mode():
    with pytest.raises(ConfigError):
        validate_filter_matrix("nope", "anthropic", check_runtime=False)


def test_validate_filter_matrix_rejects_invalid_provider():
    with pytest.raises(ConfigError):
        validate_filter_matrix("api", "nope", check_runtime=False)


# --- load_profile ----------------------------------------------------------


def test_load_profile_none_returns_empty_dict():
    assert load_profile(None) == {}


def test_load_profile_missing_path_raises():
    with pytest.raises(ConfigError):
        load_profile("/nonexistent/path/profile.yaml")


def test_load_profile_parses_yaml(tmp_path):
    p = tmp_path / "profile.yaml"
    p.write_text("filter:\n  mode: cli\nqueries:\n  - cafe\n")
    data = load_profile(p)
    assert data == {"filter": {"mode": "cli"}, "queries": ["cafe"]}


# --- load_dotenv -----------------------------------------------------------


def test_load_dotenv_only_sets_missing_vars(tmp_path, monkeypatch):
    monkeypatch.setenv("PH_EXISTING", "original")
    monkeypatch.delenv("PH_NEW", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "\n"
        'PH_EXISTING="overwritten"\n'
        "PH_NEW=fresh\n"
    )

    load_dotenv(env_file)

    # existing var is NOT overwritten
    assert os.environ["PH_EXISTING"] == "original"
    # missing var gets set, with quotes stripped
    assert os.environ["PH_NEW"] == "fresh"
