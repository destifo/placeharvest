"""Tests for placeharvest.report: build_report, Report.as_text, export_csvs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from placeharvest.report import CSV_COLUMNS, build_report, export_csvs


def _write_ndjson(path: Path, records: list[dict]) -> Path:
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return path


@pytest.fixture
def records() -> list[dict]:
    return [
        {
            "place_id": "p1",
            "name": "Bravo Cafe",
            "country_code": "US",
            "business_status": "OPERATIONAL",
            "_filter": {"verdict": "keep", "confidence": 0.9, "reason": "good", "backend": "openai"},
        },
        {
            "place_id": "p2",
            "name": "Alpha Diner",
            "country_code": "US",
            "business_status": "CLOSED_PERMANENTLY",
            "_filter": {"verdict": "uncertain", "confidence": 0.5, "reason": "maybe", "backend": "anthropic"},
        },
        {
            "place_id": "p3",
            "name": "Cairo Grill",
            "country_code": "EG",
            "_filter": {"verdict": "reject", "confidence": 0.1, "reason": "no", "backend": "anthropic"},
            # spillover: dist (2.0) > radius_m/1000 (1.0)
            "_source_tile": {"radius_m": 1000},
            "_dist_from_tile_center_km": 2.0,
        },
        {
            "place_id": "p4",
            "name": "Delta Bistro",
            "country_code": "EG",
            "_filter": {"verdict": "keep", "confidence": 0.8, "reason": "yes", "backend": "anthropic"},
            # within radius: dist (0.5) <= radius_m/1000 (1.0), not spillover
            "_source_tile": {"radius_m": 1000},
            "_dist_from_tile_center_km": 0.5,
        },
        {
            # no _filter -> unfiltered, excluded from CSVs
            "place_id": "p5",
            "name": "Echo Tavern",
            "country_code": "US",
        },
    ]


@pytest.fixture
def ndjson(tmp_path: Path, records: list[dict]) -> Path:
    return _write_ndjson(tmp_path / "filtered.ndjson", records)


def test_build_report_totals(ndjson: Path):
    rep = build_report(ndjson)
    assert rep.total == 5
    assert rep.keep == 2
    assert rep.reject == 1
    assert rep.uncertain == 1
    assert rep.unfiltered == 1


def test_build_report_per_country(ndjson: Path):
    rep = build_report(ndjson)
    assert rep.per_country == {
        "US": {"keep": 1, "reject": 0, "uncertain": 1},
        "EG": {"keep": 1, "reject": 1, "uncertain": 0},
    }


def test_build_report_closed_permanently(ndjson: Path):
    rep = build_report(ndjson)
    assert rep.closed_permanently == 1


def test_build_report_spillover(ndjson: Path):
    rep = build_report(ndjson)
    # only p3 exceeds radius_m/1000; p4 is within radius
    assert rep.spillover == 1


def test_build_report_backend_from_first_filter(ndjson: Path):
    rep = build_report(ndjson)
    # first filtered record (p1) wins
    assert rep.backend == "openai"


def test_as_text_headline_numbers(ndjson: Path):
    text = build_report(ndjson).as_text()
    assert "total records:        5" in text
    assert "keep:               2" in text
    assert "reject:             1" in text
    assert "uncertain:          1" in text
    assert "unfiltered:         1" in text
    assert "CLOSED_PERMANENTLY:   1" in text
    assert "spillover (beyond tile radius): 1" in text
    assert "backend:              openai" in text


def test_as_text_per_country_lines(ndjson: Path):
    text = build_report(ndjson).as_text()
    # per-country buckets rendered as "keep / reject / uncertain"
    assert "  EG: 1 / 1 / 0" in text
    assert "  US: 1 / 0 / 1" in text


def test_export_csvs_writes_keep_and_uncertain_not_reject(ndjson: Path, tmp_path: Path):
    out_dir = tmp_path / "out"
    written = export_csvs(ndjson, out_dir)

    assert set(written) == {"keep", "uncertain"}
    assert (out_dir / "keep.csv").exists()
    assert (out_dir / "uncertain.csv").exists()
    assert not (out_dir / "reject.csv").exists()


def test_export_csvs_columns_and_content(ndjson: Path, tmp_path: Path):
    out_dir = tmp_path / "out"
    export_csvs(ndjson, out_dir)

    with (out_dir / "keep.csv").open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        rows = list(reader)

    # keep records: p1 (US, Bravo Cafe) and p4 (EG, Delta Bistro)
    # excludes the unfiltered p5 (no _filter)
    names = [r["name"] for r in rows]
    assert names == ["Delta Bistro", "Bravo Cafe"]  # sorted by country (EG, US) then name

    # verdict/confidence/reason populated from _filter
    delta = rows[0]
    assert delta["verdict"] == "keep"
    assert delta["confidence"] == "0.8"
    assert delta["reason"] == "yes"
    assert delta["country_code"] == "EG"


def test_export_csvs_sorted_by_country_then_name(tmp_path: Path):
    recs = [
        {"place_id": "a", "name": "Zeta", "country_code": "US", "_filter": {"verdict": "keep"}},
        {"place_id": "b", "name": "Alpha", "country_code": "US", "_filter": {"verdict": "keep"}},
        {"place_id": "c", "name": "Mango", "country_code": "EG", "_filter": {"verdict": "keep"}},
    ]
    path = _write_ndjson(tmp_path / "in.ndjson", recs)
    out_dir = tmp_path / "out"
    export_csvs(path, out_dir)

    with (out_dir / "keep.csv").open() as f:
        rows = list(csv.DictReader(f))

    order = [(r["country_code"], r["name"]) for r in rows]
    assert order == [("EG", "Mango"), ("US", "Alpha"), ("US", "Zeta")]


def test_export_csvs_excludes_unfiltered(ndjson: Path, tmp_path: Path):
    out_dir = tmp_path / "out"
    export_csvs(ndjson, out_dir)

    with (out_dir / "keep.csv").open() as f:
        place_ids = {r["place_id"] for r in csv.DictReader(f)}
    with (out_dir / "uncertain.csv").open() as f:
        place_ids |= {r["place_id"] for r in csv.DictReader(f)}

    # p5 has no _filter and must not appear in any CSV
    assert "p5" not in place_ids
