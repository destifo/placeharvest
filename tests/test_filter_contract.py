"""Tests for placeharvest.filter.contract + runner with a mock backend.

No network or LLM calls — a FakeBackend returns a canned string per test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from placeharvest.filter import contract
from placeharvest.filter import runner
from placeharvest.filter.backends.base import AgentBackend
from placeharvest.filter.contract import (
    INSTRUCTIONS_VERSION,
    BATCH_FIELDS,
    BatchResult,
    build_batch_request,
    extract_json_object,
    parse_batch_result,
    project_record,
)
from placeharvest.filter.runner import RunStats, _reconcile, process_batch, run_filter
from placeharvest.state import FilterState


# --------------------------------------------------------------------------- #
# Fake backend
# --------------------------------------------------------------------------- #


class FakeBackend(AgentBackend):
    """Mock backend returning canned output. No network.

    ``responder`` maps from a batch's place_ids to the raw string the backend
    should return. By default returns a perfectly-formed contract response that
    keeps every place in the batch.
    """

    label = "fake"

    def __init__(self, responder=None, fixed=None):
        self._responder = responder
        self._fixed = fixed
        self.calls = []

    def run_batch(self, batch_json: str, system_prompt: str) -> str:
        self.calls.append(batch_json)
        if self._fixed is not None:
            return self._fixed
        req = json.loads(batch_json)
        if self._responder is not None:
            return self._responder(req)
        # Default: keep every place in the batch.
        results = [
            {"place_id": p["place_id"], "verdict": "keep", "confidence": 0.9,
             "reason": "ok"}
            for p in req["places"]
        ]
        return json.dumps({"batch_id": req["batch_id"], "results": results})


def rec(place_id: str, **extra) -> dict:
    """A realistic NDJSON record. ``types`` is always present, mirroring the
    fetcher output (``project_record`` requires it to be a list)."""
    base = {"place_id": place_id, "name": place_id.upper(), "types": ["store"]}
    base.update(extra)
    return base


def write_ndjson(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def read_ndjson(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# contract.extract_json_object
# --------------------------------------------------------------------------- #


def test_extract_strips_json_fences():
    raw = '```json\n{"batch_id": 0, "results": []}\n```'
    assert extract_json_object(raw) == '{"batch_id": 0, "results": []}'


def test_extract_strips_bare_fences():
    raw = '```\n{"a": 1}\n```'
    assert extract_json_object(raw) == '{"a": 1}'


def test_extract_first_object_from_prose():
    raw = 'Here is the result you asked for:\n{"batch_id": 1, "results": []} thanks!'
    assert extract_json_object(raw) == '{"batch_id": 1, "results": []}'


def test_extract_handles_nested_braces():
    raw = 'noise {"a": {"b": {"c": 1}}, "d": 2} trailing'
    assert extract_json_object(raw) == '{"a": {"b": {"c": 1}}, "d": 2}'


def test_extract_ignores_braces_inside_strings():
    raw = '{"reason": "a } brace { inside a string"}'
    assert extract_json_object(raw) == raw


def test_extract_ignores_escaped_quote_in_string():
    raw = '{"reason": "she said \\"} weird {\\" loudly"}'
    assert extract_json_object(raw) == raw
    # And it actually parses back.
    assert json.loads(extract_json_object(raw))["reason"] == 'she said "} weird {" loudly'


def test_extract_raises_when_no_object():
    with pytest.raises(ValueError, match="no JSON object"):
        extract_json_object("just some prose, no json here")


def test_extract_raises_on_unbalanced():
    with pytest.raises(ValueError, match="unbalanced"):
        extract_json_object('prefix {"a": 1, "b": {"c": 2}')


# --------------------------------------------------------------------------- #
# contract.parse_batch_result
# --------------------------------------------------------------------------- #


def test_parse_valid_json():
    raw = json.dumps(
        {
            "batch_id": 7,
            "results": [
                {"place_id": "p1", "verdict": "keep", "confidence": 0.5, "reason": "y"},
                {"place_id": "p2", "verdict": "reject"},
            ],
        }
    )
    res = parse_batch_result(raw)
    assert isinstance(res, BatchResult)
    assert res.batch_id == 7
    assert [r.verdict for r in res.results] == ["keep", "reject"]
    assert res.results[1].confidence is None


def test_parse_coerces_out_of_enum_verdict():
    raw = json.dumps(
        {"batch_id": 0, "results": [{"place_id": "p1", "verdict": "maybe"}]}
    )
    res = parse_batch_result(raw)
    assert res.results[0].verdict == "uncertain"


def test_parse_clamps_confidence_to_unit_interval():
    raw = json.dumps(
        {
            "batch_id": 0,
            "results": [
                {"place_id": "hi", "verdict": "keep", "confidence": 3.7},
                {"place_id": "lo", "verdict": "keep", "confidence": -2.0},
            ],
        }
    )
    res = parse_batch_result(raw)
    assert res.results[0].confidence == 1.0
    assert res.results[1].confidence == 0.0


def test_parse_invalid_json_raises_valueerror():
    # Braces are balanced (so extraction succeeds) but the contents are not
    # valid JSON, so json.loads fails inside parse_batch_result.
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_batch_result("{not valid json at all}")


def test_parse_extracts_from_fenced_prose():
    raw = 'Sure!\n```json\n{"batch_id": 2, "results": []}\n```\nDone.'
    res = parse_batch_result(raw)
    assert res.batch_id == 2 and res.results == []


# --------------------------------------------------------------------------- #
# contract.build_batch_request / project_record
# --------------------------------------------------------------------------- #


def test_project_record_only_keeps_batch_fields():
    record = {
        "place_id": "abc",
        "name": "Acme",
        "primary_type": "store",
        "types": ["store", "point_of_interest"],
        "formatted_address": "1 Main St",
        "website": "http://acme.test",
        "editorial_summary": "a place",
        "rating": 4.2,
        "user_rating_count": 10,
        "business_status": "OPERATIONAL",
        # extraneous fields that must be dropped:
        "country_code": "US",
        "reviews": ["secret"],
        "location": {"lat": 1.0, "lng": 2.0},
    }
    item = project_record(record)
    dumped = item.model_dump()
    assert set(dumped.keys()) == set(BATCH_FIELDS)
    assert "country_code" not in dumped
    assert "reviews" not in dumped
    assert dumped["name"] == "Acme"
    assert dumped["types"] == ["store", "point_of_interest"]


def test_project_record_missing_types_does_not_crash():
    # A record omitting the non-optional `types` list must default to [] rather
    # than raising a ValidationError that would sink the whole batch.
    item = project_record({"place_id": "X", "name": "No Types Co"})
    assert item.place_id == "X"
    assert item.types == []


def test_build_batch_request_carries_target_and_batch_id():
    records = [rec("p1", name="One"), rec("p2", name="Two")]
    req = build_batch_request(records, target="golf simulators", batch_id=42)
    assert req.batch_id == 42
    assert req.target == "golf simulators"
    assert req.instructions_version == INSTRUCTIONS_VERSION
    assert [p.place_id for p in req.places] == ["p1", "p2"]
    # Projection applied per item.
    assert all(set(p.model_dump().keys()) == set(BATCH_FIELDS) for p in req.places)


# --------------------------------------------------------------------------- #
# runner._reconcile
# --------------------------------------------------------------------------- #


def _ri(pid, verdict="keep"):
    return contract.ResultItem(place_id=pid, verdict=verdict)


def test_reconcile_all_present():
    batch = [{"place_id": "a"}, {"place_id": "b"}]
    by_id = _reconcile([_ri("a", "keep"), _ri("b", "reject")], batch)
    assert by_id["a"].verdict == "keep"
    assert by_id["b"].verdict == "reject"


def test_reconcile_drops_hallucinated_id():
    batch = [{"place_id": "a"}]
    by_id = _reconcile([_ri("a"), _ri("ghost")], batch)
    assert set(by_id) == {"a"}
    assert "ghost" not in by_id


def test_reconcile_omitted_id_becomes_uncertain():
    batch = [{"place_id": "a"}, {"place_id": "b"}]
    by_id = _reconcile([_ri("a", "keep")], batch)
    assert by_id["b"].verdict == "uncertain"
    assert "omitted" in by_id["b"].reason


def test_reconcile_keeps_first_duplicate():
    batch = [{"place_id": "a"}]
    by_id = _reconcile([_ri("a", "keep"), _ri("a", "reject")], batch)
    assert by_id["a"].verdict == "keep"


# --------------------------------------------------------------------------- #
# runner.run_filter — happy path
# --------------------------------------------------------------------------- #


def _filter_field(rec):
    return rec["_filter"]


def test_run_filter_end_to_end_merges_verdicts(tmp_path):
    records = [
        rec("p1", name="One", country_code="US"),
        rec("p2", name="Two", country_code="US"),
        rec("p3", name="Three", country_code="GB"),
    ]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    write_ndjson(infile, records)

    def responder(req):
        verdicts = {"p1": "keep", "p2": "reject", "p3": "uncertain"}
        results = [
            {"place_id": p["place_id"], "verdict": verdicts[p["place_id"]],
             "confidence": 0.8, "reason": "r"}
            for p in req["places"]
        ]
        return json.dumps({"batch_id": req["batch_id"], "results": results})

    backend = FakeBackend(responder=responder)
    stats = run_filter(backend, infile, outfile, target="anything", batch_size=50)

    out = read_ndjson(outfile)
    assert len(out) == len(records)  # count == input
    verdicts = {r["place_id"]: _filter_field(r)["verdict"] for r in out}
    assert verdicts == {"p1": "keep", "p2": "reject", "p3": "uncertain"}

    # Every record has _filter with backend label, instructions_version, batch_id.
    for r in out:
        f = _filter_field(r)
        assert f["backend"] == "fake"
        assert f["instructions_version"] == INSTRUCTIONS_VERSION
        assert f["batch_id"] == 0

    assert (stats.keep, stats.reject, stats.uncertain) == (1, 1, 1)
    assert stats.batches_ok == 1 and stats.batches_failed == 0


def test_run_filter_drops_hallucinated_place_id(tmp_path):
    records = [rec("p1", name="One", country_code="US")]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    write_ndjson(infile, records)

    def responder(req):
        results = [
            {"place_id": "p1", "verdict": "keep", "confidence": 0.9, "reason": "ok"},
            {"place_id": "GHOST", "verdict": "keep", "confidence": 0.9, "reason": "x"},
        ]
        return json.dumps({"batch_id": req["batch_id"], "results": results})

    backend = FakeBackend(responder=responder)
    run_filter(backend, infile, outfile, target="anything")

    out = read_ndjson(outfile)
    # Hallucinated id never appears in output; only real input records do.
    assert [r["place_id"] for r in out] == ["p1"]
    assert _filter_field(out[0])["verdict"] == "keep"


def test_run_filter_omitted_place_id_is_uncertain(tmp_path):
    records = [
        rec("p1", name="One", country_code="US"),
        rec("p2", name="Two", country_code="US"),
    ]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    write_ndjson(infile, records)

    def responder(req):
        # Model only answers for p1, silently omitting p2.
        results = [
            {"place_id": "p1", "verdict": "keep", "confidence": 0.9, "reason": "ok"}
        ]
        return json.dumps({"batch_id": req["batch_id"], "results": results})

    backend = FakeBackend(responder=responder)
    run_filter(backend, infile, outfile, target="anything")

    out = read_ndjson(outfile)
    by_id = {r["place_id"]: _filter_field(r) for r in out}
    assert by_id["p1"]["verdict"] == "keep"
    assert by_id["p2"]["verdict"] == "uncertain"
    assert "omitted" in by_id["p2"]["reason"]


# --------------------------------------------------------------------------- #
# runner.process_batch — garbage backend (retry/split, never lose a record)
# --------------------------------------------------------------------------- #


def test_process_batch_single_item_garbage_marks_uncertain():
    backend = FakeBackend(fixed="total garbage, no json")
    batch = [rec("only")]
    by_id, ok = process_batch(backend, batch, target="t", batch_id=0, max_retries=2)
    assert ok is False
    assert by_id["only"].verdict == "uncertain"
    # Retried max_retries + 1 times before giving up.
    assert len(backend.calls) == 3


def test_process_batch_multi_item_garbage_splits_and_keeps_all():
    backend = FakeBackend(fixed="not json")
    batch = [rec(f"p{i}") for i in range(4)]
    by_id, ok = process_batch(backend, batch, target="t", batch_id=0, max_retries=1)
    assert ok is False
    # Every input still present, all uncertain — nothing lost.
    assert set(by_id) == {"p0", "p1", "p2", "p3"}
    assert all(item.verdict == "uncertain" for item in by_id.values())


def test_run_filter_garbage_backend_keeps_every_record_uncertain(tmp_path):
    records = [rec(f"p{i}", country_code="US") for i in range(5)]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    write_ndjson(infile, records)

    backend = FakeBackend(fixed="!!! not json at all !!!")
    stats = run_filter(backend, infile, outfile, target="anything", batch_size=5)

    out = read_ndjson(outfile)
    assert len(out) == len(records)
    assert all(_filter_field(r)["verdict"] == "uncertain" for r in out)
    assert stats.uncertain == len(records)
    assert stats.batches_ok == 0 and stats.batches_failed == 1


# --------------------------------------------------------------------------- #
# runner.run_filter — resume
# --------------------------------------------------------------------------- #


def test_run_filter_resume_skips_done_batches(tmp_path):
    records = [rec(f"p{i}", country_code="US") for i in range(4)]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    state_path = tmp_path / "run.state.json"
    write_ndjson(infile, records)

    # batch_size=2 -> two batches (ids 0 and 1).
    first = FakeBackend()
    run_filter(
        first, infile, outfile, target="t", batch_size=2,
        resume=True, state_path=state_path,
    )
    assert len(first.calls) == 2
    assert len(read_ndjson(outfile)) == 4

    # State persisted both batch ids.
    st = FilterState.load(state_path)
    assert st.done_batches == {0, 1}

    # Resume: backend must not be called again; output unchanged (appended to).
    second = FakeBackend()
    run_filter(
        second, infile, outfile, target="t", batch_size=2,
        resume=True, state_path=state_path,
    )
    assert second.calls == []  # all batches skipped
    assert len(read_ndjson(outfile)) == 4  # no duplicate writes


def test_run_filter_resume_processes_remaining_batches(tmp_path):
    records = [rec(f"p{i}", country_code="US") for i in range(4)]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    state_path = tmp_path / "run.state.json"
    write_ndjson(infile, records)

    # Pre-seed state: pretend batch 0 was already done and written.
    seeded = FilterState(done_batches={0}, path=state_path)
    seeded.save()
    # Output already contains batch 0's two records (resume appends).
    write_ndjson(outfile, records[:2])

    backend = FakeBackend()
    run_filter(
        backend, infile, outfile, target="t", batch_size=2,
        resume=True, state_path=state_path,
    )
    # Only batch 1 should have been dispatched.
    assert len(backend.calls) == 1
    out = read_ndjson(outfile)
    assert {r["place_id"] for r in out} == {"p0", "p1", "p2", "p3"}


# --------------------------------------------------------------------------- #
# RunStats.per_country tally
# --------------------------------------------------------------------------- #


def test_run_filter_per_country_tally(tmp_path):
    records = [
        rec("u1", country_code="US"),
        rec("u2", country_code="US"),
        rec("g1", country_code="GB"),
        rec("x1"),  # no country_code -> "??"
    ]
    infile = tmp_path / "in.ndjson"
    outfile = tmp_path / "out.ndjson"
    write_ndjson(infile, records)

    def responder(req):
        verdicts = {"u1": "keep", "u2": "reject", "g1": "keep", "x1": "uncertain"}
        results = [
            {"place_id": p["place_id"], "verdict": verdicts[p["place_id"]],
             "confidence": 0.7, "reason": "r"}
            for p in req["places"]
        ]
        return json.dumps({"batch_id": req["batch_id"], "results": results})

    backend = FakeBackend(responder=responder)
    stats = run_filter(backend, infile, outfile, target="t", batch_size=50)

    assert stats.per_country["US"] == {"keep": 1, "reject": 1, "uncertain": 0}
    assert stats.per_country["GB"] == {"keep": 1, "reject": 0, "uncertain": 0}
    assert stats.per_country["??"] == {"keep": 0, "reject": 0, "uncertain": 1}
    # Totals consistent with per-country sums.
    assert stats.keep == 2 and stats.reject == 1 and stats.uncertain == 1


def test_run_filter_requires_target(tmp_path):
    infile = tmp_path / "in.ndjson"
    write_ndjson(infile, [rec("p1")])
    with pytest.raises(ValueError, match="target"):
        run_filter(FakeBackend(), infile, tmp_path / "out.ndjson", target="")
