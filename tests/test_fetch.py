"""Tests for placeharvest.fetch orchestration + cost estimate.

No network: a FAKE PlacesClient (duck-typed, exposes search_text(body)) feeds
canned SearchResponse pages. time.sleep is monkeypatched to a no-op.
"""

from __future__ import annotations

import json

import pytest

from placeharvest import fetch
from placeharvest.fetch import RegionSpec, estimate_cost, run_fetch
from placeharvest.grid import BBox, generate_tiles
from placeharvest.places_client import (
    PAGE_SIZE,
    QuotaExhaustedError,
    SearchResponse,
)


# A 1-tile region: tiny bbox + large radius => exactly one depth-0 tile.
def make_region() -> RegionSpec:
    return RegionSpec(
        name="testland",
        bbox=BBox(south=0.0, west=0.0, north=0.001, east=0.001),
        tile_radius_km=50.0,
    )


def make_place(pid: str) -> dict:
    """Minimal raw Places API place object (only id is required by normalize)."""
    return {
        "id": pid,
        "displayName": {"text": f"Name {pid}"},
        "location": {"latitude": 1.0, "longitude": 2.0},
    }


def full_page(n: int) -> list[dict]:
    return [make_place(f"p{n}-{i}") for i in range(PAGE_SIZE)]


class FakeClient:
    """Duck-typed PlacesClient: returns queued SearchResponses per call."""

    def __init__(self, pages: list[SearchResponse]):
        self._pages = list(pages)
        self.bodies: list[dict] = []

    def search_text(self, body: dict) -> SearchResponse:
        self.bodies.append(body)
        return self._pages.pop(0)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Track sleep calls and never actually sleep."""
    calls = []
    monkeypatch.setattr(fetch.time, "sleep", lambda s: calls.append(s))
    return calls


# --------------------------------------------------------------------------- #
# estimate_cost
# --------------------------------------------------------------------------- #
def test_estimate_cost_math_and_note():
    region = make_region()
    n_tiles = len(list(generate_tiles(region.bbox, region.tile_radius_km)))
    assert n_tiles == 1  # sanity: 1-tile region

    queries = ["dentist", "plumber", "cafe"]
    avg_pages = 2.0
    est = estimate_cost(region, queries, avg_pages=avg_pages, cost_per_1k=32.0)

    assert est["tiles"] == n_tiles
    assert est["terms"] == len(queries)
    assert est["avg_pages"] == avg_pages
    assert est["estimated_requests"] == int(round(n_tiles * len(queries) * avg_pages))
    assert est["estimated_cost_usd"] == round(
        est["estimated_requests"] / 1000.0 * 32.0, 2
    )
    # 'note' warns about subdivision / saturation.
    assert "subdivision" in est["note"]
    assert "saturate" in est["note"]


def test_estimate_cost_scales_with_requests():
    region = make_region()
    one = estimate_cost(region, ["a"], avg_pages=2.0)
    three = estimate_cost(region, ["a", "b", "c"], avg_pages=2.0)

    assert three["estimated_requests"] == 3 * one["estimated_requests"]
    # Cost is derived from the (3x) request count, not 3x the rounded single
    # cost (each estimate rounds to cents independently).
    assert three["estimated_cost_usd"] == round(
        three["estimated_requests"] / 1000.0 * 32.0, 2
    )
    assert three["estimated_cost_usd"] > one["estimated_cost_usd"]

    # avg_pages scales requests too.
    more_pages = estimate_cost(region, ["a"], avg_pages=4.0)
    assert more_pages["estimated_requests"] == 2 * one["estimated_requests"]


# --------------------------------------------------------------------------- #
# run_fetch happy path + dedup
# --------------------------------------------------------------------------- #
def test_run_fetch_happy_path_writes_normalized_ndjson(tmp_path):
    region = make_region()
    out = tmp_path / "out.ndjson"

    # Page 1: 2 places + a token; page 2: 1 place, no token. Not saturated.
    pages = [
        SearchResponse([make_place("a"), make_place("b")], next_page_token="tok"),
        SearchResponse([make_place("c")], next_page_token=None),
    ]
    client = FakeClient(pages)

    stats = run_fetch(client, region, ["cafe"], out)

    assert stats.requests == 2
    assert stats.written == 3
    assert stats.duplicates == 0
    assert stats.saturated_tiles == 0

    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["place_id"] for r in lines] == ["a", "b", "c"]
    # Normalized record carries the flattened business name + source query.
    assert lines[0]["name"] == "Name a"
    assert lines[0]["_source_query"] == "cafe"
    assert lines[0]["_source_tile"]["radius_m"] == 50000.0


def test_run_fetch_dedup_across_tiles(tmp_path):
    """A 2-tile region returning an overlapping place_id writes it once."""
    region = RegionSpec(
        name="two",
        # Wide enough in longitude to produce 2 tiles at this radius.
        bbox=BBox(south=0.0, west=0.0, north=0.001, east=0.5),
        tile_radius_km=10.0,
    )
    n_tiles = len(list(generate_tiles(region.bbox, region.tile_radius_km)))
    assert n_tiles >= 2  # sanity: dedup is meaningful only with multiple tiles

    out = tmp_path / "out.ndjson"

    # Every tile/query returns the same place "dup" plus a unique one.
    pages = []
    for i in range(n_tiles):
        pages.append(
            SearchResponse(
                [make_place("dup"), make_place(f"uniq{i}")], next_page_token=None
            )
        )
    client = FakeClient(pages)

    stats = run_fetch(client, region, ["cafe"], out)

    pids = [json.loads(l)["place_id"] for l in out.read_text().splitlines()]
    assert pids.count("dup") == 1  # written once despite N tiles
    assert stats.written == n_tiles + 1  # n uniques + the single dup
    assert stats.duplicates == n_tiles - 1  # dup seen again on each later tile


# --------------------------------------------------------------------------- #
# pagination
# --------------------------------------------------------------------------- #
def test_pagination_passes_page_token_and_sleeps(tmp_path, no_sleep):
    region = make_region()
    out = tmp_path / "out.ndjson"

    pages = [
        SearchResponse([make_place("a")], next_page_token="TOKEN-123"),
        SearchResponse([make_place("b")], next_page_token=None),
    ]
    client = FakeClient(pages)

    run_fetch(client, region, ["cafe"], out)

    # >1 call for the single tile/query => paginated.
    assert len(client.bodies) == 2
    assert "pageToken" not in client.bodies[0]
    assert client.bodies[1]["pageToken"] == "TOKEN-123"
    # All other fields byte-identical aside from the token.
    expected = dict(client.bodies[0])
    expected["pageToken"] = "TOKEN-123"
    assert client.bodies[1] == expected
    # Slept once between page 1 and page 2.
    assert no_sleep == [fetch.TOKEN_SETTLE_SECONDS]


# --------------------------------------------------------------------------- #
# adaptive subdivision
# --------------------------------------------------------------------------- #
def test_saturated_tile_enqueues_four_subtiles(tmp_path):
    region = make_region()
    out = tmp_path / "out.ndjson"

    # A full 60: 3 full pages of 20. Pages 1+2 carry a token, page 3 none.
    pages = [
        SearchResponse(full_page(0), next_page_token="t1"),
        SearchResponse(full_page(1), next_page_token="t2"),
        SearchResponse(full_page(2), next_page_token=None),
        # The 4 sub-tiles each fire once (depth 1 < max_depth 3) — return empty.
        SearchResponse([], next_page_token=None),
        SearchResponse([], next_page_token=None),
        SearchResponse([], next_page_token=None),
        SearchResponse([], next_page_token=None),
    ]
    client = FakeClient(pages)

    stats = run_fetch(client, region, ["cafe"], out, max_depth=3)

    assert stats.saturated_tiles >= 1
    assert stats.subtiles_enqueued == 4
    # parent: 3 pages; 4 children: 1 page each => 7 requests.
    assert stats.requests == 7


def test_max_depth_zero_disables_subdivision(tmp_path):
    region = make_region()
    out = tmp_path / "out.ndjson"

    # Saturated parent, but max_depth=0 means no fan-out.
    pages = [
        SearchResponse(full_page(0), next_page_token="t1"),
        SearchResponse(full_page(1), next_page_token="t2"),
        SearchResponse(full_page(2), next_page_token=None),
    ]
    client = FakeClient(pages)

    stats = run_fetch(client, region, ["cafe"], out, max_depth=0)

    assert stats.saturated_tiles == 0
    assert stats.subtiles_enqueued == 0
    assert stats.requests == 3  # only the parent's 3 pages


# --------------------------------------------------------------------------- #
# quota exhaustion -> checkpoint then re-raise
# --------------------------------------------------------------------------- #
def test_quota_exhausted_saves_state_then_reraises(tmp_path):
    region = make_region()
    out = tmp_path / "out.ndjson"
    state_path = tmp_path / "out.state.json"

    class QuotaClient:
        def search_text(self, body):
            raise QuotaExhaustedError("429 quota/billing exhausted")

    with pytest.raises(QuotaExhaustedError):
        run_fetch(QuotaClient(), region, ["cafe"], out, state_path=state_path)

    # Checkpoint was written before the re-raise.
    assert state_path.exists()
    data = json.loads(state_path.read_text())
    assert "done_pairs" in data
    assert "seen_place_ids" in data


# --------------------------------------------------------------------------- #
# resume
# --------------------------------------------------------------------------- #
def test_resume_skips_already_done_pair(tmp_path):
    region = make_region()
    out = tmp_path / "out.ndjson"
    state_path = tmp_path / "out.state.json"

    tile = next(iter(generate_tiles(region.bbox, region.tile_radius_km)))

    # Prior state: the only (tile, query) is already marked done.
    from placeharvest.state import FetchState

    prior = FetchState(path=state_path)
    prior.mark_done(tile.key(), "cafe")
    prior.save()

    # If the pair is skipped, the client is never called; pop on empty would
    # raise IndexError, so an empty page queue is a strong assertion.
    client = FakeClient([])

    stats = run_fetch(
        client, region, ["cafe"], out, resume=True, state_path=state_path
    )

    assert client.bodies == []  # search_text never called
    assert stats.requests == 0
    assert stats.written == 0
    assert not out.exists()  # nothing written
