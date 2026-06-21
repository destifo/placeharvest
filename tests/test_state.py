"""Tests for placeharvest.state checkpoint/resume helpers."""

import json

from placeharvest.state import (
    FetchState,
    FilterState,
    rehydrate_seen_from_ndjson,
)


def test_mark_done_is_done_by_tile_query():
    st = FetchState()
    assert not st.is_done("tile-1", "coffee")
    st.mark_done("tile-1", "coffee")
    assert st.is_done("tile-1", "coffee")
    # Different query on the same tile is independent.
    assert not st.is_done("tile-1", "tea")
    # Different tile with the same query is independent.
    assert not st.is_done("tile-2", "coffee")


def test_add_seen_returns_true_first_time_false_on_duplicate():
    st = FetchState()
    assert st.add_seen("abc") is True
    assert st.add_seen("abc") is False
    assert st.add_seen("def") is True
    assert st.seen_place_ids == {"abc", "def"}


def test_save_load_round_trips(tmp_path):
    path = tmp_path / "fetch.json"
    st = FetchState(path=path)
    st.mark_done("tile-1", "coffee")
    st.mark_done("tile-2", "tea")
    st.add_seen("place-a")
    st.add_seen("place-b")
    st.pending_subtiles = [
        {"key": "t1", "lat": 1.0, "lng": 2.0},
        {"key": "t2", "lat": 3.0, "lng": 4.0},
    ]
    st.save()

    loaded = FetchState.load(path)
    assert loaded.done_pairs == st.done_pairs
    assert loaded.seen_place_ids == st.seen_place_ids
    assert loaded.pending_subtiles == st.pending_subtiles
    # Behavior round-trips too.
    assert loaded.is_done("tile-1", "coffee")
    assert loaded.add_seen("place-a") is False


def test_save_is_atomic_and_leaves_no_tmp_file(tmp_path):
    path = tmp_path / "fetch.json"
    st = FetchState(path=path)
    st.mark_done("tile-1", "coffee")
    st.save()

    assert path.exists()
    leftovers = [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_save_without_path_is_noop(tmp_path):
    st = FetchState()
    st.mark_done("tile-1", "coffee")
    # Should not raise and should not write anything.
    st.save()
    assert list(tmp_path.iterdir()) == []


def test_load_missing_file_returns_empty_state(tmp_path):
    path = tmp_path / "does-not-exist.json"
    st = FetchState.load(path)
    assert st.done_pairs == set()
    assert st.seen_place_ids == set()
    assert st.pending_subtiles == []
    assert st.path == path


def test_rehydrate_seen_from_ndjson(tmp_path):
    path = tmp_path / "out.ndjson"
    lines = [
        json.dumps({"place_id": "id-1", "name": "A"}),
        json.dumps({"place_id": "id-2", "name": "B"}),
        "{ this is not valid json",  # malformed line, must be skipped
        "",  # blank line, must be skipped
        json.dumps({"name": "no place_id here"}),  # missing place_id, skipped
        json.dumps({"place_id": "id-3", "name": "C"}),
    ]
    path.write_text("\n".join(lines) + "\n")

    seen = rehydrate_seen_from_ndjson(path)
    assert seen == {"id-1", "id-2", "id-3"}


def test_rehydrate_seen_from_ndjson_missing_file(tmp_path):
    seen = rehydrate_seen_from_ndjson(tmp_path / "nope.ndjson")
    assert seen == set()


def test_filter_state_mark_done_is_done_by_batch_id():
    st = FilterState()
    assert not st.is_done(0)
    st.mark_done(0)
    st.mark_done(5)
    assert st.is_done(0)
    assert st.is_done(5)
    assert not st.is_done(1)


def test_filter_state_save_load_round_trip(tmp_path):
    path = tmp_path / "filter.json"
    st = FilterState(path=path)
    st.mark_done(0)
    st.mark_done(2)
    st.mark_done(7)
    st.save()

    loaded = FilterState.load(path)
    assert loaded.done_batches == {0, 2, 7}
    assert loaded.is_done(2)
    assert not loaded.is_done(3)


def test_filter_state_load_missing_file(tmp_path):
    st = FilterState.load(tmp_path / "absent.json")
    assert st.done_batches == set()
    assert st.path == tmp_path / "absent.json"
