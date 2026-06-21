"""Fetch orchestration: grid x queries -> NDJSON, with dedup, resume, subdivision.

Couples the grid, client, schema, and state modules into the billed phase 1. A
durable NDJSON file is the only handoff to phase 2, so changing filter logic
never re-spends Google quota.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .grid import BBox, Tile, generate_tiles, subdivide
from .places_client import (
    MAX_PAGES,
    PAGE_SIZE,
    PlacesClient,
    QuotaExhaustedError,
    build_body,
)
from .schema import normalize, place_to_record
from .state import FetchState

TOKEN_SETTLE_SECONDS = 2.0


@dataclass
class RegionSpec:
    name: str
    bbox: BBox
    tile_radius_km: float
    language_code: Optional[str] = None
    region_code: Optional[str] = None


def load_region(path: str | Path) -> RegionSpec:
    """Load a region YAML: bbox + tile_radius_km + optional language/region codes."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    bbox_d = data["bbox"]
    bbox = BBox(
        south=float(bbox_d["south"]),
        west=float(bbox_d["west"]),
        north=float(bbox_d["north"]),
        east=float(bbox_d["east"]),
    )
    return RegionSpec(
        name=data.get("name", Path(path).stem),
        bbox=bbox,
        tile_radius_km=float(data["tile_radius_km"]),
        language_code=data.get("language_code"),
        region_code=data.get("region_code"),
    )


def append_ndjson(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


@dataclass
class FetchStats:
    requests: int = 0
    written: int = 0
    duplicates: int = 0
    saturated_tiles: int = 0
    subtiles_enqueued: int = 0


def estimate_cost(
    region: RegionSpec,
    queries: list[str],
    *,
    avg_pages: float = 2.0,
    cost_per_1k: float = 32.0,
) -> dict[str, Any]:
    """Pre-subdivision dry-run estimate: tiles x terms x ~avg pages.

    Text Search (New) bills ~ $32 per 1000 requests on the relevant SKU; the
    estimate is intentionally pre-subdivision, so real cost can exceed it on
    dense metros where tiles saturate.
    """
    tiles = list(generate_tiles(region.bbox, region.tile_radius_km))
    n_tiles = len(tiles)
    n_terms = len(queries)
    est_requests = int(round(n_tiles * n_terms * avg_pages))
    est_cost = est_requests / 1000.0 * cost_per_1k
    return {
        "region": region.name,
        "tiles": n_tiles,
        "terms": n_terms,
        "avg_pages": avg_pages,
        "estimated_requests": est_requests,
        "estimated_cost_usd": round(est_cost, 2),
        "note": (
            "pre-subdivision estimate; real cost can exceed this when tiles "
            "saturate (full 60 results) and fan out into sub-tiles."
        ),
    }


def _fetch_tile_query(
    client: PlacesClient,
    tile: Tile,
    query: str,
    region: RegionSpec,
    state: FetchState,
    out_path: Path,
    stats: FetchStats,
) -> bool:
    """Fetch up to 3 pages for one (tile, query). Returns True if saturated.

    Saturated = all three pages full (a full 60), the signal for subdivision.
    The page-1 body is built once; subsequent pages reuse identical args plus
    the new page token, satisfying the API's byte-identical-body rule.
    """
    page_token: Optional[str] = None
    full_pages = 0

    for page in range(MAX_PAGES):
        body = build_body(
            query,
            lat=tile.lat,
            lng=tile.lng,
            radius_m=tile.radius_m,
            language_code=region.language_code,
            region_code=region.region_code,
            page_size=PAGE_SIZE,
            page_token=page_token,
        )
        resp = client.search_text(body)
        stats.requests += 1

        for raw in resp.places:
            pid = raw.get("id")
            if not pid:
                continue
            if not state.add_seen(pid):
                stats.duplicates += 1
                continue
            place = normalize(
                raw, source_query=query, source_tile=tile.as_dict()
            )
            append_ndjson(out_path, place_to_record(place))
            stats.written += 1

        if len(resp.places) >= PAGE_SIZE:
            full_pages += 1

        page_token = resp.next_page_token
        if not page_token:
            break
        time.sleep(TOKEN_SETTLE_SECONDS)  # token settle before paging

    return full_pages == MAX_PAGES


def run_fetch(
    client: PlacesClient,
    region: RegionSpec,
    queries: list[str],
    out_path: str | Path,
    *,
    max_depth: int = 3,
    resume: bool = False,
    state_path: Optional[str | Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> FetchStats:
    """Run the full fetch for one region: grid x queries with adaptive subdivision."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = state_path or f"{out_path}.state.json"

    state = (
        FetchState.load(state_path)
        if resume
        else FetchState(path=Path(state_path))
    )
    stats = FetchStats()

    # Seed the work queue with depth-0 tiles, plus any pending sub-tiles from a
    # prior interrupted run.
    queue: list[Tile] = list(generate_tiles(region.bbox, region.tile_radius_km))
    for sd in state.pending_subtiles:
        queue.append(
            Tile(lat=sd["lat"], lng=sd["lng"], radius_m=sd["radius_m"], depth=sd["depth"])
        )
    state.pending_subtiles = []

    try:
        while queue:
            tile = queue.pop(0)
            for query in queries:
                if resume and state.is_done(tile.key(), query):
                    continue
                saturated = _fetch_tile_query(
                    client, tile, query, region, state, out_path, stats
                )
                state.mark_done(tile.key(), query)

                if saturated and tile.depth < max_depth:
                    stats.saturated_tiles += 1
                    for child in subdivide(tile):
                        queue.append(child)
                        state.pending_subtiles.append(
                            {
                                "lat": child.lat,
                                "lng": child.lng,
                                "radius_m": child.radius_m,
                                "depth": child.depth,
                            }
                        )
                        stats.subtiles_enqueued += 1

                state.save()
                if progress:
                    progress(
                        f"tile {tile.key()} q={query!r} "
                        f"(written={stats.written} dup={stats.duplicates} "
                        f"req={stats.requests})"
                    )
            # This tile is fully processed for all queries. If it was itself a
            # sub-tile awaiting work, remove it from the pending list so a resume
            # doesn't re-enqueue it; pending_subtiles thus always holds exactly
            # the sub-tiles not yet processed.
            state.pending_subtiles = [
                sd
                for sd in state.pending_subtiles
                if not (
                    abs(sd["lat"] - tile.lat) < 1e-9
                    and abs(sd["lng"] - tile.lng) < 1e-9
                )
            ]
            state.save()
    except QuotaExhaustedError:
        state.save()
        if progress:
            progress("QUOTA/BILLING EXHAUSTED — stopped and checkpointed. Resume later.")
        raise

    return stats
