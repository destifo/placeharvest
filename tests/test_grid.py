"""Tests for placeharvest.grid (pure, no network)."""

from __future__ import annotations

import math

import pytest

from placeharvest.grid import (
    DEFAULT_OVERLAP,
    BBox,
    Tile,
    _km_to_lat_deg,
    _km_to_lng_deg,
    generate_tiles,
    subdivide,
)


def test_generate_tiles_count_and_bounds():
    bbox = BBox(south=0.0, west=0.0, north=0.1, east=0.1)
    tile_radius_km = 2.0
    overlap = DEFAULT_OVERLAP

    tiles = list(generate_tiles(bbox, tile_radius_km, overlap=overlap))

    # Steps walk south->north and west->east, stopping half a step past the
    # far edge, so the count is deterministic for a fixed bbox/radius.
    lat_step = _km_to_lat_deg(tile_radius_km * overlap)
    lng_step = _km_to_lng_deg(tile_radius_km * overlap, bbox.south)
    expected_lat_count = math.floor((bbox.north + lat_step / 2 - bbox.south) / lat_step) + 1
    expected_lng_count = math.floor((bbox.east + lng_step / 2 - bbox.west) / lng_step) + 1

    assert len(tiles) == expected_lat_count * expected_lng_count

    # All tiles lie within or just around the bbox (within one step of slop).
    for t in tiles:
        assert bbox.south - lat_step <= t.lat <= bbox.north + lat_step
        assert bbox.west - lng_step <= t.lng <= bbox.east + lng_step
        assert t.depth == 0


def test_generate_tiles_radius_m():
    bbox = BBox(south=0.0, west=0.0, north=0.05, east=0.05)
    tiles = list(generate_tiles(bbox, tile_radius_km=2.5))
    assert tiles
    for t in tiles:
        assert t.radius_m == 2.5 * 1000.0


def test_generate_tiles_rejects_nonpositive_radius():
    bbox = BBox(south=0.0, west=0.0, north=0.1, east=0.1)
    with pytest.raises(ValueError):
        list(generate_tiles(bbox, tile_radius_km=0.0))
    with pytest.raises(ValueError):
        list(generate_tiles(bbox, tile_radius_km=-1.0))


def test_longitude_compression_widens_with_latitude():
    # For an equal km step, the longitude step in *degrees* must grow as we
    # move away from the equator (1 / cos(lat) compression).
    km = 5.0
    eq_lng_deg = _km_to_lng_deg(km, 0.0)
    hi_lng_deg = _km_to_lng_deg(km, 60.0)
    assert hi_lng_deg > eq_lng_deg
    # cos(60deg) == 0.5, so the high-latitude step should be ~2x wider.
    assert hi_lng_deg == pytest.approx(eq_lng_deg / math.cos(math.radians(60.0)))

    # And in a generated grid: lng_step is recomputed per latitude band, so a
    # single high-latitude band spans the same lng range in fewer, wider steps
    # than an equatorial band of equal width. Compare the bottom band only (a
    # thin bbox so there is just one row).
    width = 0.2
    eq_bbox = BBox(south=0.0, west=0.0, north=0.001, east=width)
    hi_bbox = BBox(south=60.0, west=0.0, north=60.001, east=width)

    eq_lngs = sorted(t.lng for t in generate_tiles(eq_bbox, tile_radius_km=2.0))
    hi_lngs = sorted(t.lng for t in generate_tiles(hi_bbox, tile_radius_km=2.0))

    assert len(hi_lngs) < len(eq_lngs)
    # Spacing between consecutive lng centers is wider at high latitude.
    eq_spacing = eq_lngs[1] - eq_lngs[0]
    hi_spacing = hi_lngs[1] - hi_lngs[0]
    assert hi_spacing > eq_spacing


def test_overlap_spacing_makes_circles_intersect():
    overlap = DEFAULT_OVERLAP
    tile_radius_km = 2.0
    bbox = BBox(south=0.0, west=0.0, north=0.1, east=0.1)
    tiles = list(generate_tiles(bbox, tile_radius_km, overlap=overlap))

    radius_m = tile_radius_km * 1000.0
    diameter_m = 2 * radius_m

    # Consecutive lat-band centers along a fixed longitude.
    lats = sorted({t.lat for t in tiles})
    lat_spacing_km = (lats[1] - lats[0]) * (math.pi / 180.0) * 6371.0088
    lat_spacing_m = lat_spacing_km * 1000.0

    # Spacing is ~radius * overlap, which is <= radius, so circles overlap, and
    # certainly less than a full diameter.
    assert lat_spacing_m == pytest.approx(radius_m * overlap, rel=1e-3)
    assert lat_spacing_m <= radius_m
    assert lat_spacing_m < diameter_m


def test_subdivide_returns_four_offset_children():
    parent = Tile(lat=10.0, lng=20.0, radius_m=2000.0, depth=0)
    children = subdivide(parent)

    assert len(children) == 4

    for c in children:
        assert c.depth == parent.depth + 1
        assert c.radius_m == parent.radius_m / 2.0

    # The four child centers are all distinct.
    centers = {(c.lat, c.lng) for c in children}
    assert len(centers) == 4

    # Each child is offset around the parent center (none sits exactly on it),
    # and centers are symmetric: two above / two below, two east / two west.
    assert all((c.lat, c.lng) != (parent.lat, parent.lng) for c in children)
    above = [c for c in children if c.lat > parent.lat]
    below = [c for c in children if c.lat < parent.lat]
    east = [c for c in children if c.lng > parent.lng]
    west = [c for c in children if c.lng < parent.lng]
    assert len(above) == len(below) == 2
    assert len(east) == len(west) == 2


def test_subdivide_increments_depth_cumulatively():
    parent = Tile(lat=0.0, lng=0.0, radius_m=4000.0, depth=2)
    children = subdivide(parent)
    grandchildren = subdivide(children[0])
    assert all(c.depth == 3 for c in children)
    assert all(g.depth == 4 for g in grandchildren)
    assert all(g.radius_m == 1000.0 for g in grandchildren)


def test_bbox_rejects_degenerate_latitude():
    with pytest.raises(ValueError):
        BBox(south=1.0, west=0.0, north=1.0, east=2.0)  # north == south
    with pytest.raises(ValueError):
        BBox(south=2.0, west=0.0, north=1.0, east=2.0)  # north < south


def test_bbox_rejects_degenerate_longitude():
    with pytest.raises(ValueError):
        BBox(south=0.0, west=1.0, north=1.0, east=1.0)  # east == west
    with pytest.raises(ValueError):
        BBox(south=0.0, west=2.0, north=1.0, east=1.0)  # east < west


def test_bbox_accepts_valid():
    bbox = BBox(south=0.0, west=0.0, north=1.0, east=1.0)
    assert bbox.south == 0.0 and bbox.north == 1.0


def test_tile_key_is_deterministic_and_rounded():
    t1 = Tile(lat=10.123456, lng=20.654321, radius_m=2000.0, depth=0)
    t2 = Tile(lat=10.123456, lng=20.654321, radius_m=2000.0, depth=5)

    # Stable across calls.
    assert t1.key() == t1.key()
    # Rounded to 5 decimals for lat/lng and int meters; depth is not part of key.
    assert t1.key() == "10.12346,20.65432,2000"
    assert t1.key() == t2.key()

    # Sub-1m differences round to the same key.
    t3 = Tile(lat=10.1234561, lng=20.6543214, radius_m=2000.4, depth=0)
    assert t3.key() == t1.key()


def test_tile_as_dict_shape():
    t = Tile(lat=1.5, lng=2.5, radius_m=3000.0, depth=7)
    assert t.as_dict() == {"lat": 1.5, "lng": 2.5, "radius_m": 3000.0}
    # depth is intentionally excluded from the serialized shape.
    assert "depth" not in t.as_dict()
