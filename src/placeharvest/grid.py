"""Grid generation: bounding box -> [(lat, lng, radius_m)] tiles.

Walks a bbox south->north and west->east in haversine-derived steps, applying
longitude compression (``lng_step = lat_step / cos(lat)``) so tiles stay roughly
square on the ground, with ~1.4x overlap so the circular biases don't leave
seams between tiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

EARTH_RADIUS_KM = 6371.0088

# Overlap factor: tile centers are spaced at radius * OVERLAP so adjacent
# circles intersect. ~0.71 gives ~1.4x overlap (1 / 0.71 ≈ 1.4).
DEFAULT_OVERLAP = 0.71


@dataclass(frozen=True)
class BBox:
    south: float
    west: float
    north: float
    east: float

    def __post_init__(self) -> None:
        if self.north <= self.south:
            raise ValueError(f"north ({self.north}) must exceed south ({self.south})")
        if self.east <= self.west:
            raise ValueError(f"east ({self.east}) must exceed west ({self.west})")


@dataclass(frozen=True)
class Tile:
    lat: float
    lng: float
    radius_m: float
    depth: int = 0

    def as_dict(self) -> dict[str, float]:
        return {"lat": self.lat, "lng": self.lng, "radius_m": self.radius_m}

    def key(self) -> str:
        """Stable identity for checkpointing (rounded to ~1m precision)."""
        return f"{self.lat:.5f},{self.lng:.5f},{int(self.radius_m)}"


def _km_to_lat_deg(km: float) -> float:
    return km / (EARTH_RADIUS_KM * math.pi / 180.0)


def _km_to_lng_deg(km: float, lat: float) -> float:
    denom = math.cos(math.radians(lat)) or 1e-9
    return km / (EARTH_RADIUS_KM * math.pi / 180.0 * denom)


def generate_tiles(
    bbox: BBox,
    tile_radius_km: float,
    *,
    overlap: float = DEFAULT_OVERLAP,
) -> Iterator[Tile]:
    """Yield depth-0 tiles covering ``bbox`` with overlapping circles.

    Tiles are spaced at ``tile_radius_km * overlap`` so consecutive circles
    intersect. Longitude spacing is recomputed at each latitude band so the grid
    stays roughly uniform on the ground rather than in degree space.
    """
    if tile_radius_km <= 0:
        raise ValueError("tile_radius_km must be positive")

    radius_m = tile_radius_km * 1000.0
    lat_step = _km_to_lat_deg(tile_radius_km * overlap)

    lat = bbox.south
    while lat <= bbox.north + lat_step / 2:
        lng_step = _km_to_lng_deg(tile_radius_km * overlap, lat)
        lng = bbox.west
        while lng <= bbox.east + lng_step / 2:
            yield Tile(lat=round(lat, 6), lng=round(lng, 6), radius_m=radius_m, depth=0)
            lng += lng_step
        lat += lat_step


def subdivide(tile: Tile, *, overlap: float = DEFAULT_OVERLAP) -> list[Tile]:
    """Split a saturated tile into four child tiles at half radius.

    Children are offset from the parent center by a quarter of the parent
    diameter on each axis, so the four half-radius circles together cover the
    parent's footprint. Depth is incremented for the max-depth cap.
    """
    child_radius_km = (tile.radius_m / 1000.0) / 2.0
    offset_km = (tile.radius_m / 1000.0) / 2.0  # quarter-diameter = half-radius

    dlat = _km_to_lat_deg(offset_km)
    dlng = _km_to_lng_deg(offset_km, tile.lat)

    children = []
    for slat in (-1, 1):
        for slng in (-1, 1):
            children.append(
                Tile(
                    lat=round(tile.lat + slat * dlat / 2, 6),
                    lng=round(tile.lng + slng * dlng / 2, 6),
                    radius_m=child_radius_km * 1000.0,
                    depth=tile.depth + 1,
                )
            )
    return children
