"""Place model + flatten/normalize helpers.

Turns the nested Places API (New) response shape into a flat NDJSON record.

Schema traps handled here:
  * Top-level ``name`` is the resource path ``places/{id}``, NOT the business
    name. The business name lives at ``displayName.text``.
  * Fields absent from the request field mask are simply missing from the
    response (not present-with-null), so every accessor is null-safe.
  * ``addressComponents[].types`` carry the semantic role; we pull locality,
    admin area level 1, and country code out of them.
  * ``regularOpeningHours.periods[].open.day`` is ``0=Sunday … 6=Saturday`` —
    but we surface the human ``weekdayDescriptions`` rather than re-derive it.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance between two WGS84 points, in kilometers."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


class SourceTile(BaseModel):
    lat: float
    lng: float
    radius_m: float


class Place(BaseModel):
    """Flat, normalized place record — one per NDJSON line."""

    place_id: str
    name: Optional[str] = None
    formatted_address: Optional[str] = None
    locality: Optional[str] = None
    admin_area_1: Optional[str] = None
    country_code: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None
    types: list[str] = Field(default_factory=list)
    primary_type: Optional[str] = None
    primary_type_display: Optional[str] = None
    business_status: Optional[str] = None
    national_phone: Optional[str] = None
    international_phone: Optional[str] = None
    website: Optional[str] = None
    google_maps_uri: Optional[str] = None
    rating: Optional[float] = None
    user_rating_count: Optional[int] = None
    editorial_summary: Optional[str] = None
    opening_hours_weekday: list[str] = Field(default_factory=list)

    _source_query: Optional[str] = None
    _source_tile: Optional[SourceTile] = None
    _dist_from_tile_center_km: Optional[float] = None
    _fetched_at: Optional[str] = None
    _filter: Optional[dict] = None

    model_config = {"populate_by_name": True}


def _components_lookup(address_components: list[dict[str, Any]]) -> dict[str, str]:
    """Map each addressComponent type -> its short text (falling back to long).

    A component carries multiple ``types``; we index every one so callers can
    look up by ``locality``, ``administrative_area_level_1``, ``country``, etc.
    Short text is preferred because country is then the ISO code (``ID``) and
    admin areas are abbreviated, which is what downstream grouping wants.
    """
    out: dict[str, str] = {}
    for comp in address_components or []:
        text = comp.get("shortText") or comp.get("longText")
        if not text:
            continue
        for t in comp.get("types", []) or []:
            out.setdefault(t, text)
    return out


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize(
    raw: dict[str, Any],
    *,
    source_query: Optional[str] = None,
    source_tile: Optional[dict[str, float]] = None,
    fetched_at: Optional[str] = None,
) -> Place:
    """Flatten one raw Places API place object into a :class:`Place`.

    Only ``id`` is assumed present; every other access is null-safe via
    ``.get()``. ``source_tile`` (if given) is recorded and used to compute the
    spillover distance from the tile center.
    """
    pid = raw.get("id")
    if not pid:
        raise ValueError("place object missing required 'id' field")

    comps = _components_lookup(raw.get("addressComponents", []))

    display = raw.get("displayName") or {}
    name = display.get("text") if isinstance(display, dict) else None

    primary_disp = raw.get("primaryTypeDisplayName") or {}
    primary_type_display = (
        primary_disp.get("text") if isinstance(primary_disp, dict) else None
    )

    editorial = raw.get("editorialSummary") or {}
    editorial_summary = editorial.get("text") if isinstance(editorial, dict) else None

    location = raw.get("location") or {}
    lat = location.get("latitude")
    lng = location.get("longitude")

    opening = raw.get("regularOpeningHours") or {}
    weekday = opening.get("weekdayDescriptions") or []

    dist = None
    tile_model = None
    if source_tile is not None:
        tile_model = SourceTile(
            lat=source_tile["lat"],
            lng=source_tile["lng"],
            radius_m=source_tile["radius_m"],
        )
        if lat is not None and lng is not None:
            dist = round(
                haversine_km(source_tile["lat"], source_tile["lng"], lat, lng), 3
            )

    place = Place(
        place_id=pid,
        name=name,
        formatted_address=raw.get("formattedAddress"),
        locality=comps.get("locality") or comps.get("postal_town"),
        admin_area_1=comps.get("administrative_area_level_1"),
        country_code=comps.get("country"),
        lat=lat,
        lng=lng,
        types=list(raw.get("types", []) or []),
        primary_type=raw.get("primaryType"),
        primary_type_display=primary_type_display,
        business_status=raw.get("businessStatus"),
        national_phone=raw.get("nationalPhoneNumber"),
        international_phone=raw.get("internationalPhoneNumber"),
        website=raw.get("websiteUri"),
        google_maps_uri=raw.get("googleMapsUri"),
        rating=raw.get("rating"),
        user_rating_count=raw.get("userRatingCount"),
        editorial_summary=editorial_summary,
        opening_hours_weekday=list(weekday),
    )
    place._source_query = source_query
    place._source_tile = tile_model
    place._dist_from_tile_center_km = dist
    place._fetched_at = fetched_at or _utc_now_iso()
    return place


def place_to_record(place: Place) -> dict[str, Any]:
    """Serialize a :class:`Place` to the flat NDJSON dict (private fields kept)."""
    rec = place.model_dump(mode="json")
    rec["_source_query"] = place._source_query
    rec["_source_tile"] = (
        place._source_tile.model_dump() if place._source_tile else None
    )
    rec["_dist_from_tile_center_km"] = place._dist_from_tile_center_km
    rec["_fetched_at"] = place._fetched_at
    rec["_filter"] = place._filter
    return rec
