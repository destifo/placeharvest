"""Tests for placeharvest.schema: flatten/normalize + haversine helpers."""

from __future__ import annotations

import pytest

from placeharvest.schema import (
    SourceTile,
    haversine_km,
    normalize,
    place_to_record,
)


def _full_raw() -> dict:
    """A representative raw Places API (New) place object."""
    return {
        "id": "ChIJabc123",
        # Top-level resource path — must be IGNORED, not used as business name.
        "name": "places/ChIJabc123",
        "displayName": {"text": "Kopi Kenangan", "languageCode": "id"},
        "formattedAddress": "Jl. Sudirman No.1, Jakarta",
        "addressComponents": [
            {
                "longText": "Jakarta",
                "shortText": "Jakarta",
                "types": ["locality", "political"],
            },
            {
                "longText": "Daerah Khusus Ibukota Jakarta",
                "shortText": "DKI Jakarta",
                "types": ["administrative_area_level_1", "political"],
            },
            {
                "longText": "Indonesia",
                "shortText": "ID",
                "types": ["country", "political"],
            },
        ],
        "location": {"latitude": -6.2088, "longitude": 106.8456},
        "types": ["cafe", "food", "point_of_interest"],
        "primaryType": "cafe",
        "primaryTypeDisplayName": {"text": "Coffee Shop", "languageCode": "en"},
        "businessStatus": "OPERATIONAL",
        "nationalPhoneNumber": "(021) 1234567",
        "internationalPhoneNumber": "+62 21 1234567",
        "websiteUri": "https://example.com",
        "googleMapsUri": "https://maps.google.com/?cid=1",
        "rating": 4.5,
        "userRatingCount": 321,
        "editorialSummary": {"text": "Cozy local coffee chain."},
        "regularOpeningHours": {
            "weekdayDescriptions": [
                "Monday: 8:00 AM – 10:00 PM",
                "Tuesday: 8:00 AM – 10:00 PM",
            ]
        },
    }


def test_name_trap_uses_display_name_not_resource_path():
    raw = _full_raw()
    place = normalize(raw)
    # business name comes from displayName.text, NOT the top-level "name".
    assert place.name == "Kopi Kenangan"
    assert place.name != raw["name"]
    assert place.place_id == "ChIJabc123"


def test_missing_fields_are_null_safe():
    place = normalize({"id": "OnlyId"})
    assert place.place_id == "OnlyId"
    # optional scalars default to None
    assert place.name is None
    assert place.formatted_address is None
    assert place.locality is None
    assert place.admin_area_1 is None
    assert place.country_code is None
    assert place.lat is None
    assert place.lng is None
    assert place.primary_type is None
    assert place.primary_type_display is None
    assert place.editorial_summary is None
    assert place.rating is None
    assert place.user_rating_count is None
    # list fields default to empty lists
    assert place.types == []
    assert place.opening_hours_weekday == []


def test_address_components_parsing():
    place = normalize(_full_raw())
    # country_code is the ISO shortText "ID", not the longText "Indonesia"
    assert place.country_code == "ID"
    assert place.locality == "Jakarta"
    assert place.admin_area_1 == "DKI Jakarta"


def test_short_text_preferred_over_long_text():
    raw = {
        "id": "x",
        "addressComponents": [
            {
                "longText": "Indonesia",
                "shortText": "ID",
                "types": ["country"],
            }
        ],
    }
    assert normalize(raw).country_code == "ID"


def test_falls_back_to_long_text_when_short_missing():
    raw = {
        "id": "x",
        "addressComponents": [
            {"longText": "Bandung", "types": ["locality"]},
        ],
    }
    assert normalize(raw).locality == "Bandung"


def test_editorial_primary_and_location_extraction():
    place = normalize(_full_raw())
    assert place.editorial_summary == "Cozy local coffee chain."
    assert place.primary_type_display == "Coffee Shop"
    assert place.primary_type == "cafe"
    assert place.lat == -6.2088
    assert place.lng == 106.8456


def test_opening_hours_weekday_extraction():
    place = normalize(_full_raw())
    assert place.opening_hours_weekday == [
        "Monday: 8:00 AM – 10:00 PM",
        "Tuesday: 8:00 AM – 10:00 PM",
    ]


def test_source_tile_and_spillover_distance():
    raw = _full_raw()
    tile = {"lat": -6.21, "lng": 106.84, "radius_m": 500.0}
    place = normalize(raw, source_tile=tile)

    assert isinstance(place._source_tile, SourceTile)
    assert place._source_tile.lat == -6.21
    assert place._source_tile.lng == 106.84
    assert place._source_tile.radius_m == 500.0

    expected = round(
        haversine_km(tile["lat"], tile["lng"], raw["location"]["latitude"],
                     raw["location"]["longitude"]),
        3,
    )
    assert place._dist_from_tile_center_km == expected
    assert place._dist_from_tile_center_km > 0


def test_distance_none_when_no_location_even_with_tile():
    tile = {"lat": -6.21, "lng": 106.84, "radius_m": 500.0}
    place = normalize({"id": "x"}, source_tile=tile)
    assert isinstance(place._source_tile, SourceTile)
    assert place._dist_from_tile_center_km is None


def test_distance_none_when_no_tile():
    place = normalize(_full_raw())
    assert place._source_tile is None
    assert place._dist_from_tile_center_km is None


def test_normalize_raises_without_id():
    with pytest.raises(ValueError, match="id"):
        normalize({"displayName": {"text": "no id here"}})


def test_place_to_record_round_trips_private_fields():
    raw = _full_raw()
    tile = {"lat": -6.21, "lng": 106.84, "radius_m": 500.0}
    place = normalize(
        raw,
        source_query="coffee shop",
        source_tile=tile,
        fetched_at="2026-06-21T00:00:00Z",
    )
    place._filter = {"min_rating": 4.0}

    rec = place_to_record(place)

    # public fields survive
    assert rec["place_id"] == "ChIJabc123"
    assert rec["name"] == "Kopi Kenangan"
    assert rec["country_code"] == "ID"

    # private fields round-trip
    assert rec["_source_query"] == "coffee shop"
    assert rec["_source_tile"] == {
        "lat": -6.21,
        "lng": 106.84,
        "radius_m": 500.0,
    }
    assert rec["_dist_from_tile_center_km"] == place._dist_from_tile_center_km
    assert rec["_fetched_at"] == "2026-06-21T00:00:00Z"
    assert rec["_filter"] == {"min_rating": 4.0}


def test_place_to_record_private_fields_none_by_default():
    place = normalize(_full_raw(), fetched_at="2026-06-21T00:00:00Z")
    rec = place_to_record(place)
    assert rec["_source_query"] is None
    assert rec["_source_tile"] is None
    assert rec["_dist_from_tile_center_km"] is None
    assert rec["_filter"] is None
    assert rec["_fetched_at"] == "2026-06-21T00:00:00Z"


def test_haversine_identical_points_is_zero():
    assert haversine_km(-6.2, 106.8, -6.2, 106.8) == 0.0


def test_haversine_one_degree_latitude_about_111km():
    d = haversine_km(0.0, 0.0, 1.0, 0.0)
    assert d == pytest.approx(111.0, abs=1.0)
