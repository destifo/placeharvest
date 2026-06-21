"""Tests for placeharvest.places_client.

All HTTP is mocked with respx; no real network or LLM calls. Tenacity waits are
neutralized so retry tests stay fast.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from placeharvest.places_client import (
    DEFAULT_FIELD_MASK,
    SEARCH_TEXT_URL,
    FailFastError,
    PlacesClient,
    QuotaExhaustedError,
    RetryablePlacesError,
    SearchResponse,
    _classify_http_error,
    build_body,
)


# --------------------------------------------------------------------------- #
# build_body
# --------------------------------------------------------------------------- #
def test_build_body_page1_shape():
    body = build_body(
        "coffee shops",
        lat=40.0,
        lng=-74.0,
        radius_m=1500.0,
        page_size=20,
    )
    assert body["textQuery"] == "coffee shops"
    circle = body["locationBias"]["circle"]
    assert circle["center"] == {"latitude": 40.0, "longitude": -74.0}
    assert circle["radius"] == 1500.0
    assert body["pageSize"] == 20
    # No optional fields when not provided.
    assert "pageToken" not in body
    assert "languageCode" not in body
    assert "regionCode" not in body


def test_build_body_page2_identical_except_page_token():
    """Page-2 body must be byte-identical to page-1 plus only pageToken."""
    kwargs = dict(lat=40.0, lng=-74.0, radius_m=1500.0, page_size=20)
    page1 = build_body("coffee shops", **kwargs)
    page2 = build_body("coffee shops", page_token="TOKEN123", **kwargs)

    assert page2["pageToken"] == "TOKEN123"
    # Strip the only allowed difference; the rest must match exactly.
    page2_without_token = {k: v for k, v in page2.items() if k != "pageToken"}
    assert page2_without_token == page1


def test_build_body_language_and_region_only_when_provided():
    body = build_body(
        "coffee shops",
        lat=40.0,
        lng=-74.0,
        radius_m=1500.0,
        language_code="en",
        region_code="US",
    )
    assert body["languageCode"] == "en"
    assert body["regionCode"] == "US"

    # Empty strings are falsy -> excluded.
    body2 = build_body(
        "coffee shops",
        lat=40.0,
        lng=-74.0,
        radius_m=1500.0,
        language_code="",
        region_code="",
    )
    assert "languageCode" not in body2
    assert "regionCode" not in body2


# --------------------------------------------------------------------------- #
# DEFAULT_FIELD_MASK
# --------------------------------------------------------------------------- #
def test_default_field_mask_contents():
    fields = DEFAULT_FIELD_MASK.split(",")
    # nextPageToken is top-level (no places. prefix).
    assert "nextPageToken" in fields
    assert "places.nextPageToken" not in fields
    assert "places.id" in fields
    # reviews are deliberately excluded (cost multiplier).
    assert "places.reviews" not in fields
    assert all("review" not in f.lower() for f in fields)


# --------------------------------------------------------------------------- #
# search_text happy path + headers
# --------------------------------------------------------------------------- #
@respx.mock
def test_search_text_happy_path_and_headers():
    route = respx.post(SEARCH_TEXT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "places": [{"id": "p1"}, {"id": "p2"}],
                "nextPageToken": "NEXT",
            },
        )
    )
    client = PlacesClient("MY_KEY")
    body = build_body("coffee", lat=1.0, lng=2.0, radius_m=500.0)
    resp = client.search_text(body)
    client.close()

    assert isinstance(resp, SearchResponse)
    assert resp.places == [{"id": "p1"}, {"id": "p2"}]
    assert resp.next_page_token == "NEXT"

    assert route.called
    request = route.calls.last.request
    assert request.headers["X-Goog-Api-Key"] == "MY_KEY"
    assert request.headers["X-Goog-FieldMask"] == DEFAULT_FIELD_MASK


@respx.mock
def test_search_text_missing_fields_default_to_empty():
    respx.post(SEARCH_TEXT_URL).mock(return_value=httpx.Response(200, json={}))
    client = PlacesClient("KEY")
    resp = client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()
    assert resp.places == []
    assert resp.next_page_token is None


def test_custom_field_mask_sent_in_header():
    @respx.mock
    def run():
        route = respx.post(SEARCH_TEXT_URL).mock(
            return_value=httpx.Response(200, json={"places": []})
        )
        client = PlacesClient("KEY", field_mask="places.id,nextPageToken")
        client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
        client.close()
        assert route.calls.last.request.headers["X-Goog-FieldMask"] == (
            "places.id,nextPageToken"
        )

    run()


def test_empty_api_key_raises_fail_fast():
    with pytest.raises(FailFastError):
        PlacesClient("")


# --------------------------------------------------------------------------- #
# _classify_http_error
# --------------------------------------------------------------------------- #
def _resp(status: int, *, message: str | None = None, headers=None) -> httpx.Response:
    json_body = {"error": {"message": message}} if message is not None else None
    return httpx.Response(
        status,
        json=json_body,
        headers=headers or {},
        request=httpx.Request("POST", SEARCH_TEXT_URL),
    )


def test_classify_403_fail_fast():
    err = _classify_http_error(_resp(403, message="API not enabled"))
    assert isinstance(err, FailFastError)


def test_classify_400_field_mask_fail_fast():
    err = _classify_http_error(_resp(400, message="Invalid field mask given"))
    assert isinstance(err, FailFastError)


def test_classify_400_page_token_retryable():
    err = _classify_http_error(_resp(400, message="pageToken is not yet ready"))
    assert isinstance(err, RetryablePlacesError)


def test_classify_400_generic_token_retryable():
    err = _classify_http_error(_resp(400, message="invalid token provided"))
    assert isinstance(err, RetryablePlacesError)


def test_classify_400_other_fail_fast():
    err = _classify_http_error(_resp(400, message="latitude out of range"))
    assert isinstance(err, FailFastError)


def test_classify_429_quota_exhausted():
    err = _classify_http_error(_resp(429, message="Quota exceeded for requests"))
    assert isinstance(err, QuotaExhaustedError)


def test_classify_429_billing_exhausted():
    err = _classify_http_error(_resp(429, message="billing account disabled"))
    assert isinstance(err, QuotaExhaustedError)


def test_classify_429_plain_rate_limit_retryable_no_retry_after():
    err = _classify_http_error(_resp(429, message="too many requests"))
    assert isinstance(err, RetryablePlacesError)
    assert err.retry_after is None


def test_classify_429_rate_limit_with_retry_after_parsed():
    err = _classify_http_error(
        _resp(429, message="too many requests", headers={"Retry-After": "12"})
    )
    assert isinstance(err, RetryablePlacesError)
    assert err.retry_after == 12.0


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_classify_5xx_retryable(status):
    err = _classify_http_error(_resp(status, message="server boom"))
    assert isinstance(err, RetryablePlacesError)


# --------------------------------------------------------------------------- #
# search_text error classification through the client
# --------------------------------------------------------------------------- #
@respx.mock
def test_search_text_403_raises_fail_fast():
    respx.post(SEARCH_TEXT_URL).mock(
        return_value=httpx.Response(403, json={"error": {"message": "bad key"}})
    )
    client = PlacesClient("KEY")
    with pytest.raises(FailFastError):
        client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()


@respx.mock
def test_search_text_429_quota_raises_quota_exhausted():
    respx.post(SEARCH_TEXT_URL).mock(
        return_value=httpx.Response(
            429, json={"error": {"message": "Quota exceeded"}}
        )
    )
    client = PlacesClient("KEY")
    with pytest.raises(QuotaExhaustedError):
        client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()


# --------------------------------------------------------------------------- #
# Retry behavior
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Neutralize tenacity's blocking sleep so retry tests run instantly."""
    import tenacity.nap

    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda _seconds: None)


@respx.mock
def test_search_text_retries_then_succeeds():
    route = respx.post(SEARCH_TEXT_URL).mock(
        side_effect=[
            httpx.Response(503, json={"error": {"message": "transient"}}),
            httpx.Response(200, json={"places": [{"id": "ok"}], "nextPageToken": None}),
        ]
    )
    client = PlacesClient("KEY")
    resp = client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()

    assert resp.places == [{"id": "ok"}]
    assert route.call_count == 2


@respx.mock
def test_search_text_persistent_503_reraises_after_retries():
    route = respx.post(SEARCH_TEXT_URL).mock(
        return_value=httpx.Response(503, json={"error": {"message": "down"}})
    )
    client = PlacesClient("KEY")
    with pytest.raises(RetryablePlacesError):
        client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()

    # stop_after_attempt(5) -> 5 calls total.
    assert route.call_count == 5


@respx.mock
def test_search_text_fail_fast_not_retried():
    route = respx.post(SEARCH_TEXT_URL).mock(
        return_value=httpx.Response(403, json={"error": {"message": "bad key"}})
    )
    client = PlacesClient("KEY")
    with pytest.raises(FailFastError):
        client.search_text(build_body("x", lat=0.0, lng=0.0, radius_m=10.0))
    client.close()

    # FailFastError is not a RetryablePlacesError -> single attempt.
    assert route.call_count == 1
