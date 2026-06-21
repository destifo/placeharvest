"""Thin client for the Google Places API (New) ``places:searchText`` endpoint.

No maintained pip package exposes ``nextPageToken`` on the new Text Search
endpoint, so this is a direct REST client. It owns exactly the behaviors that
the API's hard constraints demand:

  * The field mask is mandatory and governs cost — never ``*``.
  * Max 20 results/page, max 3 pages/query (60 hard ceiling per query+tile).
  * Pagination passes ``nextPageToken`` back as ``pageToken``; **every other
    body field must be byte-identical to page 1** or the API returns
    INVALID_ARGUMENT. We store the page-1 body and only swap ``pageToken``.
  * A fresh token may 400 if used too fast; callers settle ~2s before paging,
    and a token-related 400 on page 2/3 is treated as retryable.

Error classes (see :class:`PlacesError` subclasses) let the orchestrator decide
fail-fast vs. retry vs. stop-and-checkpoint per the spec's error table.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

SEARCH_TEXT_URL = "https://places.googleapis.com/v1/places:searchText"

# Tuned field mask. nextPageToken is top-level (no places. prefix). Atmosphere
# fields rating/userRatingCount are included (cheap, help filtering); reviews are
# deliberately excluded (5 reviews x every place is a large cost multiplier).
DEFAULT_FIELD_MASK = ",".join(
    [
        "nextPageToken",
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.addressComponents",
        "places.location",
        "places.types",
        "places.primaryType",
        "places.primaryTypeDisplayName",
        "places.businessStatus",
        "places.nationalPhoneNumber",
        "places.internationalPhoneNumber",
        "places.websiteUri",
        "places.googleMapsUri",
        "places.rating",
        "places.userRatingCount",
        "places.editorialSummary",
        "places.regularOpeningHours",
    ]
)

MAX_PAGES = 3
PAGE_SIZE = 20


class PlacesError(Exception):
    """Base for Places client errors."""


class FailFastError(PlacesError):
    """Unrecoverable: bad key, API not enabled, malformed mask. Do not retry."""


class QuotaExhaustedError(PlacesError):
    """Billing/quota exhausted. Stop and checkpoint; don't burn retries."""


class RetryablePlacesError(PlacesError):
    """Transient: 5xx, rate limit, or a too-fast page token. Backoff and retry."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class SearchResponse:
    """One page of results."""

    def __init__(self, places: list[dict[str, Any]], next_page_token: Optional[str]):
        self.places = places
        self.next_page_token = next_page_token


def build_body(
    text_query: str,
    *,
    lat: float,
    lng: float,
    radius_m: float,
    language_code: Optional[str] = None,
    region_code: Optional[str] = None,
    page_size: int = PAGE_SIZE,
    page_token: Optional[str] = None,
) -> dict[str, Any]:
    """Build a request body. On pages 2+, pass ONLY ``page_token`` differently.

    The orchestrator must build the page-1 body once and, for subsequent pages,
    re-call this with the identical arguments plus ``page_token`` — every other
    field stays byte-identical, satisfying the API's pagination constraint.
    """
    body: dict[str, Any] = {
        "textQuery": text_query,
        "locationBias": {
            "circle": {
                "center": {"latitude": lat, "longitude": lng},
                "radius": radius_m,
            }
        },
        "pageSize": page_size,
    }
    if language_code:
        body["languageCode"] = language_code
    if region_code:
        body["regionCode"] = region_code
    if page_token:
        body["pageToken"] = page_token
    return body


def _classify_http_error(resp: httpx.Response) -> PlacesError:
    """Map an HTTP error response to the right PlacesError subclass."""
    status = resp.status_code
    try:
        payload = resp.json()
    except Exception:
        payload = {}
    message = ""
    if isinstance(payload, dict):
        message = (payload.get("error", {}) or {}).get("message", "") or resp.text
    lower = message.lower()

    if status == 403:
        return FailFastError(
            f"403 from Places API — invalid key or API not enabled. Enable the "
            f"'Places API (New)' in Google Cloud and check the key. Detail: {message}"
        )
    if status == 400:
        if "field" in lower and "mask" in lower:
            return FailFastError(f"400 field mask malformed (code bug): {message}")
        if "token" in lower or "pagetoken" in lower:
            return RetryablePlacesError(f"400 page token used too fast: {message}")
        return FailFastError(f"400 invalid argument: {message}")
    if status == 429:
        retry_after = resp.headers.get("Retry-After")
        if "quota" in lower or "billing" in lower:
            return QuotaExhaustedError(f"429 quota/billing exhausted: {message}")
        return RetryablePlacesError(
            f"429 rate limited: {message}",
            retry_after=float(retry_after) if retry_after else None,
        )
    if status in (500, 502, 503, 504):
        return RetryablePlacesError(f"{status} transient server error: {message}")
    return PlacesError(f"{status} unexpected: {message}")


class PlacesClient:
    """Synchronous Places (New) Text Search client with retry on transients."""

    def __init__(
        self,
        api_key: str,
        *,
        field_mask: str = DEFAULT_FIELD_MASK,
        timeout: float = 30.0,
        client: Optional[httpx.Client] = None,
    ):
        if not api_key:
            raise FailFastError("api_key is required")
        self.api_key = api_key
        self.field_mask = field_mask
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "PlacesClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type(RetryablePlacesError),
        wait=wait_exponential_jitter(initial=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def search_text(self, body: dict[str, Any]) -> SearchResponse:
        """POST one page. Retries transient errors; re-raises fail-fast/quota."""
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self.api_key,
            "X-Goog-FieldMask": self.field_mask,
        }
        resp = self._client.post(SEARCH_TEXT_URL, json=body, headers=headers)
        if resp.is_error:
            raise _classify_http_error(resp)
        data = resp.json()
        return SearchResponse(
            places=data.get("places", []) or [],
            next_page_token=data.get("nextPageToken"),
        )
