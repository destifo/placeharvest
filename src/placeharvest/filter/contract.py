"""The JSON in/out contract every backend must honor (pydantic).

Input projection -> model -> strict JSON output, validated here. The same
contract is used by all four backends, so the runner's parse/validate/merge code
is entirely backend-agnostic.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

INSTRUCTIONS_VERSION = "1.0"

Verdict = Literal["keep", "reject", "uncertain"]

# Fields projected into the batch sent to the model — enough to judge a match
# without paying for reviews in the bulk pull.
BATCH_FIELDS = (
    "place_id",
    "name",
    "primary_type",
    "types",
    "formatted_address",
    "website",
    "editorial_summary",
    "rating",
    "user_rating_count",
    "business_status",
)


class BatchItem(BaseModel):
    place_id: str
    name: Optional[str] = None
    primary_type: Optional[str] = None
    types: list[str] = Field(default_factory=list)
    formatted_address: Optional[str] = None
    website: Optional[str] = None
    editorial_summary: Optional[str] = None
    rating: Optional[float] = None
    user_rating_count: Optional[int] = None
    business_status: Optional[str] = None


class BatchRequest(BaseModel):
    batch_id: int
    target: str
    instructions_version: str = INSTRUCTIONS_VERSION
    places: list[BatchItem]


class ResultItem(BaseModel):
    place_id: str
    verdict: Verdict
    confidence: Optional[float] = None
    reason: Optional[str] = None

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return max(0.0, min(1.0, float(v)))


class BatchResult(BaseModel):
    batch_id: int
    results: list[ResultItem]


# JSON Schema for backends that support forced structured output (OpenAI / Codex).
RESULT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["batch_id", "results"],
    "properties": {
        "batch_id": {"type": "integer"},
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["place_id", "verdict"],
                "properties": {
                    "place_id": {"type": "string"},
                    "verdict": {"enum": ["keep", "reject", "uncertain"]},
                    "confidence": {"type": ["number", "null"]},
                    "reason": {"type": ["string", "null"]},
                },
            },
        },
    },
}


def project_record(record: dict[str, Any]) -> BatchItem:
    """Project a full NDJSON record down to the fields the model judges on.

    Null-safe: a record missing ``types`` (a non-optional list on the model)
    must not crash the whole batch, so a missing/None value defaults to [].
    """
    projected = {k: record.get(k) for k in BATCH_FIELDS}
    if projected.get("types") is None:
        projected["types"] = []
    return BatchItem(**projected)


def build_batch_request(
    records: list[dict[str, Any]], target: str, batch_id: int
) -> BatchRequest:
    return BatchRequest(
        batch_id=batch_id,
        target=target,
        places=[project_record(r) for r in records],
    )


def extract_json_object(text: str) -> str:
    """Pull the first balanced top-level JSON object out of model output.

    Handles markdown ```json fences and leading/trailing prose by scanning for
    the first ``{`` and matching braces (string-aware). Raises ValueError if no
    balanced object is found.
    """
    s = text.strip()
    # Strip code fences if the whole thing is fenced.
    if s.startswith("```"):
        s = s.split("```", 2)
        s = s[1] if len(s) > 1 else text
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()

    start = s.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")

    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    raise ValueError("unbalanced JSON object in model output")


def parse_batch_result(raw: str) -> BatchResult:
    """Parse and validate raw model output into a :class:`BatchResult`.

    Coerces unknown verdicts to ``uncertain`` rather than failing, so a single
    bad label doesn't sink an otherwise-good batch.
    """
    obj_text = extract_json_object(raw)
    try:
        data = json.loads(obj_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON in model output: {e}") from e

    # Coerce out-of-enum verdicts before strict validation.
    for r in data.get("results", []) or []:
        if isinstance(r, dict) and r.get("verdict") not in (
            "keep",
            "reject",
            "uncertain",
        ):
            r["verdict"] = "uncertain"

    try:
        return BatchResult(**data)
    except ValidationError as e:
        raise ValueError(f"output failed contract validation: {e}") from e
