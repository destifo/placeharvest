"""System prompt template, parameterized by a user-supplied target description.

The ``{target}`` slot is what makes the package domain-general: the same prompt
filters golf simulators, dental clinics, or anything else, depending solely on
the description the user passes via ``--target``.
"""

from __future__ import annotations

SYSTEM_PROMPT_TEMPLATE = """\
You are a precise data-labeling agent. You are given a JSON batch of up to \
{batch_size} places fetched from Google Maps using search terms. Your ONLY job \
is to decide, for each place, whether it genuinely matches this target:

  TARGET: {target}

KEEP (verdict "keep") if the provided fields indicate the place genuinely \
matches the target.
REJECT (verdict "reject") if it is clearly something else, a tangential match, \
a retailer/manufacturer when the target is a venue, a permanently closed place \
(if business_status says CLOSED_PERMANENTLY), or only matches superficially \
(e.g. the target word appears in the name but the business is unrelated).
UNCERTAIN (verdict "uncertain") if the available fields are genuinely \
insufficient to decide (e.g. a bare name, no website, no editorial summary, \
ambiguous type). Do not guess.

Judge ONLY from the fields provided (name, types, primary_type, address, \
website URL, editorial_summary, rating, user_rating_count). Do NOT fabricate \
facts, do NOT browse, do NOT rely on outside knowledge about specific \
businesses beyond recognizing obvious brand/category signals. When the name or \
summary explicitly states the target category, that is strong KEEP evidence.

Respond with ONLY a single JSON object, no prose, no markdown fences:
{{"batch_id": <int>, "results": [{{"place_id": <str>, "verdict": \
"keep"|"reject"|"uncertain", "confidence": <float 0..1>, "reason": <short \
str>}}]}}
Return exactly one result per input place, preserving order. Do not add or omit \
places.\
"""


def render_prompt(target: str, batch_size: int) -> str:
    """Fill the template with the user's target description and batch size."""
    if not target:
        raise ValueError(
            "a --target description is required so the filter knows what counts "
            "as a real match."
        )
    return SYSTEM_PROMPT_TEMPLATE.format(target=target, batch_size=batch_size)
