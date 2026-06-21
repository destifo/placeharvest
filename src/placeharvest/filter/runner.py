"""Backend-agnostic batch runner: chunk, dispatch, parse, validate, merge, retry.

Implements the full validation table from the spec §4.6 so a flaky model never
corrupts the output: count mismatches retry then split; hallucinated ids are
dropped; omitted ids become ``uncertain``; invalid JSON retries at a smaller
batch size; persistent failure marks the batch ``uncertain`` rather than losing
records.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from .backends.base import AgentBackend
from .contract import (
    INSTRUCTIONS_VERSION,
    ResultItem,
    build_batch_request,
    parse_batch_result,
)
from .prompt import render_prompt
from ..state import FilterState


def chunks(seq: list[Any], size: int) -> Iterator[list[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def read_ndjson(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


@dataclass
class RunStats:
    keep: int = 0
    reject: int = 0
    uncertain: int = 0
    batches_ok: int = 0
    batches_failed: int = 0
    per_country: dict[str, dict[str, int]] = field(default_factory=dict)

    def tally(self, verdict: str, country: Optional[str]) -> None:
        if verdict == "keep":
            self.keep += 1
        elif verdict == "reject":
            self.reject += 1
        else:
            self.uncertain += 1
        c = country or "??"
        bucket = self.per_country.setdefault(
            c, {"keep": 0, "reject": 0, "uncertain": 0}
        )
        bucket[verdict] = bucket.get(verdict, 0) + 1


def _reconcile(
    results: list[ResultItem],
    batch: list[dict[str, Any]],
) -> dict[str, ResultItem]:
    """Apply the §4.6 merge rules, returning place_id -> ResultItem for the batch.

    * Results for ids not in the batch (hallucinations) are dropped.
    * Ids in the batch but missing from results become ``uncertain``.
    * Duplicate results for the same id keep the first.
    """
    input_ids = {r["place_id"] for r in batch}
    by_id: dict[str, ResultItem] = {}
    for r in results:
        if r.place_id not in input_ids:
            continue  # hallucinated id — drop
        by_id.setdefault(r.place_id, r)

    for pid in input_ids:
        if pid not in by_id:
            by_id[pid] = ResultItem(
                place_id=pid,
                verdict="uncertain",
                confidence=None,
                reason="model omitted this place",
            )
    return by_id


def _all_uncertain(
    batch: list[dict[str, Any]], reason: str
) -> dict[str, ResultItem]:
    return {
        r["place_id"]: ResultItem(
            place_id=r["place_id"], verdict="uncertain", confidence=None, reason=reason
        )
        for r in batch
    }


def _attempt_batch(
    backend: AgentBackend,
    batch: list[dict[str, Any]],
    target: str,
    batch_id: int,
) -> dict[str, ResultItem]:
    """One dispatch+parse+reconcile attempt. Raises on parse/validation failure."""
    req = build_batch_request(batch, target, batch_id)
    payload = req.model_dump_json()
    system_prompt = render_prompt(target, len(batch))
    raw = backend.run_batch(payload, system_prompt)
    parsed = parse_batch_result(raw)
    return _reconcile(parsed.results, batch)


def process_batch(
    backend: AgentBackend,
    batch: list[dict[str, Any]],
    target: str,
    batch_id: int,
    *,
    max_retries: int = 2,
) -> tuple[dict[str, ResultItem], bool]:
    """Process one batch with retry + split-on-failure. Returns (by_id, ok).

    Retry ladder per §4.6:
      1. retry the whole batch on transient/parse failure;
      2. on persistent failure with >1 item, split in half and recurse (smaller
         inputs parse more reliably);
      3. a single item that still fails becomes ``uncertain`` — never lost.
    """
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return _attempt_batch(backend, batch, target, batch_id), True
        except Exception as e:  # noqa: BLE001 — backend/parse errors are varied
            last_err = e

    # Persistent failure: split if we can, else mark uncertain.
    if len(batch) > 1:
        mid = len(batch) // 2
        left, lok = process_batch(
            backend, batch[:mid], target, batch_id, max_retries=max_retries
        )
        right, rok = process_batch(
            backend, batch[mid:], target, batch_id, max_retries=max_retries
        )
        merged = {**left, **right}
        return merged, (lok and rok)

    reason = f"backend failed after retries: {str(last_err)[:120]}"
    return _all_uncertain(batch, reason), False


def run_filter(
    backend: AgentBackend,
    infile: str | Path,
    outfile: str | Path,
    target: str,
    *,
    batch_size: int = 50,
    resume: bool = False,
    state_path: Optional[str | Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> RunStats:
    """Filter all records from ``infile`` into ``outfile`` with ``_filter`` set."""
    if not target:
        raise ValueError("a target description is required")

    records = read_ndjson(infile)
    out_path = Path(outfile)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    state_path = state_path or f"{outfile}.state.json"
    state = FilterState.load(state_path) if resume else FilterState(path=Path(state_path))

    mode_open = "a" if (resume and out_path.exists()) else "w"
    stats = RunStats()

    backend_meta = {
        "backend": backend.label,
        "instructions_version": INSTRUCTIONS_VERSION,
    }

    with out_path.open(mode_open) as out:
        for batch_id, batch in enumerate(chunks(records, batch_size)):
            if resume and state.is_done(batch_id):
                continue

            by_id, ok = process_batch(backend, batch, target, batch_id)
            stats.batches_ok += int(ok)
            stats.batches_failed += int(not ok)

            for rec in batch:
                result = by_id.get(rec["place_id"])
                verdict = result.verdict if result else "uncertain"
                rec["_filter"] = {
                    "verdict": verdict,
                    "confidence": result.confidence if result else None,
                    "reason": result.reason if result else "no result produced",
                    "batch_id": batch_id,
                    **backend_meta,
                }
                out.write(json.dumps(rec) + "\n")
                stats.tally(verdict, rec.get("country_code"))

            out.flush()
            state.mark_done(batch_id)
            state.save()
            if progress:
                progress(
                    f"batch {batch_id}: {len(batch)} places "
                    f"(keep={stats.keep} reject={stats.reject} "
                    f"uncertain={stats.uncertain})"
                )

    return stats
