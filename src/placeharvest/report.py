"""Summary + CSV exports grouped by country.

Reads a filtered NDJSON file and emits a human run-report plus keep.csv /
uncertain.csv grouped by ``country_code``.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

CSV_COLUMNS = [
    "place_id",
    "name",
    "formatted_address",
    "locality",
    "admin_area_1",
    "country_code",
    "lat",
    "lng",
    "primary_type",
    "website",
    "google_maps_uri",
    "rating",
    "user_rating_count",
    "verdict",
    "confidence",
    "reason",
]


@dataclass
class Report:
    total: int = 0
    keep: int = 0
    reject: int = 0
    uncertain: int = 0
    unfiltered: int = 0
    closed_permanently: int = 0
    spillover: int = 0
    per_country: dict[str, dict[str, int]] = field(default_factory=dict)
    backend: Optional[str] = None

    def as_text(self) -> str:
        lines = [
            "=== placeharvest report ===",
            f"total records:        {self.total}",
            f"  keep:               {self.keep}",
            f"  reject:             {self.reject}",
            f"  uncertain:          {self.uncertain}",
            f"  unfiltered:         {self.unfiltered}",
            f"CLOSED_PERMANENTLY:   {self.closed_permanently}",
            f"spillover (beyond tile radius): {self.spillover}",
            f"backend:              {self.backend or 'n/a'}",
            "",
            "per country (keep / reject / uncertain):",
        ]
        for cc in sorted(self.per_country):
            b = self.per_country[cc]
            lines.append(
                f"  {cc}: {b.get('keep', 0)} / {b.get('reject', 0)} / "
                f"{b.get('uncertain', 0)}"
            )
        return "\n".join(lines)


def _iter_records(path: str | Path):
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_report(infile: str | Path) -> Report:
    rep = Report()
    for rec in _iter_records(infile):
        rep.total += 1
        flt = rec.get("_filter")
        if not flt:
            rep.unfiltered += 1
        else:
            verdict = flt.get("verdict", "uncertain")
            if verdict == "keep":
                rep.keep += 1
            elif verdict == "reject":
                rep.reject += 1
            else:
                rep.uncertain += 1
            rep.backend = rep.backend or flt.get("backend")
            cc = rec.get("country_code") or "??"
            bucket = rep.per_country.setdefault(
                cc, {"keep": 0, "reject": 0, "uncertain": 0}
            )
            bucket[verdict] = bucket.get(verdict, 0) + 1

        if rec.get("business_status") == "CLOSED_PERMANENTLY":
            rep.closed_permanently += 1

        tile = rec.get("_source_tile") or {}
        dist = rec.get("_dist_from_tile_center_km")
        if tile and dist is not None and dist > (tile.get("radius_m", 0) / 1000.0):
            rep.spillover += 1
    return rep


def _flat_row(rec: dict[str, Any]) -> dict[str, Any]:
    flt = rec.get("_filter") or {}
    row = {col: rec.get(col) for col in CSV_COLUMNS if col in rec}
    row["verdict"] = flt.get("verdict")
    row["confidence"] = flt.get("confidence")
    row["reason"] = flt.get("reason")
    return row


def export_csvs(infile: str | Path, out_dir: str | Path) -> dict[str, str]:
    """Write keep.csv and uncertain.csv (grouped by country) into ``out_dir``.

    Rows are sorted by country_code then name so each file reads country-by-
    country. Returns a map of verdict -> written path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in _iter_records(infile):
        flt = rec.get("_filter") or {}
        verdict = flt.get("verdict")
        if verdict in ("keep", "uncertain"):
            buckets[verdict].append(_flat_row(rec))

    written: dict[str, str] = {}
    for verdict, rows in buckets.items():
        rows.sort(key=lambda r: (r.get("country_code") or "", r.get("name") or ""))
        path = out_dir / f"{verdict}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in CSV_COLUMNS})
        written[verdict] = str(path)
    return written
