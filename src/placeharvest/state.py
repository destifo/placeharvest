"""Checkpoint/resume state for the fetcher and filter.

The fetch checkpoint records completed ``(tile, query)`` pairs, the set of seen
``place_id`` values (for dedup across resumes), and the pending sub-tile queue
from adaptive subdivision. It is rewritten atomically after every unit of work
so a crash never leaves a torn checkpoint.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


def _atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@dataclass
class FetchState:
    """Resumable state for a fetch run."""

    done_pairs: set[str] = field(default_factory=set)
    seen_place_ids: set[str] = field(default_factory=set)
    pending_subtiles: list[dict[str, Any]] = field(default_factory=list)
    path: Optional[Path] = None

    @staticmethod
    def pair_key(tile_key: str, query: str) -> str:
        return f"{tile_key}|{query}"

    def is_done(self, tile_key: str, query: str) -> bool:
        return self.pair_key(tile_key, query) in self.done_pairs

    def mark_done(self, tile_key: str, query: str) -> None:
        self.done_pairs.add(self.pair_key(tile_key, query))

    def add_seen(self, place_id: str) -> bool:
        """Record a place_id; return True if it was new (not seen before)."""
        if place_id in self.seen_place_ids:
            return False
        self.seen_place_ids.add(place_id)
        return True

    def to_json(self) -> str:
        return json.dumps(
            {
                "done_pairs": sorted(self.done_pairs),
                "seen_place_ids": sorted(self.seen_place_ids),
                "pending_subtiles": self.pending_subtiles,
            }
        )

    def save(self) -> None:
        if self.path is None:
            return
        _atomic_write(self.path, self.to_json())

    @classmethod
    def load(cls, path: str | os.PathLike) -> "FetchState":
        p = Path(path)
        if not p.exists():
            return cls(path=p)
        data = json.loads(p.read_text() or "{}")
        return cls(
            done_pairs=set(data.get("done_pairs", [])),
            seen_place_ids=set(data.get("seen_place_ids", [])),
            pending_subtiles=list(data.get("pending_subtiles", [])),
            path=p,
        )


def rehydrate_seen_from_ndjson(path: str | os.PathLike) -> set[str]:
    """Re-derive the seen-id set by scanning an existing NDJSON output file.

    Useful as a fallback when the checkpoint is missing but output exists.
    """
    p = Path(path)
    seen: set[str] = set()
    if not p.exists():
        return seen
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = rec.get("place_id")
            if pid:
                seen.add(pid)
    return seen


@dataclass
class FilterState:
    """Resumable state for a filter run: which batch ids are already written."""

    done_batches: set[int] = field(default_factory=set)
    path: Optional[Path] = None

    def is_done(self, batch_id: int) -> bool:
        return batch_id in self.done_batches

    def mark_done(self, batch_id: int) -> None:
        self.done_batches.add(batch_id)

    def save(self) -> None:
        if self.path is None:
            return
        _atomic_write(self.path, json.dumps({"done_batches": sorted(self.done_batches)}))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "FilterState":
        p = Path(path)
        if not p.exists():
            return cls(path=p)
        data = json.loads(p.read_text() or "{}")
        return cls(done_batches=set(data.get("done_batches", [])), path=p)
