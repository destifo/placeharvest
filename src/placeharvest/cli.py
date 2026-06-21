"""`placeharvest` entrypoint: fetch / filter / report subcommands.

Anything settable by flag is also settable in ``--profile`` YAML; flags override
the profile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from . import config as cfg
from .fetch import estimate_cost, load_region, run_fetch
from .filter.backends.base import make_backend
from .filter.runner import run_filter
from .places_client import FailFastError, PlacesClient, QuotaExhaustedError
from .report import build_report, export_csvs

REGIONS_DIR = Path(__file__).resolve().parent.parent.parent / "examples" / "regions"


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def _resolve_region_path(name: str, profile: dict) -> Path:
    """Map a region name to its YAML: profile override, then examples/regions/."""
    regions_map = (profile.get("regions") or {})
    if isinstance(regions_map, dict) and name in regions_map:
        return Path(regions_map[name])
    candidate = REGIONS_DIR / f"{name}.yaml"
    if candidate.exists():
        return candidate
    raise cfg.ConfigError(
        f"unknown region {name!r}: no profile entry and no examples/regions/{name}.yaml"
    )


def _region_names(args_regions: list[str], profile: dict) -> list[str]:
    if args_regions == ["all"]:
        regions_map = profile.get("regions") or {}
        if regions_map:
            return list(regions_map)
        return sorted(p.stem for p in REGIONS_DIR.glob("*.yaml"))
    return args_regions


def cmd_fetch(args: argparse.Namespace) -> int:
    cfg.load_dotenv()
    profile = cfg.load_profile(args.profile)

    try:
        api_key = cfg.require_google_key()
    except cfg.ConfigError as e:
        if not args.dry_run:
            _eprint(str(e))
            return 2
        api_key = "DRY-RUN"  # dry-run spends nothing; key not needed

    regions = _region_names(args.region, profile)
    overall_rc = 0

    for region_name in regions:
        region_path = _resolve_region_path(region_name, profile)
        region = load_region(region_path)
        queries = cfg.resolve_queries(
            region_name, cli_queries=args.query, profile=profile
        )

        if args.dry_run:
            est = estimate_cost(region, queries)
            print(json.dumps(est, indent=2))
            continue

        out = args.out or f"data/raw/{region_name}.ndjson"
        print(f"[fetch] region={region_name} queries={queries} -> {out}")
        with PlacesClient(api_key) as client:
            try:
                stats = run_fetch(
                    client,
                    region,
                    queries,
                    out,
                    max_depth=args.max_depth,
                    resume=args.resume,
                    progress=lambda m: print(f"  {m}"),
                )
            except QuotaExhaustedError:
                _eprint("[fetch] quota/billing exhausted; checkpointed. Re-run --resume.")
                return 3
            except FailFastError as e:
                _eprint(f"[fetch] fatal: {e}")
                return 2
        print(
            f"[fetch] done: written={stats.written} duplicates={stats.duplicates} "
            f"requests={stats.requests} saturated={stats.saturated_tiles} "
            f"subtiles={stats.subtiles_enqueued}"
        )

    return overall_rc


def cmd_filter(args: argparse.Namespace) -> int:
    cfg.load_dotenv()
    profile = cfg.load_profile(args.profile)
    fc = cfg.build_filter_config(
        profile=profile,
        mode=args.mode,
        provider=args.provider,
        model=args.model,
        batch_size=args.batch_size,
        target=args.target,
        cli_bare=args.cli_bare,
    )
    if not fc.target:
        _eprint("[filter] --target is required (or set filter.target in the profile).")
        return 2

    try:
        backend = make_backend(
            fc.mode, fc.provider, fc.model, cli_bare=fc.cli_bare
        )
    except cfg.ConfigError as e:
        _eprint(f"[filter] {e}")
        return 2

    print(
        f"[filter] backend={backend.label} batch_size={fc.batch_size} "
        f"-> {args.out}"
    )
    stats = run_filter(
        backend,
        args.in_path,
        args.out,
        fc.target,
        batch_size=fc.batch_size,
        resume=args.resume,
        progress=lambda m: print(f"  {m}"),
    )
    print(
        f"[filter] done: keep={stats.keep} reject={stats.reject} "
        f"uncertain={stats.uncertain} batches_ok={stats.batches_ok} "
        f"batches_failed={stats.batches_failed}"
    )
    usage = backend.usage()
    if usage:
        print(f"[filter] token usage: {usage}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    rep = build_report(args.in_path)
    print(rep.as_text())
    if args.csv_dir:
        written = export_csvs(args.in_path, args.csv_dir)
        for verdict, path in written.items():
            print(f"[report] wrote {verdict}.csv -> {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="placeharvest", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    # fetch
    f = sub.add_parser("fetch", help="pull places from Google Places (New)")
    f.add_argument("--region", action="append", required=True, help="repeatable, or 'all'")
    f.add_argument("--query", action="append", help="repeatable search term")
    f.add_argument("--out", help="output NDJSON path (default data/raw/<region>.ndjson)")
    f.add_argument("--profile", help="profile YAML")
    f.add_argument("--dry-run", action="store_true", help="print tile/term/cost estimate")
    f.add_argument("--resume", action="store_true")
    f.add_argument("--max-depth", type=int, default=3)
    f.set_defaults(func=cmd_fetch)

    # filter
    fl = sub.add_parser("filter", help="LLM-filter false positives from NDJSON")
    fl.add_argument("--in", dest="in_path", required=True)
    fl.add_argument("--out", required=True)
    fl.add_argument("--target", help="description of what counts as a real match")
    fl.add_argument("--mode", choices=cfg.VALID_MODES)
    fl.add_argument("--provider", choices=cfg.VALID_PROVIDERS)
    fl.add_argument("--model")
    fl.add_argument("--batch-size", type=int)
    fl.add_argument("--profile")
    fl.add_argument("--resume", action="store_true")
    cli_bare = fl.add_mutually_exclusive_group()
    cli_bare.add_argument(
        "--cli-bare", dest="cli_bare", action="store_true", default=None,
        help="(cli mode) skip local config discovery; requires ANTHROPIC_API_KEY",
    )
    cli_bare.add_argument(
        "--no-cli-bare", dest="cli_bare", action="store_false",
        help="(cli mode) ride a logged-in CLI session",
    )
    fl.set_defaults(func=cmd_filter)

    # report
    r = sub.add_parser("report", help="summarize a filtered NDJSON + export CSVs")
    r.add_argument("--in", dest="in_path", required=True)
    r.add_argument("--csv-dir", help="if set, write keep.csv / uncertain.csv here")
    r.set_defaults(func=cmd_report)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except cfg.ConfigError as e:
        _eprint(f"error: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
