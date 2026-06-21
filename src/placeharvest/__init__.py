"""placeharvest — harvest businesses from Google Places (New) and LLM-filter them.

Two stages with a durable NDJSON file in between:

    from placeharvest import PlacesClient, run_fetch, load_region, resolve_queries
    from placeharvest import make_backend, run_filter

Stage 1 (fetch) reads only ``GOOGLE_MAPS_API_KEY``. Stage 2 (filter) reads the
LLM credential for its configured provider, or none in cli mode.
"""

from .config import (
    ConfigError,
    FetchConfig,
    FilterConfig,
    build_filter_config,
    load_dotenv,
    load_profile,
    require_google_key,
    resolve_queries,
    validate_filter_matrix,
)
from .fetch import FetchStats, RegionSpec, estimate_cost, load_region, run_fetch
from .filter import RunStats, make_backend, run_filter
from .grid import BBox, Tile, generate_tiles, subdivide
from .places_client import PlacesClient
from .report import Report, build_report, export_csvs
from .schema import Place, normalize

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # config
    "ConfigError",
    "FetchConfig",
    "FilterConfig",
    "build_filter_config",
    "load_dotenv",
    "load_profile",
    "require_google_key",
    "resolve_queries",
    "validate_filter_matrix",
    # fetch
    "PlacesClient",
    "RegionSpec",
    "FetchStats",
    "estimate_cost",
    "load_region",
    "run_fetch",
    # grid
    "BBox",
    "Tile",
    "generate_tiles",
    "subdivide",
    # schema
    "Place",
    "normalize",
    # filter
    "make_backend",
    "run_filter",
    "RunStats",
    # report
    "Report",
    "build_report",
    "export_csvs",
]
