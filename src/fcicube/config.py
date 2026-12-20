"""Configuration files (TOML). Everything can also be given on the command line.

Example (``cube.toml``)::

    [cube]
    store = "s3://fci/europe.zarr"          # or a local path
    bbox = [-12.0, 34.0, 32.0, 60.0]        # W, S, E, N
    channels = ["vis_06", "vis_08", "nir_16", "ir_38", "wv_63", "ir_105", "ir_123"]  # or "all"
    start = "2026-06-01T00:00:00Z"
    cycle_minutes = 10
    chunk = 256
    shard = 2048

    [source]
    type = "datastore"                      # or "local" with paths = [...]
    collection = "EO:EUM:DAT:0662"

    [watch]
    interval_minutes = 10
    latency_minutes = 20
    backfill_hours = 6
    max_per_run = 12

    [storage_options]                       # passed to fsspec, e.g. for MinIO / S3
    endpoint_url = "http://localhost:9000"

Strings of the form ``${NAME}`` are replaced by environment variables (for secrets).
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path


def _expand(v):
    if isinstance(v, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    return v


def load(path: str | Path | None) -> dict:
    if not path:
        return {}
    with open(path, "rb") as f:
        return _expand(tomllib.load(f))
