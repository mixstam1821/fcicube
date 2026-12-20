"""The ``fcicube`` command line."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone

from . import __version__
from .config import load


def _kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = {"true": True, "false": False}.get(v.lower(), v)
    return out


def _bbox(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("bbox: W,S,E,N")
    return v


def _time(s):
    from .cube import utc

    if s.startswith("now"):
        now = datetime.now(timezone.utc)
        if s == "now":
            return now
        sign = -1 if s[3] == "-" else 1
        n, unit = s[4:-1], s[-1]
        return now + sign * timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[unit]: float(n)})
    return utc(s)


def _ctx(a):
    """Merged config: file, then command-line overrides."""
    cfg = load(a.config)
    cube = dict(cfg.get("cube", {}))
    so = dict(cfg.get("storage_options", {}))
    so.update(_kv(getattr(a, "storage_option", None)))
    if getattr(a, "store", None):
        cube["store"] = a.store
    if not cube.get("store"):
        sys.exit("error: no store given (--store or [cube] store in --config)")
    return cfg, cube, so


def _source(a, cfg):
    from .sources import DataStoreSource, LocalSource, make_source

    if getattr(a, "local", None):
        return LocalSource(a.local)
    src = dict(cfg.get("source", {}))
    if getattr(a, "collection", None):
        src["collection"] = a.collection
    if src.get("type", "datastore") == "datastore":
        return DataStoreSource(collection=src.get("collection", DataStoreSource.FDHSI))
    return make_source(src)


def _fmt(v):
    if isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def _print(obj, as_json, indent=0):
    if as_json:
        print(json.dumps(obj, indent=1, default=str))
        return
    pad = "  " * indent
    for k, v in obj.items():
        if isinstance(v, dict) and v:
            print(f"{pad}{k}:")
            _print(v, False, indent + 1)
        elif isinstance(v, list) and v and any(isinstance(x, dict) for x in v):
            print(f"{pad}{k}:")
            for x in v:
                print(f"{pad}  - " + ", ".join(f"{a}={_fmt(b)}" for a, b in x.items()) if isinstance(x, dict) else f"{pad}  - {x}")
        else:
            print(f"{pad}{k}: {_fmt(v)}")


def cmd_init(a):
    from .cube import Cube, CubeConfig

    cfg, cube, so = _ctx(a)
    for k in ["bbox", "channels", "start", "cycle_minutes", "chunk", "shard"]:
        v = getattr(a, k)
        if v is not None:
            cube[k] = v
    if "bbox" not in cube:
        sys.exit("error: --bbox W,S,E,N (or [cube] bbox) is required")
    c = CubeConfig(**{k: v for k, v in cube.items() if k != "store"})
    Cube.create(cube["store"], c, so, exist_ok=a.exist_ok)
    print(f"created {cube['store']}: {len(c.channels)} channels over {c.bbox}, slots every {c.cycle_minutes} min from {c.start}")


def _open_or_create(a, cfg, cube, so):
    from .cube import Cube, CubeConfig

    try:
        return Cube.open(cube["store"], so, mode="r+")
    except (FileNotFoundError, ValueError) as e:
        if "bbox" not in cube:
            sys.exit(f"error: cannot open {cube['store']} ({e}); create it with `fcicube init` or give [cube] bbox in the config")
        return Cube.create(cube["store"], CubeConfig(**{k: v for k, v in cube.items() if k != "store"}), so, exist_ok=True)


def cmd_ingest(a):
    from .pipeline import ingest

    cfg, cube_cfg, so = _ctx(a)
    cube = _open_or_create(a, cfg, cube_cfg, so)
    src = _source(a, cfg)
    start, end = _time(a.start), _time(a.end)

    def show(r):
        mb = r.bytes_downloaded / 1e6
        print(f"{r.status:9s} slot {r.slot:6d} {r.time:%Y-%m-%d %H:%M}  {r.chunks_used:3d}/{r.chunks_total} chunks  {mb:7.1f} MB  {r.seconds:6.1f} s  {r.message}", flush=True)

    res = ingest(cube, src, start, end, workers=a.workers, parallel_products=a.parallel, overwrite=a.overwrite, cache_dir=a.cache_dir, progress=show)
    n = {s: sum(r.status == s for r in res) for s in ("ingested", "skipped", "failed")}
    print(f"{len(res)} products: {n['ingested']} ingested, {n['skipped']} already there, {n['failed']} failed")
    return 1 if n["failed"] else 0


def cmd_watch(a):
    from .watch import WatchConfig, watch

    cfg, cube_cfg, so = _ctx(a)
    cube = _open_or_create(a, cfg, cube_cfg, so)
    w = dict(cfg.get("watch", {}))
    for k in ["interval_minutes", "latency_minutes", "backfill_hours", "max_per_run", "workers"]:
        v = getattr(a, k, None)
        if v is not None:
            w[k] = v
    watch(cube, _source(a, cfg), WatchConfig(**w), once=a.once, force_lock=a.force_lock)


def cmd_info(a):
    from .cube import Cube
    from .ops import info

    _, c, so = _ctx(a)
    _print(info(Cube.open(c["store"], so)), a.json)


def cmd_validate(a):
    from .cube import Cube
    from .ops import validate

    _, c, so = _ctx(a)
    r = validate(Cube.open(c["store"], so, mode="r+" if a.repair else "r"), deep=a.deep, repair=a.repair)
    _print(r, a.json)
    return 0 if r["ok"] else 1


def cmd_search(a):
    cfg = load(a.config)
    src = _source(a, cfg)
    ps = src.search(_time(a.start), _time(a.end))
    for p in ps:
        print(f"{p.start:%Y-%m-%d %H:%M:%S}  {p.id}")
    print(f"{len(ps)} products", file=sys.stderr)


def cmd_export(a):
    from .cube import Cube
    from .export import export_cog

    _, c, so = _ctx(a)
    p = export_cog(Cube.open(c["store"], so), a.channel, _time(a.time), a.out, quantity=a.quantity, reproject=a.reproject, resolution=a.resolution)
    print("wrote", p)


def cmd_stac(a):
    from .cube import Cube
    from .stac import write_catalog

    _, c, so = _ctx(a)
    print("wrote", write_catalog(Cube.open(c["store"], so), a.out, cogs=a.cog, zarr_href=a.href))


def cmd_rechunk(a):
    from .cube import Cube
    from .export import rechunk

    _, c, so = _ctx(a)
    rechunk(Cube.open(c["store"], so), a.target, time_chunk=a.time_chunk, space_chunk=a.space_chunk, storage_options=_kv(a.target_option),
            start=a.start, end=a.end, progress=(lambda m: print(m, flush=True)) if a.verbose else None)
    print("wrote", a.target)


def cmd_report(a):
    from .cube import Cube
    from .report import markdown, report

    _, c, so = _ctx(a)
    r = report(Cube.open(c["store"], so), timeseries_store=a.rechunked, storage_options=so, channel=a.channel)
    md = markdown(r)
    if a.out:
        with open(a.out, "w") as f:
            f.write(md)
        print("wrote", a.out, file=sys.stderr)
    if a.json:
        print(json.dumps(r, indent=1, default=str))
    elif not a.out:
        print(md)


def cmd_demo(a):
    from .testing import make_series

    paths = make_series(a.out, _time(a.start), a.slots, factor=a.factor, nchunks=a.chunks)
    print(f"wrote {len(paths)} synthetic FCI L1c products (zip, {a.chunks} body chunks each) to {a.out}")
    t0, t1 = _time(a.start), _time(a.start) + timedelta(minutes=10 * (a.slots - 1))
    print("next:")
    print(f"  fcicube init   -s demo.zarr --bbox=-12,34,32,60 --start {t0:%Y-%m-%dT%H:%MZ}")
    print(f"  fcicube ingest -s demo.zarr --local {a.out} --start {t0:%Y-%m-%dT%H:%MZ} --end {t1:%Y-%m-%dT%H:%MZ}")
    print("  fcicube info   -s demo.zarr")


def cmd_show(a):
    from .cube import Cube

    _, c, so = _ctx(a)
    for g, ds in Cube.open(c["store"], so).datasets().items():
        print(f"--- group {g}")
        print(ds)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fcicube", description="MTG FCI Level-1c -> cloud-optimized Zarr v3 datacubes")
    p.add_argument("-V", "--version", action="version", version=f"fcicube {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, store=True):
        sp.add_argument("-c", "--config", help="TOML config file")
        if store:
            sp.add_argument("-s", "--store", help="cube location: path, s3://..., gs://... (overrides the config)")
            sp.add_argument("-o", "--storage-option", action="append", metavar="KEY=VALUE", help="fsspec option, e.g. endpoint_url=http://localhost:9000")
        sp.add_argument("--json", action="store_true", help="JSON output")

    def source_args(sp):
        sp.add_argument("--local", nargs="+", metavar="PATH", help="ingest local .nc / .zip files or folders instead of the Data Store")
        sp.add_argument("--collection", help="Data Store collection (default EO:EUM:DAT:0662, FCI L1c FDHSI)")

    sp = sub.add_parser("init", help="create an empty cube")
    common(sp)
    sp.add_argument("--bbox", type=_bbox, help="W,S,E,N degrees")
    sp.add_argument("--channels", help='comma-separated channels or "all" (default: vis_06,vis_08,nir_16,ir_38,wv_63,ir_105,ir_123)')
    sp.add_argument("--start", help="first slot, e.g. 2026-06-01T00:00Z")
    sp.add_argument("--cycle-minutes", type=int)
    sp.add_argument("--chunk", type=int, help="spatial chunk size (default 256)")
    sp.add_argument("--shard", type=int, help="spatial shard size (default 2048)")
    sp.add_argument("--exist-ok", action="store_true")
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("ingest", help="ingest the products of a time range")
    common(sp)
    source_args(sp)
    sp.add_argument("--start", required=True, help="ISO time or now-6h")
    sp.add_argument("--end", default="now", help="ISO time or now (default)")
    sp.add_argument("--workers", type=int, default=8, help="parallel downloads per product")
    sp.add_argument("--parallel", type=int, default=1, help="products ingested in parallel")
    sp.add_argument("--overwrite", action="store_true", help="re-ingest slots that are already there")
    sp.add_argument("--cache-dir", help="where downloads go while a product is ingested (default: system temp)")
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("watch", help="keep the cube up to date (scheduler)")
    common(sp)
    source_args(sp)
    sp.add_argument("--once", action="store_true", help="one pass and exit (cron / CronJob)")
    sp.add_argument("--interval-minutes", type=float)
    sp.add_argument("--latency-minutes", type=float, help="how old a slot must be before it is expected (default 20)")
    sp.add_argument("--backfill-hours", type=float, help="how far back to fill gaps (default 6)")
    sp.add_argument("--max-per-run", type=int)
    sp.add_argument("--workers", type=int)
    sp.add_argument("--force-lock", action="store_true", help="take over the writer lock")
    sp.set_defaults(fn=cmd_watch)

    sp = sub.add_parser("info", help="contents, gaps, storage, ingest statistics")
    common(sp)
    sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("validate", help="check flags, manifest and data agree")
    common(sp)
    sp.add_argument("--deep", action="store_true", help="also read every slot")
    sp.add_argument("--repair", action="store_true", help="mark bad slots missing (re-ingested next time)")
    sp.set_defaults(fn=cmd_validate)

    sp = sub.add_parser("show", help="print the xarray view of the cube")
    common(sp)
    sp.set_defaults(fn=cmd_show)

    sp = sub.add_parser("search", help="list products of the source")
    common(sp, store=False)
    source_args(sp)
    sp.add_argument("--start", required=True)
    sp.add_argument("--end", default="now")
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("export-cog", help="one channel at one time as a Cloud-Optimized GeoTIFF")
    common(sp)
    sp.add_argument("--channel", required=True)
    sp.add_argument("--time", required=True, help="nearest slot is used")
    sp.add_argument("--out", required=True)
    sp.add_argument("--quantity", choices=["physical", "radiance"], default="physical")
    sp.add_argument("--reproject", help="target CRS, e.g. EPSG:4326 (default: native geostationary grid)")
    sp.add_argument("--resolution", type=float, help="target resolution in CRS units (with --reproject)")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("stac", help="write a STAC collection (and items for COGs)")
    common(sp)
    sp.add_argument("--out", required=True, help="folder")
    sp.add_argument("--cog", nargs="*", help="COG files to add as items")
    sp.add_argument("--href", help="public URL of the Zarr store for the asset")
    sp.set_defaults(fn=cmd_stac)

    sp = sub.add_parser("rechunk", help="time-series-optimized copy (long time chunks)")
    common(sp)
    sp.add_argument("--target", required=True)
    sp.add_argument("--target-option", action="append", metavar="KEY=VALUE")
    sp.add_argument("--time-chunk", type=int, default=144, help="slots per chunk (144 = one day)")
    sp.add_argument("--space-chunk", type=int, default=64)
    sp.add_argument("--start")
    sp.add_argument("--end")
    sp.set_defaults(fn=cmd_rechunk)

    sp = sub.add_parser("report", help="measured results (download savings, speed, storage, read times) as Markdown")
    common(sp)
    sp.add_argument("--out", help="write the Markdown here (e.g. RESULTS.md)")
    sp.add_argument("--rechunked", help="a rechunked copy (fcicube rechunk) to compare read times with")
    sp.add_argument("--channel", help="channel for the read benchmark (default ir_105)")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("demo-data", help="write synthetic FCI L1c products (try fcicube without an account)")
    sp.add_argument("out")
    sp.add_argument("--start", default="2026-06-20T10:00Z")
    sp.add_argument("--slots", type=int, default=6)
    sp.add_argument("--factor", type=int, default=8, help="full disc reduced by this factor (8: 696 px at 2 km)")
    sp.add_argument("--chunks", type=int, default=40)
    sp.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    for noisy in ["botocore", "s3fs", "fsspec", "urllib3", "aiobotocore", "asyncio"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        return a.fn(a) or 0
    except ImportError as e:
        extra = {"rasterio": "cog", "s3fs": "s3", "gcsfs": "gcs", "pyproj": "cog"}.get(getattr(e, "name", "") or "", "all")
        print(f"error: {e}. Install the optional dependency: pip install 'fcicube[{extra}]'", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
