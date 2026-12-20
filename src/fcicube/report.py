"""Measured results of a cube: what the ingest downloaded and how long it took, what is stored, how
fast typical reads are. ``fcicube report`` writes them as a Markdown section for a README (and JSON).

Every figure is measured on the cube itself (manifest records, storage listing, timed reads), except
the lines marked "projected", which multiply the measured per-slot figures.
"""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone

import numpy as np

from . import __version__
from .cube import Cube
from .ops import info

MB = 1e6


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def _timed(fn, repeat: int = 3) -> float:
    """Best of ``repeat`` wall-clock seconds (the first call warms metadata caches)."""
    fn()
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def read_benchmarks(cube: Cube, timeseries_store: str | None = None, storage_options: dict | None = None, channel: str | None = None) -> dict:
    """Times three typical reads on the cube (and on a rechunked copy, if given):
    one full map (one channel, one slot), one pixel's whole history, and a 32x32 box's history."""
    import xarray as xr

    from .channels import CHANNELS

    cfg = cube.config
    usable = [c for c in cfg.channels if cube.initialized(CHANNELS[c].grid)]
    if not usable:
        return {}
    ch = channel or ("ir_105" if "ir_105" in usable else usable[0])
    g = CHANNELS[ch].grid
    ds = cube.dataset(g)
    avail = np.flatnonzero(ds.available.values)
    if avail.size == 0:
        return {}
    t_first, t_last = ds.time.values[avail[0]], ds.time.values[avail[-1]]
    ny, nx = ds.sizes["y"], ds.sizes["x"]
    r, c = ny // 2, nx // 2
    out = {"channel": ch, "group": g, "slots": int(avail[-1] - avail[0] + 1), "map_shape": [ny, nx]}

    def reads(d, label):
        a = d[ch].sel(time=slice(t_first, t_last))     # the same slots in both layouts
        if a.sizes["time"] != out["slots"]:
            return
        out[label] = {
            "map_s": _timed(lambda: a.sel(time=t_last).values),
            "pixel_series_s": _timed(lambda: a.isel(y=r, x=c).values),
            "box_series_s": _timed(lambda: a.isel(y=slice(r, r + 32), x=slice(c, c + 32)).values),
        }

    reads(ds, "cube")
    if timeseries_store:
        kw = {"storage_options": storage_options} if "://" in timeseries_store and storage_options else {}
        ts = xr.open_zarr(timeseries_store, group=g, consolidated=None, **kw)
        if ch in ts:
            reads(ts, "rechunked")
    return out


def report(cube: Cube, timeseries_store: str | None = None, storage_options: dict | None = None, channel: str | None = None) -> dict:
    d = info(cube)
    recs = list(cube.records().values())
    r = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fcicube": __version__, "info": d}
    if recs:
        sec = [x.get("seconds", 0) for x in recs]
        dl = [x.get("bytes_downloaded", 0) for x in recs]
        used = [x.get("chunks_used", 0) for x in recs]
        got = [x.get("chunks_downloaded", 0) for x in recs]
        tot = [x.get("chunks_total", 0) for x in recs]
        # full product estimated from the mean size of the chunk files actually downloaded
        per_chunk = [b / n for b, n in zip(dl, got) if n]
        full = statistics.mean(per_chunk) * statistics.mean(tot) if per_chunk else None
        r["ingest"] = {
            "slots": len(recs),
            "seconds_mean": statistics.mean(sec), "seconds_p50": _pct(sec, 50), "seconds_p95": _pct(sec, 95),
            "mb_downloaded_mean": statistics.mean(dl) / MB,
            "chunks_downloaded_mean": statistics.mean(got), "chunks_used_mean": statistics.mean(used), "chunks_total_mean": statistics.mean(tot),
            "mb_full_product_est": full / MB if full else None,
            "download_saving_pct": 100 * (1 - statistics.mean(dl) / full) if full else None,
            "warnings": sum(len(x.get("warnings", [])) for x in recs),
        }
    if d.get("bytes_per_slot"):
        per = d["bytes_per_slot"]
        slots_day = 24 * 60 / cube.config.cycle_minutes
        r["storage"] = {"stored_mb": d["stored_bytes"] / MB, "mb_per_slot": per / MB, "compression_ratio": d.get("compression_ratio"),
                        "gb_per_day_projected": per * slots_day / 1e9, "tb_per_year_projected": per * slots_day * 365 / 1e12}
    r["reads"] = read_benchmarks(cube, timeseries_store, storage_options, channel)
    return r


def _f(v, nd=1):
    return "–" if v is None else f"{v:,.{nd}f}"


def markdown(r: dict) -> str:
    d = r["info"]
    L = [f"## Results", "",
         f"Measured with `fcicube report` (fcicube {r['fcicube']}, {r['generated'][:16].replace('T', ' ')} UTC) on `{d['store']}`.", "",
         "| cube | |", "|---|---|",
         f"| area (W, S, E, N) | {', '.join(str(v) for v in d['bbox'])} |",
         f"| channels | {len(d['channels'])}: {', '.join(d['channels'])} |"]
    for g, gi in d.get("groups", {}).items():
        L.append(f"| {g} grid | {gi['shape'][2]} × {gi['shape'][1]} px, chunks {gi['chunks'][1]}², shards {gi['shards'][1] if gi['shards'] else '–'}² |")
    if d.get("first"):
        L.append(f"| period | {d['first'][:16]} → {d['last'][:16]} UTC, {d['available']} slots, completeness {100 * d['completeness']:.1f} % |")
    if "ingest" in r:
        i = r["ingest"]
        L += ["", "| ingest (per 10-min slot) | |", "|---|---|",
              f"| downloaded | {_f(i['mb_downloaded_mean'])} MB ({_f(i['chunks_downloaded_mean'])} of {_f(i['chunks_total_mean'], 0)} chunk files) |"]
        if i["mb_full_product_est"]:
            L.append(f"| full product (estimated) | {_f(i['mb_full_product_est'])} MB → **{_f(i['download_saving_pct'], 0)} % less downloaded** |")
        L += [f"| time | mean {_f(i['seconds_mean'])} s, median {_f(i['seconds_p50'])} s, p95 {_f(i['seconds_p95'])} s |",
              f"| re-packing warnings | {i['warnings']} |"]
    if "storage" in r:
        s = r["storage"]
        L += ["", "| storage | |", "|---|---|",
              f"| stored | {_f(s['stored_mb'])} MB, {_f(s['mb_per_slot'], 2)} MB per slot, compression {_f(s['compression_ratio'], 2)}× |",
              f"| projected | {_f(s['gb_per_day_projected'], 2)} GB/day, {_f(s['tb_per_year_projected'], 2)} TB/year |"]
    rd = r.get("reads") or {}
    if rd:
        L += ["", f"| read (`{rd['group']}/{rd['channel']}`, {rd['slots']} slots, map {rd['map_shape'][1]} × {rd['map_shape'][0]}) | cube (1 slot per chunk) |"
              + (" rechunked copy |" if "rechunked" in rd else ""),
              "|---|---|" + ("---|" if "rechunked" in rd else "")]
        for k, lab in [("map_s", "one map"), ("pixel_series_s", "one pixel, all times"), ("box_series_s", "32×32 box, all times")]:
            row = f"| {lab} | {1000 * rd['cube'][k]:,.1f} ms |"
            if "rechunked" in rd:
                row += f" {1000 * rd['rechunked'][k]:,.1f} ms |"
            L.append(row)
    w = d.get("watch_status")
    if w:
        L += ["", f"Watcher: last pass {w['time'][:16]} UTC, lag {w.get('lag_minutes')} min, {w.get('missing_in_window')} slots missing in its window."]
    return "\n".join(L) + "\n"
