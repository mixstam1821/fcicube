"""Ingest: product -> only the chunk files covering the area -> one slot of the cube."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .cube import FILL, Cube
from .grid import DiscGrid, chunks_for_scan
from .reader import ChunkFile, ChunkName
from .sources import Product

log = logging.getLogger("fcicube")


@dataclass
class IngestResult:
    product: str
    slot: int
    time: datetime
    status: str  # "ingested", "skipped" (already there), "failed"
    seconds: float = 0.0
    chunks_total: int = 0
    chunks_used: int = 0
    bytes_downloaded: int = 0
    message: str = ""
    warnings: list = field(default_factory=list)


def _body_chunks(product: Product) -> dict[int, str]:
    out = {}
    for e in product.entries():
        n = ChunkName.parse(e)
        if n and n.kind == "BODY":
            out[n.chunk] = e
    return out


def ingest_product(cube: Cube, product: Product, workers: int = 8, cache_dir: str | Path | None = None,
                   keep_files: bool = False, overwrite: bool = False) -> IngestResult:
    """Ingests one product (repeat cycle) into its slot. Downloads only the chunk files the area needs."""
    t_start = time.time()
    cfg = cube.config
    try:
        slot = cfg.slot_of(product.start)
    except ValueError as e:
        return IngestResult(product=product.id, slot=-1, time=product.start, status="failed", message=str(e))
    res = IngestResult(product=product.id, slot=slot, time=cfg.time_of(slot), status="ingested")
    if cube.has_slot(slot) and not overwrite:
        res.status, res.message = "skipped", "already ingested"
        return res

    body = _body_chunks(product)
    res.chunks_total = len(body)
    if not body:
        res.status, res.message = "failed", "no BODY chunk files in the product"
        return res

    tmp = Path(tempfile.mkdtemp(prefix="fcicube-", dir=cache_dir))
    files: dict[int, ChunkFile] = {}
    try:
        def fetch(numbers):
            todo = [k for k in numbers if k in body and k not in files]
            with ThreadPoolExecutor(max(1, workers)) as ex:
                for k, path in zip(todo, ex.map(lambda k: product.fetch(body[k], tmp), todo)):
                    files[k] = ChunkFile(path, flip_x=cfg.flip_x)
                    res.bytes_downloaded += Path(path).stat().st_size if Path(path).parent == tmp else 0

        # 1. plan from the nominal geometry, fetch
        geos = cube.geos()
        scan = geos.scan_window(cfg.bbox)
        if scan is None:
            raise ValueError(f"bbox {cfg.bbox} is not visible from the satellite")
        fetch(chunks_for_scan(scan[1], scan[3], len(body)))

        # 2. per group: grid + window (first ingest: from the files), then fetch whatever rows are missing
        for gname in cfg.groups():
            chans = cfg.channels_of(gname)
            if not cube.initialized(gname):
                ref = next((f for f in files.values() if f.channel(chans[0]) is not None), None)
                if ref is None:
                    raise ValueError(f"{chans[0]} not in the chunk files")
                geos = ref.projection()
                cc = ref.channel(chans[0])
                grid = DiscGrid.from_chunk(cc.x, cc.y, cc.row0, nrows_total=cc.ncols)
                scan = geos.scan_window(cfg.bbox)
                window = grid.window(scan)
                meta = {}
                for ch in chans:
                    m = ref.channel(ch)
                    if m is None:
                        raise ValueError(f"{ch} not in {ref.path.name}")
                    meta[ch] = {"scale": m.scale, "offset": m.offset, "valid_range": m.valid_range, "coeffs": m.coeffs}
                cube.init_group(gname, window, geos, meta)
                log.info("initialised group %s: %d x %d pixels", gname, *window.shape[::-1])
            window = cube.window(gname)
            for attempt in range(4):
                missing = _missing_rows(files, chans[0], window)
                if not missing:
                    break
                fetch(_chunks_for_missing(files, chans[0], missing, len(body), attempt))
            else:
                raise ValueError(f"{gname}: rows {missing[0]}..{missing[-1]} of the area not in any chunk file")

        # 3. assemble every channel, write, commit
        cube.ensure_slots(slot + 1)
        used = set()
        for gname in cfg.groups():
            window = cube.window(gname)
            for ch in cfg.channels_of(gname):
                block, u, warn = _assemble(files, ch, window, cube, gname)
                used |= u
                res.warnings += warn
                cube.write_channel(gname, slot, ch, window.orient(block))
        esd = next(iter(files.values())).earth_sun_distance()
        names = [ChunkName.parse(f.path.name) for f in files.values()]
        scan_start = min(n.start for n in names)
        scan_end = max(n.end for n in names)
        res.chunks_used = len(used)
        res.seconds = time.time() - t_start
        # the record goes first, the `available` flags last: a crash anywhere before leaves the slot
        # uncommitted, and the next run simply redoes it
        cube.write_record(slot, {
            "slot": slot, "time": res.time.isoformat(), "product": product.id, "ingested": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "chunks_total": res.chunks_total, "chunks_downloaded": len(files), "chunks_used": res.chunks_used,
            "bytes_downloaded": res.bytes_downloaded, "seconds": round(res.seconds, 2), "earth_sun_distance": esd,
            "scan_start": scan_start.isoformat(), "scan_end": scan_end.isoformat(), "warnings": res.warnings, "fcicube": __version__,
        })
        for gname in cfg.groups():
            cube.commit_slot(gname, slot, esd, scan_start, scan_end)
        return res
    except Exception as e:
        res.status, res.message, res.seconds = "failed", f"{type(e).__name__}: {e}", time.time() - t_start
        log.exception("ingest of %s failed", product.id)
        return res
    finally:
        for f in files.values():
            f.close()
        if not keep_files:
            shutil.rmtree(tmp, ignore_errors=True)


def _missing_rows(files: dict, ch: str, window) -> list[int]:
    have = np.zeros(window.r1 - window.r0, bool)
    for f in files.values():
        m = f.channel(ch)
        if m is None:
            continue
        a, b = max(m.row0, window.r0), min(m.row0 + m.nrows, window.r1)
        if b > a:
            have[a - window.r0:b - window.r0] = True
    return list(np.flatnonzero(~have) + window.r0)


def _chunks_for_missing(files: dict, ch: str, rows: list[int], nchunks: int, attempt: int) -> list[int]:
    """Chunk numbers holding the missing rows, from the exact row ranges of the chunks we have.
    With two or more chunks the numbering direction is known; with one, try south-first, then
    north-first on the next attempt."""
    pts = sorted((k, f.channel(ch).row0, f.channel(ch).nrows) for k, f in files.items() if f.channel(ch) is not None)
    k_ref, r_ref, n = pts[0]
    if len(pts) >= 2 and pts[-1][0] != k_ref:
        per = (pts[-1][1] - r_ref) / (pts[-1][0] - k_ref)
    else:
        per = n if attempt % 2 == 0 else -n
    step = max(1, int(abs(per)) // 2)
    ks = set()
    for r in list(range(min(rows), max(rows) + 1, step)) + [max(rows)]:
        k = k_ref + int(np.floor((r - r_ref) / per))
        ks |= {k - 1, k, k + 1}
    return sorted(k for k in ks if 1 <= k <= nchunks)


def _assemble(files: dict, ch: str, window, cube: Cube, group: str):
    """The window of a channel in global row/column order, as the cube's packed values."""
    h, w = window.shape
    block = np.full((h, w), FILL, dtype=np.uint16)
    arr_attrs = dict(cube.root[group][ch].attrs)
    scale, offset = arr_attrs["scale_factor"], arr_attrs["add_offset"]
    used, warn = set(), []
    for k, f in files.items():
        m = f.channel(ch)
        if m is None:
            continue
        a, b = max(m.row0, window.r0), min(m.row0 + m.nrows, window.r1)
        if b <= a:
            continue
        used.add(k)
        raw = f.read_counts(ch, slice(a - m.row0, b - m.row0), slice(window.c0, window.c1))
        bad = raw == m.fill
        if m.valid_range:
            bad |= (raw < m.valid_range[0]) | (raw > m.valid_range[1])
        if not (np.isclose(m.scale, scale, rtol=1e-12, atol=0) and np.isclose(m.offset, offset, rtol=1e-12, atol=1e-12)):
            # calibration of this product differs from the cube's packing: re-pack exactly enough
            rad = raw.astype(np.float64) * m.scale + m.offset
            raw = np.clip(np.round((rad - offset) / scale), 0, FILL - 1).astype(np.uint16)
            msg = f"{ch}: scale/offset {m.scale}/{m.offset} re-packed to the cube's {scale}/{offset}"
            if msg not in warn:
                warn.append(msg)
        block[a - window.r0:b - window.r0] = np.where(bad, FILL, raw)
    if not used:
        raise ValueError(f"{ch}: no chunk file covers the area")
    return block, used, warn


def ingest(cube: Cube, source, start: datetime, end: datetime, workers: int = 8, parallel_products: int = 1,
           overwrite: bool = False, cache_dir=None, progress=None) -> list[IngestResult]:
    """Ingests every product of the source between start and end (sensing start times)."""
    products = source.search(start, end)
    results = []

    def one(p):
        r = ingest_product(cube, p, workers=workers, overwrite=overwrite, cache_dir=cache_dir)
        if progress:
            progress(r)
        return r

    if parallel_products > 1:
        # grids must exist before parallel writers: ingest the first product alone
        if products and not all(cube.initialized(g) for g in cube.config.groups()):
            results.append(one(products[0]))
            products = products[1:]
        with ThreadPoolExecutor(parallel_products) as ex:
            results += list(ex.map(one, products))
    else:
        results += [one(p) for p in products]
    return results


__all__ = ["IngestResult", "ingest", "ingest_product"]
