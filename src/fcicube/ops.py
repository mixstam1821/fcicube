"""Operations: what is in a cube (info), is it consistent (validate)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np

from .cube import FILL, Cube


def _gaps(avail: np.ndarray):
    """Runs of missing slots between the first and last available one: [(first, length), ...]."""
    idx = np.flatnonzero(avail)
    if idx.size == 0:
        return []
    a = avail[idx[0]: idx[-1] + 1]
    out, run = [], None
    for k, v in enumerate(a):
        if not v and run is None:
            run = k
        elif v and run is not None:
            out.append((int(idx[0] + run), k - run))
            run = None
    return out


def info(cube: Cube) -> dict:
    cfg = cube.config
    avail = cube.available()
    idx = np.flatnonzero(avail)
    d = {"store": cube.url, "bbox": cfg.bbox, "channels": cfg.channels, "cycle_minutes": cfg.cycle_minutes, "start": cfg.start,
         "slots": int(len(avail)), "available": int(idx.size), "groups": {}}
    if idx.size:
        d["first"] = cfg.time_of(int(idx[0])).isoformat()
        d["last"] = cfg.time_of(int(idx[-1])).isoformat()
        span = idx[-1] - idx[0] + 1
        d["completeness"] = round(float(idx.size / span), 4)
        gaps = sorted(_gaps(avail), key=lambda g: -g[1])
        d["gaps"] = len(gaps)
        d["largest_gaps"] = [{"from": cfg.time_of(s).isoformat(), "slots": n, "duration": str(timedelta(minutes=n * cfg.cycle_minutes))} for s, n in gaps[:5]]
    raw = 0
    for g in cfg.groups():
        if not cube.initialized(g):
            continue
        grp = cube.root[g]
        h, w = grp["y"].shape[0], grp["x"].shape[0]
        arr = grp[cfg.channels_of(g)[0]]
        d["groups"][g] = {"shape": [int(len(avail)), h, w], "chunks": list(arr.chunks), "shards": list(arr.shards) if arr.shards else None,
                          "channels": cfg.channels_of(g)}
        raw += idx.size * h * w * 2 * len(cfg.channels_of(g))
    try:
        stored = cube.fs.du(cube.path)
        d["stored_bytes"] = int(stored)
        d["raw_bytes"] = int(raw)
        d["compression_ratio"] = round(raw / stored, 2) if stored else None
        d["bytes_per_slot"] = int(stored / idx.size) if idx.size else None
    except Exception:
        pass
    recs = cube.records()
    if recs:
        dl = [r.get("bytes_downloaded", 0) for r in recs.values()]
        sec = [r.get("seconds", 0) for r in recs.values()]
        used = [r.get("chunks_used", 0) for r in recs.values()]
        tot = [r.get("chunks_total", 0) for r in recs.values()]
        d["ingest"] = {"records": len(recs), "mean_seconds": round(float(np.mean(sec)), 2), "mean_bytes_downloaded": int(np.mean(dl)),
                       "chunks_used_of_total": f"{np.mean(used):.1f} / {np.mean(tot):.1f}"}
    try:
        d["watch_status"] = cube.get_json("_fcicube/status.json")
    except FileNotFoundError:
        pass
    return d


def validate(cube: Cube, deep: bool = False, repair: bool = False) -> dict:
    """Checks that available flags, manifest records and data agree. ``deep`` also reads every
    available slot and checks it is not entirely empty. ``repair`` clears the flag of bad slots
    (so the next ingest or watch pass re-ingests them)."""
    cfg = cube.config
    avail = cube.available()
    recs = cube.records()
    problems = []
    for s in np.flatnonzero(avail):
        if int(s) not in recs:
            problems.append({"slot": int(s), "problem": "available but no manifest record"})
    for s in recs:
        if s >= len(avail) or not avail[s]:
            problems.append({"slot": s, "problem": "manifest record but not available (interrupted ingest?)"})
    if deep:
        for g in cfg.groups():
            if not cube.initialized(g):
                continue
            for ch in cfg.channels_of(g):
                arr = cube.root[g][ch]
                for s in np.flatnonzero(avail):
                    if np.all(arr[int(s)] == FILL):
                        problems.append({"slot": int(s), "problem": f"{g}/{ch} is empty"})
    if repair:
        bad = sorted({p["slot"] for p in problems})
        for g in cfg.groups():
            if cube.initialized(g):
                for s in bad:
                    if s < len(avail):
                        cube.root[g]["available"][s] = 0
        for s in bad:
            try:
                cube.fs.rm(f"{cube.path}/{cube.MANIFEST}/{s:08d}.json")
            except FileNotFoundError:
                pass
    return {"ok": not problems, "checked_slots": int(avail.sum()), "problems": problems, "repaired": repair and bool(problems)}
