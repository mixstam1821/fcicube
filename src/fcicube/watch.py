"""Scheduled ingest: keep a cube up to date, near real time, and fill gaps.

Each run: the slots between ``now - backfill`` and ``now - latency`` that are not in the cube are
looked up in the source and ingested (at most ``max_per_run``, newest first). A status record
(``_fcicube/status.json``) tells monitoring how far behind the cube is. Runs forever with an
interval (a container service), or once (``--once``: for cron, systemd timers, Kubernetes CronJobs).
"""

from __future__ import annotations

import logging
import math
import os
import signal
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .cube import Cube
from .pipeline import ingest_product

log = logging.getLogger("fcicube")


@dataclass
class WatchConfig:
    interval_minutes: float = 10
    latency_minutes: float = 20
    backfill_hours: float = 6
    max_per_run: int = 12
    workers: int = 8


def run_once(cube: Cube, source, wc: WatchConfig, now: datetime | None = None) -> dict:
    """One scheduling pass; returns the status record it wrote."""
    now = now or datetime.now(timezone.utc)
    cfg = cube.config
    t_lo = max(cfg.t0, now - timedelta(hours=wc.backfill_hours))
    t_hi = now - timedelta(minutes=wc.latency_minutes)
    status = {"time": now.isoformat(timespec="seconds"), "host": socket.gethostname(), "window": [t_lo.isoformat(), t_hi.isoformat()],
              "ingested": [], "failed": [], "skipped": 0}
    if t_hi > t_lo:
        avail = cube.available()
        products = source.search(t_lo, t_hi)
        todo = []
        for p in products:
            try:
                s = cfg.slot_of(p.start)
            except ValueError:
                continue
            if s < len(avail) and avail[s]:
                status["skipped"] += 1
            else:
                todo.append(p)
        todo = sorted(todo, key=lambda p: p.start, reverse=True)[: wc.max_per_run]
        for p in todo:
            r = ingest_product(cube, p, workers=wc.workers)
            (status["ingested"] if r.status == "ingested" else status["failed"]).append(
                {"slot": r.slot, "time": r.time.isoformat(), "product": r.product, "seconds": round(r.seconds, 1), "message": r.message})
            log.info("%s slot %d %s (%s) %.1fs %s", r.status, r.slot, r.time.isoformat(), r.product, r.seconds, r.message)
    avail = cube.available()
    last = int(avail.nonzero()[0][-1]) if avail.any() else None
    status["latest_slot"] = last
    status["latest_time"] = cfg.time_of(last).isoformat() if last is not None else None
    status["lag_minutes"] = round((now - cfg.time_of(last)).total_seconds() / 60, 1) if last is not None else None
    lo = max(0, math.ceil((t_lo - cfg.t0) / cfg.cycle))
    hi = math.floor((t_hi - cfg.t0) / cfg.cycle) + 1
    status["missing_in_window"] = max(0, hi - lo) - int(avail[lo:min(hi, len(avail))].sum()) if hi > lo else 0
    cube.put_json("_fcicube/status.json", status)
    return status


def watch(cube: Cube, source, wc: WatchConfig, once: bool = False, owner: str | None = None, force_lock: bool = False) -> None:
    owner = owner or f"{socket.gethostname()}:{os.getpid()}"
    if not cube.lock(owner, ttl_s=int(wc.interval_minutes * 60 * 3 + 600), force=force_lock):
        raise RuntimeError(f"another writer holds the lock of {cube.url} (see _fcicube/lock.json; --force-lock to take it)")
    stop = {"now": False}

    def handler(signum, frame):
        log.info("signal %s: stopping after this pass", signum)
        stop["now"] = True

    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, handler)
        except ValueError:  # not in the main thread
            pass
    try:
        while True:
            t = time.time()
            try:
                st = run_once(cube, source, wc)
                log.info("pass: %d ingested, %d failed, lag %s min, %d missing in window",
                         len(st["ingested"]), len(st["failed"]), st["lag_minutes"], st["missing_in_window"])
            except Exception:
                log.exception("pass failed; retrying at the next interval")
            if once or stop["now"]:
                break
            cube.lock(owner, ttl_s=int(wc.interval_minutes * 60 * 3 + 600))
            while not stop["now"] and time.time() - t < wc.interval_minutes * 60:
                time.sleep(1)
            if stop["now"]:
                break
    finally:
        cube.unlock(owner)
