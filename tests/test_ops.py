"""Operations: watch passes with a fake clock, lock, status, info, validate/repair."""

from datetime import timedelta

import numpy as np
import pytest

from conftest import BBOX, T0
from fcicube import LocalSource, create_cube, testing
from fcicube.cube import Cube
from fcicube.ops import info, validate
from fcicube.pipeline import ingest_product
from fcicube.watch import WatchConfig, run_once, watch


@pytest.fixture
def setup(tmp_path, raw):
    c = create_cube(str(tmp_path / "w.zarr"), bbox=BBOX, channels=["ir_105", "vis_06"], start="2026-06-20T08:00Z")
    return c, LocalSource([raw])


def test_watch_passes(setup):
    cube, src = setup
    wc = WatchConfig(latency_minutes=20, backfill_hours=3, max_per_run=2)
    # 10:25 -> only 10:00 is old enough
    st = run_once(cube, src, wc, now=T0 + timedelta(minutes=25))
    assert [i["slot"] for i in st["ingested"]] == [12] and st["lag_minutes"] == 25.0
    # 11:00: 10:10..10:30 now due; max 2 per pass, newest first
    st = run_once(cube, src, wc, now=T0 + timedelta(minutes=60))
    assert [i["slot"] for i in st["ingested"]] == [15, 14] and st["skipped"] == 1
    st = run_once(cube, src, wc, now=T0 + timedelta(minutes=61))
    assert [i["slot"] for i in st["ingested"]] == [13] and st["skipped"] == 3 and st["failed"] == []
    # the window 08:01..10:41 holds the 16 slots 08:10..10:40; 4 present (no products for the others)
    assert st["missing_in_window"] == 12
    assert cube.get_json("_fcicube/status.json")["latest_slot"] == 15
    st = run_once(cube, src, wc, now=T0 + timedelta(minutes=62))
    assert st["ingested"] == [] and st["skipped"] == 4


def test_lock(setup):
    cube, src = setup
    assert cube.lock("a", ttl_s=60)
    assert not cube.lock("b", ttl_s=60)
    with pytest.raises(RuntimeError, match="lock"):
        watch(Cube.open(cube.url, mode="r+"), src, WatchConfig(), once=True, owner="b")
    assert cube.lock("b", ttl_s=60, force=True)
    cube.unlock("b")
    assert cube.lock("c", ttl_s=0)              # an expired lease can be taken
    assert cube.lock("d", ttl_s=60)
    cube.unlock("d")
    watch(cube, src, WatchConfig(latency_minutes=0, backfill_hours=24 * 365), once=True, owner="e")   # real clock: ingests what is there
    assert cube.available().sum() == 4
    assert not cube.fs.exists(f"{cube.path}/_fcicube/lock.json")


def test_info_and_validate(setup):
    cube, src = setup
    for p in src.search(T0, T0 + timedelta(hours=1))[:3:2]:       # 10:00 and 10:20 -> one gap
        ingest_product(cube, p)
    d = info(cube)
    assert d["available"] == 2 and d["first"].startswith("2026-06-20T10:00") and d["last"].startswith("2026-06-20T10:20")
    assert d["gaps"] == 1 and d["largest_gaps"] == [{"from": "2026-06-20T10:10:00+00:00", "slots": 1, "duration": "0:10:00"}]
    assert d["completeness"] == pytest.approx(2 / 3, abs=1e-3)
    assert d["stored_bytes"] > 0 and d["compression_ratio"] > 0 and d["ingest"]["records"] == 2
    assert d["groups"]["2km"]["shards"] and d["groups"]["1km"]["shape"][0] == d["slots"]
    assert validate(cube, deep=True)["ok"]
    # break it: a record without its flag (crash between record and commit) and an emptied slot
    cube.write_record(30, {"slot": 30})
    arr = cube.root["2km"]["ir_105"]
    arr[14] = np.full(arr.shape[1:], 65535, "uint16")
    r = validate(cube, deep=True)
    assert not r["ok"] and {p["slot"] for p in r["problems"]} == {14, 30}
    r = validate(cube, deep=True, repair=True)
    assert r["repaired"]
    assert validate(cube, deep=True)["ok"] and cube.available()[14] == 0 and 14 not in cube.records()
    # a repaired slot is re-ingested by the next pass
    rr = ingest_product(cube, src.search(T0, T0 + timedelta(hours=1))[2])
    assert rr.status == "ingested", rr
    r = validate(cube, deep=True)
    assert cube.available()[14] == 1 and r["ok"], r


def test_failed_record_write_leaves_slot_uncommitted(setup, monkeypatch):
    cube, src = setup

    def boom(*a, **k):
        raise OSError("storage unavailable")

    monkeypatch.setattr(cube, "write_record", boom)
    r = ingest_product(cube, src.search(T0, T0)[0])
    assert r.status == "failed" and "storage unavailable" in r.message
    assert cube.available()[12] == 0
    monkeypatch.undo()
    assert ingest_product(cube, src.search(T0, T0)[0]).status == "ingested"


def test_fake_datastore_fetch_counts(tmp_path):
    z = testing.make_product(tmp_path / "raw", T0, factor=16, nchunks=20, channels=["ir_105"])
    src = testing.FakeDataStore([z])
    c = create_cube(str(tmp_path / "f.zarr"), bbox=(20, 35, 28, 42), channels=["ir_105"], start="2026-06-20T00:00Z")  # Greece
    r = ingest_product(c, src.search(T0, T0)[0])
    # 7 degrees of latitude: 3 of the 20 chunks hold the rows, nothing else is downloaded but the margin
    assert r.status == "ingested" and r.chunks_used <= 3 and len(src.fetched) <= 4
