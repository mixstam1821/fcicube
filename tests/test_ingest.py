from datetime import timedelta

import numpy as np
import pytest

from conftest import BBOX, CHANS, FACTOR, NCHUNKS, T0, reference_window
from fcicube import LocalSource, add_lonlat, brightness_temperature, create_cube, ingest, open_cube, reflectance, sel_lonlat, testing
from fcicube.cube import Cube
from fcicube.pipeline import ingest_product


@pytest.fixture
def cube(tmp_path):
    return create_cube(str(tmp_path / "c.zarr"), bbox=BBOX, channels=CHANS, start="2026-06-20T00:00Z", chunk=64, shard=128)


def test_ingest_values_and_layout(cube, raw):
    src = testing.FakeDataStore(sorted(raw.glob("*.zip")))
    res = ingest(cube, src, T0, T0 + timedelta(minutes=35))
    assert [r.status for r in res] == ["ingested"] * 4 and [r.slot for r in res] == [60, 61, 62, 63]
    # only the chunk files covering Europe were fetched
    assert all(r.chunks_total == NCHUNKS and 0 < r.chunks_used < NCHUNKS / 2 for r in res)
    assert len(src.fetched) < 4 * NCHUNKS / 2
    ds = open_cube(cube.url)
    assert set(ds) == {"1km", "2km"}
    d2 = ds["2km"]
    assert d2.sizes["time"] == 64 and list(d2.available.values[60:]) == [1, 1, 1, 1] and d2.available.values[:60].sum() == 0
    assert np.all(np.diff(d2.y) < 0) and np.all(np.diff(d2.x) > 0)              # north-up, west -> east
    assert str(d2.time.values[61])[:16] == "2026-06-20T10:10"
    # every pixel equals the radiance assembled independently from the files
    zips = sorted(raw.glob("*.zip"))
    for g, ch in [("2km", "ir_105"), ("2km", "wv_63"), ("1km", "vis_06"), ("1km", "nir_16")]:
        dd = ds[g]
        ref = reference_window(zips[1], ch, dd.x.values, dd.y.values)
        got = dd[ch].isel(time=61).values
        assert np.array_equal(np.isnan(got), np.isnan(ref)) and np.allclose(got, ref, rtol=0, atol=1e-9, equal_nan=True), ch
    # the area really covers the box
    ll = add_lonlat(d2)
    assert float(ll.lon.min()) <= BBOX[0] + 0.5 and float(ll.lon.max()) >= BBOX[2] - 0.5
    assert float(ll.lat.min()) <= BBOX[1] + 0.5 and float(ll.lat.max()) >= BBOX[3] - 0.5
    # chunking and sharding as configured
    arr = cube.root["2km"]["ir_105"]
    assert arr.chunks == (1, 64, 64) and arr.shards[0] == 1


def test_physical_quantities(cube, raw):
    ingest(cube, LocalSource([raw]), T0, T0)
    ds = open_cube(cube.url)
    bt = brightness_temperature(ds["2km"].isel(time=60), "ir_105")
    assert 200 < float(bt.min()) and float(bt.max()) < 330 and bt.attrs["units"] == "K"
    # BT -> radiance with the generator's inverse formula gives back the stored radiance
    rad = ds["2km"].ir_105.isel(time=60)
    back = testing.bt_to_rad(bt.values, "ir_105")
    ok = np.isfinite(back)
    assert np.allclose(back[ok], rad.values[ok], rtol=1e-6)
    rf = reflectance(ds["1km"].isel(time=60), "vis_06")
    esd = float(ds["1km"].earth_sun_distance.isel(time=60))
    assert 1.01 < esd < 1.02
    expect = 100 * np.pi * ds["1km"].vis_06.isel(time=60) * esd**2 / testing.SOLAR["vis_06"]
    assert np.allclose(rf.values, expect.values, equal_nan=True) and float(rf.max()) < 100
    with pytest.raises(ValueError):
        reflectance(ds["2km"], "ir_105")
    p = sel_lonlat(ds["2km"].isel(time=60), 10.0, 45.0)
    assert abs(float(p.x) - float(cube.geos().lonlat_to_scan(10.0, 45.0)[0])) < 1e-3


def test_idempotent_out_of_order_and_gaps(cube, raw):
    src = LocalSource([raw])
    ps = src.search(T0, T0 + timedelta(hours=1))
    r3 = ingest_product(cube, ps[3])                       # the last one first
    r1 = ingest_product(cube, ps[1])
    assert (r3.status, r1.status) == ("ingested", "ingested")
    av = cube.available()
    assert list(np.flatnonzero(av)) == [61, 63]
    again = ingest_product(cube, ps[1])
    assert again.status == "skipped"
    ds = open_cube(cube.url)["2km"]
    before = ds.ir_105.isel(time=61).values
    assert ingest_product(cube, ps[1], overwrite=True).status == "ingested"
    after = open_cube(cube.url)["2km"].ir_105.isel(time=61).values
    assert np.array_equal(before, after, equal_nan=True)
    # missing slots read as NaN and take no storage
    assert np.isnan(ds.ir_105.isel(time=62).values).all()
    files = cube.fs.find(f"{cube.path}/2km/ir_105")
    assert not any("/c/62/" in f for f in files) and any("/c/61/" in f for f in files)
    assert sorted(cube.records()) == [61, 63]


def test_north_first_chunks_and_repacking(tmp_path):
    d = tmp_path / "raw"
    a = testing.make_product(d, T0, factor=FACTOR, nchunks=NCHUNKS, channels=["ir_105"], north_first=True)
    b = testing.make_product(d, T0 + timedelta(minutes=10), factor=FACTOR, nchunks=NCHUNKS, channels=["ir_105"], scale_factor=1.37)
    cube = create_cube(str(tmp_path / "c.zarr"), bbox=BBOX, channels=["ir_105"], start="2026-06-20T00:00Z", chunk=64, shard=128)
    src = testing.FakeDataStore([a, b])
    r = ingest(cube, src, T0, T0 + timedelta(minutes=10))
    assert [x.status for x in r] == ["ingested", "ingested"], [x.message for x in r]
    # the planner assumed south-first, the files said otherwise: it fetched the right chunks in a second pass
    assert r[0].chunks_used < NCHUNKS / 2
    ds = open_cube(cube.url)["2km"]
    ref = reference_window(a, "ir_105", ds.x.values, ds.y.values)
    assert np.allclose(ds.ir_105.isel(time=60).values, ref, equal_nan=True, atol=1e-9)
    # product b packs radiances differently: re-packed into the cube's packing, within half a count
    assert r[1].warnings and "re-packed" in r[1].warnings[0]
    ref_b = reference_window(b, "ir_105", ds.x.values, ds.y.values)
    step = cube.root["2km"]["ir_105"].attrs["scale_factor"]
    got = ds.ir_105.isel(time=61).values
    assert np.nanmax(np.abs(got - ref_b)) <= step / 2 + 1e-9


def test_parallel_products(tmp_path, raw):
    cube = create_cube(str(tmp_path / "p.zarr"), bbox=BBOX, channels=CHANS, start="2026-06-20T00:00Z")
    res = ingest(cube, LocalSource([raw]), T0, T0 + timedelta(hours=1), parallel_products=3)
    assert sorted(r.slot for r in res if r.status == "ingested") == [60, 61, 62, 63]
    seq = create_cube(str(tmp_path / "s.zarr"), bbox=BBOX, channels=CHANS, start="2026-06-20T00:00Z")
    ingest(seq, LocalSource([raw]), T0, T0 + timedelta(hours=1))
    a, b = open_cube(cube.url)["2km"], open_cube(seq.url)["2km"]
    assert np.array_equal(a.ir_38.values, b.ir_38.values, equal_nan=True)


def test_errors(tmp_path, raw):
    with pytest.raises(ValueError):
        create_cube(str(tmp_path / "x.zarr"), bbox=(10, 50, 0, 40))
    c = create_cube(str(tmp_path / "y.zarr"), bbox=BBOX, channels=["ir_105"], start="2026-07-01")
    r = ingest(c, LocalSource([raw]), T0, T0)                       # before the cube start
    assert r[0].status == "failed" and "before the cube start" in r[0].message
    with pytest.raises(FileExistsError):
        create_cube(str(tmp_path / "y.zarr"), bbox=BBOX)
    with pytest.raises(ValueError):
        Cube.open(str(tmp_path / "y.zarr")).config.slot_of(T0 + timedelta(minutes=5))


def test_solar_zenith(cube, raw):
    from fcicube import solar_zenith

    ingest(cube, LocalSource([raw]), T0, T0)
    ds = open_cube(cube.url)["2km"].isel(time=60)
    sza = solar_zenith(ds, T0)
    p = sel_lonlat(sza.to_dataset(name="sza"), 23.73, 37.98).sza
    # 20 June 10:00 UTC: sun near 23.4N, 29.5E -> Athens ~15 deg from the zenith
    dec, h = np.radians(23.43), np.radians((23.73 - 29.5))
    lat = np.radians(37.98)
    expect = np.degrees(np.arccos(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h)))
    assert abs(float(p) - expect) < 1.0
    assert float(sza.max()) < 90                     # the whole of Europe is in daylight at 10 UTC in June
