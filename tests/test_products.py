"""Exports: COG (native and reprojected), STAC, rechunk."""

import json
from datetime import timedelta

import numpy as np
import pytest
import xarray as xr

from conftest import BBOX, CHANS, T0
from fcicube import LocalSource, create_cube, ingest
from fcicube.calibrate import brightness_temperature
from fcicube.export import export_cog, rechunk
from fcicube.stac import write_catalog

rasterio = pytest.importorskip("rasterio")


@pytest.fixture(scope="module")
def cube(tmp_path_factory, raw):
    d = tmp_path_factory.mktemp("prod")
    c = create_cube(str(d / "c.zarr"), bbox=BBOX, channels=CHANS, start="2026-06-20T09:00Z", chunk=64, shard=128)
    ingest(c, LocalSource([raw]), T0, T0 + timedelta(minutes=30))
    return c


def test_cog_native_georeferencing(cube, tmp_path):
    out = export_cog(cube, "ir_105", T0 + timedelta(minutes=10), tmp_path / "a.tif")
    ds = cube.dataset("2km")
    bt = brightness_temperature(ds.isel(time=7), "ir_105").values
    g = cube.geos()
    with rasterio.open(out) as f:
        assert f.driver == "GTiff" and f.profile["tiled"] and f.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert f.tags()["channel"] == "ir_105" and f.tags()["time"].startswith("2026-06-20T10:10")
        a = f.read(1)
        assert np.allclose(a, bt, equal_nan=True, atol=1e-3)
        # pixel centres -> projected metres -> lon/lat must equal the cube's own scan angles
        for r, c in [(0, 0), (10, 40), (a.shape[0] - 1, a.shape[1] - 1)]:
            xm, ym = f.xy(r, c)
            assert abs(xm / g.h - float(ds.x[c])) < 1e-9 and abs(ym / g.h - float(ds.y[r])) < 1e-9
        from pyproj import Transformer

        t = Transformer.from_crs(f.crs, "EPSG:4326", always_xy=True)
        lon, lat = t.transform(*f.xy(20, 60))
        lo2, la2 = g.scan_to_lonlat(float(ds.x[60]), float(ds.y[20]))
        assert abs(lon - lo2) < 1e-6 and abs(lat - la2) < 1e-6


def test_cog_reprojected(cube, tmp_path):
    out = export_cog(cube, "ir_105", T0 + timedelta(minutes=10), tmp_path / "b.tif", reproject="EPSG:4326", resolution=0.25)
    with rasterio.open(out) as f:
        assert f.crs.to_epsg() == 4326 and abs(f.res[0] - 0.25) < 1e-9
        b = f.bounds
        assert b.left <= BBOX[0] + 1 and b.right >= BBOX[2] - 1 and b.bottom <= BBOX[1] + 1 and b.top >= BBOX[3] - 1
        a = f.read(1)
        r, c = f.index(10.0, 45.0)
        v = a[r, c]
    from fcicube.calibrate import sel_lonlat

    ref = float(brightness_temperature(sel_lonlat(cube.dataset("2km").isel(time=7), 10.0, 45.0), "ir_105"))
    assert abs(v - ref) < 3.0                       # bilinear at 0.25° vs nearest native pixel
    with pytest.raises(ValueError):
        export_cog(cube, "ir_105", T0 + timedelta(hours=3), tmp_path / "c.tif")   # slot not ingested


def test_stac(cube, tmp_path):
    cog = export_cog(cube, "vis_06", T0, tmp_path / "v.tif", reproject="EPSG:4326")
    p = write_catalog(cube, tmp_path / "stac", cogs=[cog], zarr_href="s3://bucket/europe.zarr")
    col = json.loads(p.read_text())
    assert col["type"] == "Collection" and col["assets"]["zarr"]["href"] == "s3://bucket/europe.zarr"
    assert col["extent"]["temporal"]["interval"][0][0].startswith("2026-06-20T10:00")
    assert {"2km/ir_105", "1km/vis_06"} <= set(col["cube:variables"])
    items = [l for l in col["links"] if l["rel"] == "item"]
    it = json.loads((tmp_path / "stac" / items[0]["href"][2:]).read_text())
    assert it["properties"]["datetime"].startswith("2026-06-20T10:00") and it["properties"]["proj:code"] == "EPSG:4326"
    w, s, e, n = it["bbox"]
    assert w < 0 < e and s < 45 < n
    try:  # validate with pystac when present
        import pystac

        pystac.Collection.from_dict(col)
        pystac.Item.from_dict(it)
    except ImportError:
        pass


def test_rechunk(cube, tmp_path):
    out = rechunk(cube, str(tmp_path / "ts.zarr"), time_chunk=24, space_chunk=32, start=T0 - timedelta(minutes=50), end=T0 + timedelta(hours=1))
    a = cube.dataset("2km").sel(time=slice("2026-06-20T09:10", "2026-06-20T11:00"))   # the cube ends at 10:30
    b = xr.open_zarr(out, group="2km", consolidated=None)
    assert b.sizes["time"] == a.sizes["time"] == 9
    assert np.array_equal(a.time.values, b.time.values)
    assert np.array_equal(a.ir_105.values, b.ir_105.values, equal_nan=True)
    assert np.array_equal(a.available.values, b.available.values)
    import zarr

    assert zarr.open_group(out, mode="r")["2km"]["ir_105"].chunks == (9, 32, 32)
    with pytest.raises(ValueError):
        rechunk(cube, str(tmp_path / "x.zarr"), start=T0 + timedelta(hours=1), end=T0)


def test_report(cube, tmp_path):
    from fcicube.report import markdown, report

    ts = rechunk(cube, str(tmp_path / "r.zarr"), time_chunk=24, start=T0)
    r = report(cube, timeseries_store=ts)
    i = r["ingest"]
    assert i["slots"] == 4 and i["chunks_downloaded_mean"] < i["chunks_total_mean"] / 2
    assert 50 < i["download_saving_pct"] < 100 and i["mb_full_product_est"] > i["mb_downloaded_mean"]
    assert r["storage"]["mb_per_slot"] > 0 and r["reads"]["slots"] == 4
    assert set(r["reads"]["cube"]) == set(r["reads"]["rechunked"]) == {"map_s", "pixel_series_s", "box_series_s"}
    md = markdown(r)
    assert "## Results" in md and "% less downloaded" in md and "rechunked copy" in md
