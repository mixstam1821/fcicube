"""The same cube on S3-compatible object storage (moto server standing in for MinIO / AWS)."""

from datetime import timedelta

import numpy as np
import pytest

from conftest import BBOX, T0
from fcicube import LocalSource, create_cube, ingest, open_cube
from fcicube.cube import Cube
from fcicube.ops import info, validate
from fcicube.watch import WatchConfig, run_once

pytest.importorskip("s3fs")
moto_server = pytest.importorskip("moto.server")


@pytest.fixture(scope="module")
def s3():
    srv = moto_server.ThreadedMotoServer(port=0)
    srv.start()
    host, port = srv.get_host_and_port()
    endpoint = f"http://{host}:{port}"
    import boto3

    boto3.client("s3", endpoint_url=endpoint, aws_access_key_id="x", aws_secret_access_key="x", region_name="us-east-1").create_bucket(Bucket="cubes")
    yield {"endpoint_url": endpoint, "key": "x", "secret": "x"}
    srv.stop()


def test_cube_on_s3(s3, raw, tmp_path):
    url = "s3://cubes/europe.zarr"
    cube = create_cube(url, bbox=BBOX, channels=["ir_105", "vis_06"], start="2026-06-20T00:00Z", storage_options=s3)
    res = ingest(cube, LocalSource([raw]), T0, T0 + timedelta(minutes=20), parallel_products=2)
    assert [r.status for r in res] == ["ingested"] * 3
    ds = open_cube(url, storage_options=s3)
    local = create_cube(str(tmp_path / "l.zarr"), bbox=BBOX, channels=["ir_105", "vis_06"], start="2026-06-20T00:00Z")
    ingest(local, LocalSource([raw]), T0, T0 + timedelta(minutes=20))
    dl = open_cube(local.url)
    for g, ch in [("2km", "ir_105"), ("1km", "vis_06")]:
        assert np.array_equal(ds[g][ch].values, dl[g][ch].values, equal_nan=True)
    c = Cube.open(url, s3, mode="r+")
    assert info(c)["available"] == 3 and validate(c, deep=True)["ok"]
    st = run_once(c, LocalSource([raw]), WatchConfig(latency_minutes=0, backfill_hours=1), now=T0 + timedelta(minutes=40))
    assert [i["slot"] for i in st["ingested"]] == [63]
    assert c.get_json("_fcicube/status.json")["latest_slot"] == 63
    assert c.lock("me") and not c.lock("other")
    c.unlock("me")
    import xarray as xr

    plain = xr.open_zarr(url, group="2km", storage_options=s3, consolidated=None)   # any zarr v3 reader works
    assert int(plain.available.sum()) == 4
