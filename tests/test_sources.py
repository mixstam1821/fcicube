"""DataStoreSource wiring against a stand-in for the eumdac client (no network)."""

import io
import sys
import types
import zipfile
from contextlib import contextmanager
from datetime import timedelta

import pytest

from conftest import BBOX, T0
from fcicube import DataStoreSource, create_cube, ingest
from fcicube.sources import LocalSource, retry


class FakeEumdacProduct:
    def __init__(self, zpath):
        self._z = zpath
        names = zipfile.ZipFile(zpath).namelist()
        self.entries = names
        from fcicube.reader import ChunkName

        n = ChunkName.parse([x for x in names if "BODY" in x][0])
        self.sensing_start, self.sensing_end = n.start.replace(tzinfo=None), n.end.replace(tzinfo=None)
        self.opened = []
        self.fail_once = True

    def __str__(self):
        return self._z.stem

    @contextmanager
    def open(self, entry=None):
        if self.fail_once:            # a transient network error: retried
            self.fail_once = False
            raise ConnectionError("reset by peer")
        self.opened.append(entry)
        yield io.BytesIO(zipfile.ZipFile(self._z).read(entry))


@pytest.fixture
def fake_eumdac(monkeypatch, raw):
    prods = [FakeEumdacProduct(z) for z in sorted(raw.glob("*.zip"))]
    seen = {}

    class Coll:
        def search(self, dtstart, dtend):
            seen["query"] = (dtstart, dtend)
            return [p for p in prods if dtstart.replace(tzinfo=None) <= p.sensing_start <= dtend.replace(tzinfo=None)]

    class DataStore:
        def __init__(self, token):
            seen["token"] = token.credentials

        def get_collection(self, cid):
            seen["collection"] = cid
            return Coll()

    class AccessToken:
        def __init__(self, credentials):
            self.credentials = tuple(credentials)

    mod = types.SimpleNamespace(DataStore=DataStore, AccessToken=AccessToken)
    monkeypatch.setitem(sys.modules, "eumdac", mod)
    monkeypatch.setattr("fcicube.sources.time.sleep", lambda s: None)
    return prods, seen


def test_credentials_required(monkeypatch, fake_eumdac):
    monkeypatch.delenv("EUMETSAT_CONSUMER_KEY", raising=False)
    monkeypatch.delenv("EUMETSAT_CONSUMER_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="EUMETSAT_CONSUMER_KEY"):
        DataStoreSource()


def test_datastore_ingest(monkeypatch, fake_eumdac, tmp_path):
    prods, seen = fake_eumdac
    monkeypatch.setenv("EUMETSAT_CONSUMER_KEY", "k")
    monkeypatch.setenv("EUMETSAT_CONSUMER_SECRET", "s")
    src = DataStoreSource()
    assert seen["token"] == ("k", "s") and seen["collection"] == "EO:EUM:DAT:0662"
    ps = src.search(T0, T0 + timedelta(minutes=15))
    assert [p.start for p in ps] == [T0, T0 + timedelta(minutes=10)] and ps[0].start.tzinfo is not None
    cube = create_cube(str(tmp_path / "d.zarr"), bbox=BBOX, channels=["ir_105"], start="2026-06-20T00:00Z")
    res = ingest(cube, src, T0, T0 + timedelta(minutes=15))
    assert [r.status for r in res] == ["ingested", "ingested"], [r.message for r in res]
    # only body chunks over Europe were opened, never the trail file or the whole zip
    opened = prods[0].opened
    assert opened and all("BODY" in e for e in opened) and None not in opened
    assert len(opened) < len([e for e in prods[0].entries if "BODY" in e]) / 2
    # local ingest of the same products gives the same cube
    loc = create_cube(str(tmp_path / "l.zarr"), bbox=BBOX, channels=["ir_105"], start="2026-06-20T00:00Z")
    ingest(loc, LocalSource([p._z for p in prods]), T0, T0 + timedelta(minutes=15))
    import numpy as np

    assert np.array_equal(cube.dataset("2km").ir_105.values, loc.dataset("2km").ir_105.values, equal_nan=True)


def test_retry(monkeypatch):
    monkeypatch.setattr("fcicube.sources.time.sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("slow")
        return "ok"

    assert retry(flaky, what="x") == "ok" and len(calls) == 3
    with pytest.raises(RuntimeError, match="always: nope"):
        retry(lambda: (_ for _ in ()).throw(OSError("nope")), what="always")
