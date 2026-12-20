"""Where FCI products come from: the EUMETSAT Data Store, or local files.

A *product* is one repeat cycle: a set of named entries (chunk files) that can be fetched one by
one. Fetching only the needed entries is what makes regional cubes cheap: a European area needs
about a quarter of the ~40 body chunks of a full-disc scan.
"""

from __future__ import annotations

import os
import shutil
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Protocol

from .cube import utc
from .reader import ChunkName


class Product(Protocol):
    id: str
    start: datetime
    end: datetime

    def entries(self) -> list[str]: ...

    def fetch(self, entry: str, dest_dir: Path) -> Path: ...


class Source(Protocol):
    def search(self, start: datetime, end: datetime) -> list[Product]: ...


def retry(fn: Callable, tries: int = 4, wait: float = 2.0, what: str = ""):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors of any client library
            if k == tries - 1:
                raise RuntimeError(f"{what}: {e}") from e
            time.sleep(wait * 2**k)


# --------------------------------------------------------------------------- EUMETSAT Data Store
class DataStoreProduct:
    def __init__(self, p):
        self._p = p
        self.id = str(p)
        self.start = utc(p.sensing_start)
        self.end = utc(p.sensing_end)
        self._entries = None

    def entries(self) -> list[str]:
        if self._entries is None:
            self._entries = retry(lambda: list(self._p.entries), what=f"{self.id}: entries")
        return self._entries

    def fetch(self, entry: str, dest_dir: Path) -> Path:
        dest = Path(dest_dir) / Path(entry).name
        if dest.exists() and dest.stat().st_size > 0:
            return dest

        def get():
            tmp = dest.with_suffix(dest.suffix + ".part")
            with self._p.open(entry=entry) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            tmp.replace(dest)
            return dest

        return retry(get, what=f"{self.id}: {entry}")


class DataStoreSource:
    """FCI L1c from the EUMETSAT Data Store (free account; API key and secret from
    https://api.eumetsat.int/api-key). Credentials: arguments, or the environment variables
    EUMETSAT_CONSUMER_KEY / EUMETSAT_CONSUMER_SECRET."""

    FDHSI = "EO:EUM:DAT:0662"

    def __init__(self, key: str | None = None, secret: str | None = None, collection: str = FDHSI):
        import eumdac

        key = key or os.environ.get("EUMETSAT_CONSUMER_KEY")
        secret = secret or os.environ.get("EUMETSAT_CONSUMER_SECRET")
        if not (key and secret):
            raise RuntimeError("EUMETSAT credentials missing: set EUMETSAT_CONSUMER_KEY and EUMETSAT_CONSUMER_SECRET "
                               "(free API key at https://api.eumetsat.int/api-key)")
        self.collection_id = collection
        self._store = eumdac.DataStore(eumdac.AccessToken((key, secret)))
        self._coll = self._store.get_collection(collection)

    def search(self, start: datetime, end: datetime) -> list[Product]:
        res = retry(lambda: list(self._coll.search(dtstart=utc(start), dtend=utc(end))), what="Data Store search")
        out = [DataStoreProduct(p) for p in res]
        return sorted(out, key=lambda p: p.start)


# --------------------------------------------------------------------------- local files
@dataclass
class LocalProduct:
    id: str
    start: datetime
    end: datetime
    #: entry name -> (path of the file, or of the zip holding it; member name or None)
    files: dict

    def entries(self) -> list[str]:
        return sorted(self.files)

    def fetch(self, entry: str, dest_dir: Path) -> Path:
        path, member = self.files[entry]
        if member is None:
            return Path(path)  # read in place
        dest = Path(dest_dir) / Path(member).name
        if not dest.exists():
            with zipfile.ZipFile(path) as z, z.open(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
        return dest


class LocalSource:
    """Products from local chunk files: folders, single .nc files, or the .zip files the Data Store
    delivers, grouped into repeat cycles by their file names."""

    def __init__(self, paths: Iterable[str | Path]):
        groups: dict = {}
        for p in paths:
            p = Path(p)
            items = []
            if p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.suffix == ".nc":
                        items.append((f.name, f, None))
                    elif f.suffix == ".zip":
                        items += self._zip_items(f)
            elif p.suffix == ".zip":
                items += self._zip_items(p)
            elif p.suffix == ".nc":
                items.append((p.name, p, None))
            elif not p.exists():
                raise FileNotFoundError(p)
            for name, path, member in items:
                n = ChunkName.parse(name)
                if n is None:
                    continue
                key = (n.satellite, n.product, n.coverage, n.start)
                g = groups.setdefault(key, {"end": n.end, "files": {}})
                g["files"][name] = (path, member)
                g["end"] = max(g["end"], n.end)
        self.products = sorted(
            (LocalProduct(id=f"{k[0]}-FCI-{k[1]}-{k[2]}-{k[3]:%Y%m%dT%H%M%S}", start=k[3], end=v["end"], files=v["files"]) for k, v in groups.items()),
            key=lambda p: p.start,
        )

    @staticmethod
    def _zip_items(z: Path):
        with zipfile.ZipFile(z) as zf:
            return [(Path(m).name, z, m) for m in zf.namelist() if m.endswith(".nc")]

    def search(self, start: datetime, end: datetime) -> list[Product]:
        s, e = utc(start), utc(end)
        return [p for p in self.products if s <= p.start <= e]


def make_source(cfg: dict) -> Source:
    """A source from the [source] table of a config file."""
    kind = cfg.get("type", "datastore")
    if kind == "datastore":
        return DataStoreSource(collection=cfg.get("collection", DataStoreSource.FDHSI))
    if kind == "local":
        return LocalSource(cfg.get("paths", []))
    raise ValueError(f"unknown source type {kind!r} (datastore or local)")
