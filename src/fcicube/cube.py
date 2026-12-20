"""The datacube: a Zarr v3 store with one group per FCI grid ("1km", "2km").

Layout of a group (dimensions time, y, x)::

    <channel>            uint16 (time, y, x)   packed radiance; CF scale_factor/add_offset/_FillValue,
                                               chunks (1, chunk, chunk) in shards (1, shard, shard)
    time                 int64 (time)          minutes since the cube start (a regular 10-minute axis)
    available            uint8 (time)          1 once a slot is completely written (the commit flag)
    earth_sun_distance   float64 (time)        AU, for reflectances
    scan_start, scan_end int64 (time)          seconds since the cube start
    x, y                 float64               scan angles (rad), x west->east, y north->south
    crs                  int32 ()              CF geostationary grid mapping

* The time axis is regular (one slot per repeat cycle): ingesting is idempotent, works out of
  order, and missing slots cost no storage (Zarr stores no chunk that was never written).
* Each slot is its own shard: writing a slot never reads or rewrites another one.
* Commit order per slot: channel data, then a small JSON record under ``_fcicube/slots/`` (the
  manifest), then ``available = 1``. A crash at any point leaves the slot uncommitted; readers
  that honour ``available`` never see half a slot, and the next run redoes it.
"""

from __future__ import annotations

import json
import threading
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import fsspec
import numpy as np
import zarr
from zarr.codecs import ZstdCodec

from . import __version__
from .channels import CHANNELS, resolve
from .geos import Geos
from .grid import Window

warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part", category=UserWarning)

# the bookkeeping folder _fcicube/ (manifest, status, lock) lives inside the store on purpose; zarr
# notices it is not a zarr node when it lists the hierarchy, which is expected
warnings.filterwarnings("ignore", message="Object at _fcicube is not recognized", category=UserWarning)

FILL = 65535


def utc(s) -> datetime:
    if isinstance(s, datetime):
        return s if s.tzinfo else s.replace(tzinfo=timezone.utc)
    s = str(s).strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


@dataclass
class CubeConfig:
    """What a cube holds. Stored in the root group's attributes."""

    #: lon/lat box (W, S, E, N), degrees
    bbox: list[float]
    channels: list[str] = field(default_factory=lambda: resolve(None))
    #: first slot of the time axis (UTC)
    start: str = "2026-01-01T00:00:00Z"
    cycle_minutes: int = 10
    #: spatial chunk and shard sizes (pixels)
    chunk: int = 256
    shard: int = 2048
    compression_level: int = 3
    #: FCI files store x mirrored relative to the CGMS east-positive convention
    flip_x: bool = True

    def __post_init__(self):
        self.channels = resolve(self.channels)
        self.bbox = [float(v) for v in self.bbox]
        if len(self.bbox) != 4 or not (self.bbox[0] < self.bbox[2] and self.bbox[1] < self.bbox[3]):
            raise ValueError(f"bbox {self.bbox}: needs [west, south, east, north]")
        self.start = utc(self.start).strftime("%Y-%m-%dT%H:%M:%SZ")
        if self.shard % self.chunk:
            raise ValueError("shard must be a multiple of chunk")

    @property
    def t0(self) -> datetime:
        return utc(self.start)

    @property
    def cycle(self) -> timedelta:
        return timedelta(minutes=self.cycle_minutes)

    def slot_of(self, t: datetime) -> int:
        """Slot index of a repeat-cycle start time (nearest slot; error if far from one)."""
        d = (utc(t) - self.t0) / self.cycle
        k = int(round(d))
        if k < 0:
            raise ValueError(f"{t} is before the cube start {self.start}")
        if abs(d - k) > 0.25:
            raise ValueError(f"{t} is not near a {self.cycle_minutes}-minute slot")
        return k

    def time_of(self, slot: int) -> datetime:
        return self.t0 + slot * self.cycle

    def groups(self) -> list[str]:
        return sorted({CHANNELS[c].grid for c in self.channels})

    def channels_of(self, group: str) -> list[str]:
        return [c for c in self.channels if CHANNELS[c].grid == group]


class Cube:
    """Open a cube with :meth:`create` or :meth:`open`."""

    MANIFEST = "_fcicube/slots"

    def __init__(self, url: str, storage_options: dict | None = None, mode: str = "r"):
        self.url = str(url).rstrip("/")
        self.storage_options = dict(storage_options or {})
        self.fs, self.path = fsspec.core.url_to_fs(self.url, **self.storage_options)
        self.mode = mode
        self.root = zarr.open_group(store=self._zstore(), mode=mode, zarr_format=3, use_consolidated=False)
        a = dict(self.root.attrs).get("fcicube")
        if a is None:
            raise ValueError(f"{self.url} is not an fcicube store")
        self.config = CubeConfig(**a["config"])
        self._lock = threading.Lock()

    def _zstore(self):
        ro = self.mode == "r"
        if "://" not in self.url or self.url.startswith("file://"):
            return zarr.storage.LocalStore(self.path, read_only=ro)
        return zarr.storage.FsspecStore.from_url(self.url, storage_options=self.storage_options, read_only=ro)

    # ------------------------------------------------------------------ create / open
    @classmethod
    def create(cls, url: str, config: CubeConfig, storage_options: dict | None = None, exist_ok: bool = False) -> "Cube":
        fs, path = fsspec.core.url_to_fs(str(url), **(storage_options or {}))
        if fs.exists(f"{path}/zarr.json"):
            if not exist_ok:
                raise FileExistsError(f"{url} exists (open it, or use exist_ok)")
            return cls(url, storage_options, mode="r+")
        tmp = cls.__new__(cls)
        tmp.url, tmp.storage_options, tmp.fs, tmp.path, tmp.mode = str(url).rstrip("/"), dict(storage_options or {}), fs, path, "w"
        root = zarr.open_group(store=tmp._zstore(), mode="w", zarr_format=3)
        root.attrs.update({
            "fcicube": {"version": __version__, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": asdict(config)},
            "title": "MTG FCI Level-1c datacube",
            "source": "EUMETSAT MTG FCI Level 1c FDHSI (EO:EUM:DAT:0662)",
            "Conventions": "CF-1.10",
            "history": f"created by fcicube {__version__}",
        })
        zarr.consolidate_metadata(tmp._zstore())
        return cls(url, storage_options, mode="r+")

    @classmethod
    def open(cls, url: str, storage_options: dict | None = None, mode: str = "r") -> "Cube":
        return cls(url, storage_options, mode=mode)

    # ------------------------------------------------------------------ groups
    def initialized(self, group: str) -> bool:
        return group in self.root and "time" in self.root[group]

    def window(self, group: str) -> Window:
        return Window.from_dict(dict(self.root[group].attrs)["fcicube_window"])

    def geos(self) -> Geos:
        for g in self.config.groups():
            if self.initialized(g):
                return Geos(**dict(self.root[g].attrs)["fcicube_geos"])
        return Geos()

    def init_group(self, group: str, window: Window, geos: Geos, channel_meta: dict) -> None:
        """Creates the arrays of a group (on the first ingest, when the grid is known)."""
        cfg = self.config
        h, w = window.shape
        g = self.root.require_group(group)
        g.attrs.update({"fcicube_window": window.to_dict(), "fcicube_geos": geos.to_dict(),
                        "description": f"MTG FCI channels on the {group} grid"})
        ch, sh = cfg.chunk, cfg.shard  # chunks may be larger than a small area; shards are whole chunks
        units = f"minutes since {cfg.t0.strftime('%Y-%m-%d %H:%M:%S')}"
        for name in cfg.channels_of(group):
            m = channel_meta[name]
            c = CHANNELS[name]
            g.create_array(
                name, shape=(0, h, w), chunks=(1, ch, ch), shards=(1, min(sh, -(-h // ch) * ch), min(sh, -(-w // ch) * ch)), dtype="uint16",
                fill_value=FILL, compressors=ZstdCodec(level=cfg.compression_level), dimension_names=["time", "y", "x"], overwrite=True,
                attributes={
                    "long_name": f"FCI {name} effective radiance", "standard_name": "toa_outgoing_radiance_per_unit_wavenumber" if not c.solar else "toa_outgoing_radiance_per_unit_wavelength",
                    "units": "mW m-2 sr-1 (cm-1)-1", "scale_factor": m["scale"], "add_offset": m["offset"], "_FillValue": FILL,
                    "valid_range": list(m["valid_range"]) if m["valid_range"] else [0, 65534], "grid_mapping": "crs",
                    "wavelength_um": c.wavelength, "fci_quantity": c.quantity, "fci_coefficients": m["coeffs"],
                },
            )
        self._time_array(g, "time", "int64", -1, {"units": units, "calendar": "proleptic_gregorian", "standard_name": "time", "axis": "T",
                                                  "long_name": "start of the repeat cycle (nominal slot time)"})
        self._time_array(g, "available", "uint8", 0, {"long_name": "1 if the slot is completely ingested", "flag_values": [0, 1], "flag_meanings": "missing available"})
        self._time_array(g, "earth_sun_distance", "float64", np.nan, {"units": "au", "long_name": "Earth-Sun distance", "_FillValue": np.nan})
        for n, ln in [("scan_start", "start of the scan"), ("scan_end", "end of the scan")]:
            self._time_array(g, n, "int64", -9999999999, {"units": units.replace("minutes", "seconds"), "calendar": "proleptic_gregorian", "long_name": ln, "_FillValue": -9999999999})
        y = g.create_array("y", shape=(h,), chunks=(h,), dtype="float64", dimension_names=["y"], overwrite=True,
                           attributes={"units": "rad", "standard_name": "projection_y_angular_coordinate", "long_name": "N/S scan angle", "axis": "Y"})
        y[:] = window.y()
        x = g.create_array("x", shape=(w,), chunks=(w,), dtype="float64", dimension_names=["x"], overwrite=True,
                           attributes={"units": "rad", "standard_name": "projection_x_angular_coordinate", "long_name": "E/W scan angle", "axis": "X"})
        x[:] = window.x()
        crs = g.create_array("crs", shape=(), dtype="int32", fill_value=0, overwrite=True, attributes=geos.cf_attrs())
        crs[...] = 0
        zarr.consolidate_metadata(self._zstore())

    @staticmethod
    def _time_array(g, name, dtype, fill, attrs):
        g.create_array(name, shape=(0,), chunks=(4096,), dtype=dtype, fill_value=fill, dimension_names=["time"], overwrite=True, attributes=attrs)

    # ------------------------------------------------------------------ time axis
    def nslots(self) -> int:
        for g in self.config.groups():
            if self.initialized(g):
                return self.root[g]["time"].shape[0]
        return 0

    def ensure_slots(self, n: int) -> None:
        """Grows the time axis of every group to at least n slots (regular times)."""
        with self._lock:
            cur = self.nslots()
            if n <= cur:
                return
            for gname in self.config.groups():
                if not self.initialized(gname):
                    continue
                g = self.root[gname]
                for name, arr in g.arrays():
                    if arr.metadata.dimension_names and arr.metadata.dimension_names[0] == "time":
                        arr.resize((n,) + arr.shape[1:])
                g["time"][cur:n] = np.arange(cur, n, dtype="int64") * self.config.cycle_minutes
            zarr.consolidate_metadata(self._zstore())

    # ------------------------------------------------------------------ writing a slot
    def write_channel(self, group: str, slot: int, channel: str, counts: np.ndarray) -> None:
        self.root[group][channel][slot] = counts

    def commit_slot(self, group: str, slot: int, earth_sun_distance: float, scan_start: datetime, scan_end: datetime) -> None:
        """Writes the per-slot scalars and sets ``available`` (the commit flag). These 1-D arrays hold
        many slots per chunk, so writes are read-modify-write: serialised here for threads; across
        processes the writer lease (``lock``) keeps a single writer."""
        g = self.root[group]
        t0 = self.config.t0
        with self._lock:
            g["earth_sun_distance"][slot] = earth_sun_distance
            g["scan_start"][slot] = int((scan_start - t0).total_seconds())
            g["scan_end"][slot] = int((scan_end - t0).total_seconds())
            g["available"][slot] = 1

    def put_json(self, key: str, obj) -> None:
        """Writes a small JSON object under the store (manifest, status, lock)."""
        p = f"{self.path}/{key}"
        self.fs.makedirs(p.rsplit("/", 1)[0], exist_ok=True)
        with self.fs.open(p, "w") as f:
            json.dump(obj, f, default=str, indent=1)

    def get_json(self, key: str):
        with self.fs.open(f"{self.path}/{key}") as f:
            return json.load(f)

    def write_record(self, slot: int, record: dict) -> None:
        self.put_json(f"{self.MANIFEST}/{slot:08d}.json", record)

    def records(self) -> dict[int, dict]:
        """The manifest: one record per ingested slot."""
        d = f"{self.path}/{self.MANIFEST}"
        if not self.fs.exists(d):
            return {}
        out = {}
        for p in sorted(self.fs.ls(d, detail=False)):
            if p.endswith(".json"):
                with self.fs.open(p) as f:
                    out[int(p.rsplit("/", 1)[-1][:-5])] = json.load(f)
        return out

    def available(self) -> np.ndarray:
        """Availability of every slot (all groups ingested)."""
        n = self.nslots()
        if n == 0:
            return np.zeros(0, bool)
        ok = np.ones(n, bool)
        for g in self.config.groups():
            if self.initialized(g):
                ok &= self.root[g]["available"][:] == 1
        return ok

    def has_slot(self, slot: int) -> bool:
        a = self.available()
        return slot < len(a) and bool(a[slot])

    # ------------------------------------------------------------------ reading
    def dataset(self, group: str | None = None, decode: bool = True):
        """The group as an xarray Dataset (lazy). ``group`` defaults to the first one."""
        import xarray as xr

        group = group or self.config.groups()[0]
        ds = xr.open_zarr(self._zstore(), group=group, consolidated=None, mask_and_scale=decode, decode_times=decode)
        if "crs" in ds.data_vars:
            ds = ds.set_coords("crs")
        return ds

    def datasets(self) -> dict:
        return {g: self.dataset(g) for g in self.config.groups() if self.initialized(g)}

    def lock(self, owner: str, ttl_s: int = 1800, force: bool = False) -> bool:
        """A best-effort lease (one writer per cube): True if taken."""
        now = datetime.now(timezone.utc)
        if self.fs.exists(f"{self.path}/_fcicube/lock.json") and not force:
            cur = self.get_json("_fcicube/lock.json")
            if cur.get("owner") != owner and utc(cur["expires"]) > now:
                return False
        self.put_json("_fcicube/lock.json", {"owner": owner, "expires": (now + timedelta(seconds=ttl_s)).isoformat()})
        return True

    def unlock(self, owner: str) -> None:
        p = f"{self.path}/_fcicube/lock.json"
        try:
            with self.fs.open(p) as f:
                if json.load(f).get("owner") == owner:
                    self.fs.rm(p)
        except FileNotFoundError:
            pass
