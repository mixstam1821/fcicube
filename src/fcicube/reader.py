"""Reading MTG FCI Level-1c chunk files (NetCDF4/HDF5, possibly FCIDECOMP-compressed).

A repeat cycle (one full-disc scan, every 10 minutes) is delivered as ~40 BODY chunk files, each
covering a band of image rows, plus one TRAIL file. For every channel a chunk holds
``data/<ch>/measured/effective_radiance`` (packed uint16, CF scale/offset), the coordinates
``x``/``y`` (scan angles), ``start_position_row`` (1-based global row of its first row) and the
calibration coefficients. Only the requested rows/columns are read (HDF5 reads only the
compressed chunks it needs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the FCIDECOMP / CharLS filter used by FCI L1c files)
import numpy as np

from .geos import Geos

AU_KM = 149597870.7

_NAME = re.compile(
    r"(?P<sat>MTI\d)\+FCI-1C-RRAD-(?P<product>FDHSI|HRFI)-(?P<coverage>[A-Z0-9]+)-+CHK-(?P<kind>BODY|TRAIL)-.*?"
    r"_C_EUMT_(?P<created>\d{14})_.*?_(?P<start>\d{14})_(?P<end>\d{14})_.*?_(?P<cycle>\d{4})_(?P<chunk>\d{4})\.nc$"
)


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class ChunkName:
    """What an FCI L1c file name says."""

    name: str
    satellite: str
    product: str
    coverage: str
    kind: str
    created: datetime
    start: datetime
    end: datetime
    cycle: int
    chunk: int

    @classmethod
    def parse(cls, name: str) -> "ChunkName | None":
        m = _NAME.search(Path(name).name)
        if not m:
            return None
        d = m.groupdict()
        return cls(
            name=Path(name).name, satellite=d["sat"], product=d["product"], coverage=d["coverage"], kind=d["kind"],
            created=_ts(d["created"]), start=_ts(d["start"]), end=_ts(d["end"]), cycle=int(d["cycle"]), chunk=int(d["chunk"]),
        )


def _scaled(ds) -> np.ndarray:
    v = ds[()].astype(np.float64)
    sf = float(np.ravel(ds.attrs.get("scale_factor", 1.0))[0])
    ao = float(np.ravel(ds.attrs.get("add_offset", 0.0))[0])
    return v * sf + ao


def _scalar(g, name):
    return float(np.ravel(g[name][()])[0]) if name in g else None


@dataclass
class ChannelChunk:
    """One channel in one chunk file."""

    channel: str
    #: 0-based global row index of the first row (from start_position_row)
    row0: int
    nrows: int
    ncols: int
    #: scan angles, CGMS convention (east / north positive)
    x: np.ndarray
    y: np.ndarray
    scale: float
    offset: float
    fill: int
    valid_range: tuple[int, int] | None
    #: calibration coefficients (solar irradiance or radiance-to-BT conversion)
    coeffs: dict = field(default_factory=dict)


class ChunkFile:
    """An open FCI L1c chunk file."""

    def __init__(self, path: str | Path, flip_x: bool = True):
        self.path = Path(path)
        self.name = ChunkName.parse(self.path.name)
        self.h5 = h5py.File(self.path, "r")
        #: FCI files store x with the opposite sign of the CGMS east-positive convention
        #: (as in fcirgb, where this was checked on real data); flip_x=False keeps the file's sign.
        self.flip_x = flip_x

    def close(self):
        self.h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def channels(self) -> list[str]:
        d = self.h5.get("data")
        if d is None:
            return []
        return [k for k in d if isinstance(d[k], h5py.Group) and "measured/effective_radiance" in d[k]]

    def projection(self) -> Geos:
        p = self.h5.get("data/mtg_geos_projection")
        return Geos.from_attrs(dict(p.attrs)) if p is not None else Geos()

    def earth_sun_distance(self) -> float:
        """Earth-Sun distance in astronomical units (mean over the scan; 1.0 if missing)."""
        d = self.h5.get("state/celestial/earth_sun_distance")
        if d is None:
            return 1.0
        v = np.asarray(d[()], dtype=float).ravel()
        v = v[np.isfinite(v) & (v > 0)]
        if v.size == 0:
            return 1.0
        au = float(v.mean()) / AU_KM
        return au if 0.5 < au < 2 else 1.0

    def channel(self, ch: str) -> ChannelChunk | None:
        base = f"data/{ch}/measured"
        if f"{base}/effective_radiance" not in self.h5:
            return None
        g = self.h5[base]
        ds = g["effective_radiance"]
        nrows, ncols = ds.shape
        x = _scaled(g["x"])
        if self.flip_x:
            x = -x
        y = _scaled(g["y"])
        if x.size != ncols or y.size != nrows:
            raise ValueError(f"{self.path.name}: {base}: x/y lengths do not match the data")
        vr = ds.attrs.get("valid_range")
        coeffs = {}
        if "channel_effective_solar_irradiance" in g:
            coeffs["solar_irradiance"] = _scalar(g, "channel_effective_solar_irradiance")
        for k, n in [("wavenumber", "radiance_to_bt_conversion_coefficient_wavenumber"), ("a", "radiance_to_bt_conversion_coefficient_a"),
                     ("b", "radiance_to_bt_conversion_coefficient_b"), ("c1", "radiance_to_bt_conversion_constant_c1"),
                     ("c2", "radiance_to_bt_conversion_constant_c2")]:
            if n in g:
                coeffs[k] = _scalar(g, n)
        return ChannelChunk(
            channel=ch, row0=int(_scalar(g, "start_position_row")) - 1, nrows=nrows, ncols=ncols, x=x, y=y,
            scale=float(np.ravel(ds.attrs.get("scale_factor", 1.0))[0]), offset=float(np.ravel(ds.attrs.get("add_offset", 0.0))[0]),
            fill=int(np.ravel(ds.attrs.get("_FillValue", 65535))[0]),
            valid_range=(int(vr[0]), int(vr[1])) if vr is not None and len(vr) == 2 else None, coeffs=coeffs,
        )

    def read_counts(self, ch: str, rows: slice, cols: slice) -> np.ndarray:
        """Packed values (uint16) of a block, in file order."""
        return np.asarray(self.h5[f"data/{ch}/measured/effective_radiance"][rows, cols])
