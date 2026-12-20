"""Synthetic but realistic MTG FCI L1c FDHSI products, for tests and for trying fcicube without an
EUMETSAT account (``fcicube demo-data``).

The files follow the real format: file names, ``data/<ch>/measured/...`` layout, packed uint16
radiances with CF scale/offset, FCIDECOMP (CharLS) compression, x/y scan angles, the geostationary
projection, calibration coefficients and the Earth-Sun distance; chunk 1 holds the southernmost rows.
The scene is invented: land and sea, a day/night terminator, moving clouds. The full disc is
reduced by ``factor`` (8 -> 696 x 696 pixels at "2 km") to keep files small.
"""

from __future__ import annotations

import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from .channels import CHANNELS
from .geos import Geos

EXTENT = 0.155617776  # half the full-disc scan angle of FCI, rad
C1, C2 = 1.1910427e-5, 1.4387752
SOLAR = {"vis_04": 1647.0, "vis_05": 1912.0, "vis_06": 1543.0, "vis_08": 1170.0, "vis_09": 846.0, "nir_13": 361.0, "nir_16": 236.0, "nir_22": 76.0}
WAVENUMBER = {"ir_38": 2569.1, "wv_63": 1595.6, "wv_73": 1360.0, "ir_87": 1148.6, "ir_97": 1034.3, "ir_105": 929.6, "ir_123": 838.7, "ir_133": 750.4}
BT_A = {"ir_38": 0.9954, "wv_63": 0.9960, "wv_73": 0.9991, "ir_87": 0.9996, "ir_97": 0.9998, "ir_105": 0.9983, "ir_123": 0.9988, "ir_133": 0.9981}
BT_B = {"ir_38": 3.438, "wv_63": 2.185, "wv_73": 0.470, "ir_87": 0.179, "ir_97": 0.060, "ir_105": 0.627, "ir_123": 0.397, "ir_133": 0.578}


def bt_to_rad(bt, ch):
    nu, a, b = WAVENUMBER[ch], BT_A[ch], BT_B[ch]
    return C1 * nu**3 / (np.exp(C2 * nu / (a * bt + b)) - 1)


def file_name(start: datetime, end: datetime, cycle: int, chunk: int, kind: str = "BODY") -> str:
    created = start + timedelta(minutes=10, seconds=chunk % 60)
    f = "%Y%m%d%H%M%S"
    return (f"W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-{kind}--DIS-NC4E_C_EUMT_{created:{f}}_IDPFI_OPE_"
            f"{start:{f}}_{end:{f}}_N_JLS_C_{cycle:04d}_{chunk:04d}.nc")


def _scene(lon, lat, t: datetime, seed: int = 3):
    """Land fraction, cloud fraction, cloud-top temperature, surface temperature, cos(solar zenith)."""
    rng = np.random.default_rng(seed)
    land = (np.sin(np.radians(lon) * 3.1 + 0.4) + np.cos(np.radians(lat) * 4.3) + 0.4 * np.sin(np.radians(lon + lat) * 9.0) > 0.55).astype(float)
    # clouds drift east at 1.5-4 deg/hour, and grow and decay over a few hours; tops 210-268 K
    hours = (t - t.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() / 3600
    cloud = np.zeros_like(lon)
    ctt = np.full_like(lon, 268.0)
    for _ in range(40):
        c_lon, c_lat = rng.uniform(-75, 75), rng.uniform(-70, 70)
        r = rng.uniform(4, 14)
        speed, top, phase = rng.uniform(1.5, 4.0), rng.uniform(210, 268), rng.uniform(0, 2 * np.pi)
        r_t = r * (1 + 0.35 * np.sin(2 * np.pi * hours / 6 + phase))
        d = np.hypot((lon - c_lon - speed * (hours - 12)) * np.cos(np.radians(lat)), lat - c_lat - 0.5 * np.sin(hours + phase))
        f = np.clip(1.4 - d / r_t, 0, 1)
        ctt = np.where(f > cloud, top, ctt)
        cloud = np.maximum(cloud, f)
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians((hour - 12) * 15 + lon)
    cossza = np.sin(np.radians(lat)) * np.sin(decl) + np.cos(np.radians(lat)) * np.cos(decl) * np.cos(ha)
    tsurf = 302 - 0.45 * np.abs(lat) + land * 8 * np.clip(cossza, 0, 1) - land * 3
    return land, cloud, ctt, tsurf, cossza


def make_product(out_dir: str | Path, start: datetime, factor: int = 8, nchunks: int = 40, channels=None, cycle: int | None = None,
                 as_zip: bool = True, seed: int = 3, north_first: bool = False, scale_factor: float = 1.0) -> Path:
    """Writes one repeat cycle (BODY chunks + TRAIL) as a .zip (default) or a folder of .nc files.
    ``north_first`` numbers the chunks from the north instead (to test the download planner);
    ``scale_factor`` changes the packing of the radiances (to test re-packing)."""
    start = start if start.tzinfo else start.replace(tzinfo=timezone.utc)
    end = start + timedelta(minutes=9, seconds=57)
    cycle = cycle if cycle is not None else (start.hour * 6 + start.minute // 10) + 1
    channels = list(channels or CHANNELS)
    geos = Geos()
    grids = {}
    for g, full in (("1km", 11136), ("2km", 5568)):
        n = full // factor
        step = 2 * EXTENT / n
        # cgms x increasing west -> east (file x is its negative), y increasing south -> north
        x_cgms = -EXTENT + step * (np.arange(n) + 0.5)
        y = -EXTENT + step * (np.arange(n) + 0.5)
        xx, yy = np.meshgrid(x_cgms, y)
        lon, lat = geos.scan_to_lonlat(xx, yy)
        grids[g] = (n, step, x_cgms, y, lon, lat)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / f"FCI-FDHSI-{start:%Y%m%dT%H%M%S}"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed + start.minute)
    data = {}
    for g, (n, step, xc, y, lon, lat) in grids.items():
        land, cloud, ctt, tsurf, cossza = _scene(lon, lat, start, seed)
        off = np.isnan(lon)
        for ch in [c for c in channels if CHANNELS[c].grid == g]:
            if CHANNELS[ch].solar:
                base = {"vis_04": (0.05, 0.12), "vis_05": (0.05, 0.13), "vis_06": (0.04, 0.18), "vis_08": (0.02, 0.32),
                        "vis_09": (0.02, 0.30), "nir_13": (0.0, 0.01), "nir_16": (0.01, 0.30), "nir_22": (0.0, 0.2)}[ch]
                # ice clouds (cold tops) absorb at 1.6 µm: cyan in natural colours
                c_refl = np.where(ctt < 245, 0.22, 0.55) if ch == "nir_16" else 0.75
                refl = (base[0] * (1 - land) + base[1] * land) * (1 - cloud) + c_refl * cloud
                refl = refl * np.clip(cossza, 0, 1) * rng.uniform(0.97, 1.03, refl.shape)
                rad = refl * SOLAR[ch] / np.pi  # earth-sun distance 1 AU assumed in the scene
                rmax = SOLAR[ch] / np.pi * 1.2
            else:
                t_eff = {"wv_63": 0.25, "wv_73": 0.55, "ir_133": 0.75}.get(ch, 1.0)
                bt = 235 * (1 - t_eff) + t_eff * (tsurf * (1 - cloud) + ctt * cloud)
                if ch == "ir_38":
                    bt = bt + 6 * np.clip(cossza, 0, 1) * (1 - cloud)
                if ch == "ir_123":  # split window: water vapour in clear sky, semi-transparent cloud edges
                    bt = bt - 1.0 - 14 * cloud * (1 - cloud) * (ctt < 245)
                rad = bt_to_rad(bt + rng.normal(0, 0.15, bt.shape), ch)
                rmax = bt_to_rad(340.0, ch)
            scale = rmax / 4095.0 * scale_factor
            offset = -0.5 * scale
            counts = np.clip(np.round((np.nan_to_num(rad) - offset) / scale), 0, 4095).astype(np.uint16)
            counts[off] = 65535
            data[ch] = (counts, scale, offset)
    # chunk files: row bands from the south
    for k in range(1, nchunks + 1):
        path = folder / file_name(start, end, cycle, k)
        with h5py.File(path, "w") as f:
            f.attrs["title"] = "synthetic MTG FCI L1c FDHSI test data (fcicube)"
            p = f.create_dataset("data/mtg_geos_projection", data=np.int32(0))
            p.attrs.update({"perspective_point_height": geos.h, "semi_major_axis": geos.a, "inverse_flattening": 298.257223563,
                            "longitude_of_projection_origin": 0.0, "sweep_angle_axis": np.bytes_(b"y"), "grid_mapping_name": np.bytes_(b"geostationary")})
            f.create_dataset("state/celestial/earth_sun_distance", data=np.array([1.0160, 1.0161]) * 149597870.7)  # km, ~June
            for ch in channels:
                g = CHANNELS[ch].grid
                n, step, xc, y, lon, lat = grids[g]
                bands = np.array_split(np.arange(n), nchunks)
                rows = bands[nchunks - k] if north_first else bands[k - 1]
                if rows.size == 0:
                    continue
                counts, scale, offset = data[ch]
                grp = f.create_group(f"data/{ch}/measured")
                block = counts[rows]
                ds = grp.create_dataset("effective_radiance", data=block, chunks=(min(len(rows), 64), min(n, 512)), **hdf5plugin.FciDecomp())
                ds.attrs.update({"scale_factor": np.float64(scale), "add_offset": np.float64(offset), "_FillValue": np.uint16(65535),
                                 "valid_range": np.array([0, 4095], np.uint16), "units": np.bytes_(b"mW.m-2.sr-1.(cm-1)-1")})
                # coordinates as packed int16 with scale/offset, like the real files
                xs = grp.create_dataset("x", data=np.arange(n, dtype=np.int16))
                xs.attrs.update({"scale_factor": -step, "add_offset": EXTENT - step / 2})  # file x = -(cgms x)
                ys = grp.create_dataset("y", data=rows.astype(np.int16))
                ys.attrs.update({"scale_factor": step, "add_offset": -EXTENT + step / 2})
                grp.create_dataset("start_position_row", data=np.int32(rows[0] + 1))
                grp.create_dataset("end_position_row", data=np.int32(rows[-1] + 1))
                if CHANNELS[ch].solar:
                    grp.create_dataset("channel_effective_solar_irradiance", data=np.float32(SOLAR[ch]))
                else:
                    for nme, v in [("radiance_to_bt_conversion_coefficient_wavenumber", WAVENUMBER[ch]), ("radiance_to_bt_conversion_coefficient_a", BT_A[ch]),
                                   ("radiance_to_bt_conversion_coefficient_b", BT_B[ch]), ("radiance_to_bt_conversion_constant_c1", C1),
                                   ("radiance_to_bt_conversion_constant_c2", C2)]:
                        grp.create_dataset(nme, data=np.float32(v))
    with h5py.File(folder / file_name(start, end, cycle, nchunks + 1, kind="TRAIL"), "w") as f:
        f.attrs["title"] = "trailer"
    if not as_zip:
        return folder
    z = out / f"{folder.name}.zip"
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(folder.iterdir()):
            zf.write(p, p.name)
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()
    return z


def make_series(out_dir: str | Path, start: datetime, n: int, minutes: int = 10, **kw) -> list[Path]:
    """n consecutive repeat cycles."""
    start = start if start.tzinfo else start.replace(tzinfo=timezone.utc)
    return [make_product(out_dir, start + timedelta(minutes=minutes * i), **kw) for i in range(n)]


class FakeDataStore:
    """A stand-in for the Data Store (same search/entries/fetch interface) over generated zips,
    that counts the entries fetched."""

    def __init__(self, zips):
        from .sources import LocalSource

        self._src = LocalSource(zips)
        self.fetched: list[str] = []
        for p in self._src.products:
            orig = p.fetch

            def fetch(entry, dest, _orig=orig):
                self.fetched.append(entry)
                return _orig(entry, dest)

            p.fetch = fetch

    def search(self, start, end):
        return self._src.search(start, end)
