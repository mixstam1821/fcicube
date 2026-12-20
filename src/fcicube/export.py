"""Exports: Cloud-Optimized GeoTIFFs of single images, and a time-series-optimized copy (rechunk)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

from .calibrate import geos_of, physical
from .channels import CHANNELS
from .cube import Cube, utc


def _image(cube: Cube, channel: str, time, quantity: str):
    g = CHANNELS[channel].grid
    ds = cube.dataset(g)
    t = np.datetime64(utc(time).replace(tzinfo=None))
    i = int(np.argmin(np.abs(ds.time.values - t)))
    if abs(ds.time.values[i] - t) > np.timedelta64(cube.config.cycle_minutes * 30, "s"):
        raise ValueError(f"{utc(time).isoformat()} is outside the cube ({ds.time.values[0]} .. {ds.time.values[-1]})")
    if not cube.available()[i]:
        raise ValueError(f"no data at {ds.time.values[i]} (slot {i} not ingested)")
    one = ds.isel(time=i)
    da = one[channel] if quantity == "radiance" else physical(one, channel)
    return ds, da, ds.time.values[i]


def export_cog(cube: Cube, channel: str, time, out: str | Path, quantity: str = "physical", reproject: str | None = None,
               resolution: float | None = None, overviews: bool = True) -> Path:
    """Writes one channel at one time as a Cloud-Optimized GeoTIFF.

    quantity: "physical" (reflectance % / brightness temperature K) or "radiance".
    reproject: None keeps the native geostationary grid (no resampling); "EPSG:4326" (or any CRS
    rasterio knows) resamples bilinearly, at ``resolution`` (target CRS units) if given.
    """
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, calculate_default_transform, reproject as rio_reproject

    ds, da, t = _image(cube, channel, time, quantity)
    geos = geos_of(ds)
    h = geos.h
    x, y = ds.x.values * h, ds.y.values * h  # metres in the geos projection
    dx, dy = x[1] - x[0], y[1] - y[0]
    transform = Affine(dx, 0, x[0] - dx / 2, 0, dy, y[0] - dy / 2)
    src_crs = CRS.from_proj4(geos.proj4)
    data = da.values.astype("float32")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tags = {"channel": channel, "time": str(t)[:19] + "Z", "quantity": da.attrs.get("long_name", quantity), "units": da.attrs.get("units", ""),
            "source": "EUMETSAT MTG FCI L1c via fcicube"}
    profile = {"driver": "COG", "dtype": "float32", "count": 1, "nodata": np.nan, "compress": "DEFLATE", "predictor": 3,
               "blocksize": 512, "overviews": "AUTO" if overviews else "NONE", "resampling": "AVERAGE"}
    if reproject:
        dst_crs = CRS.from_user_input(reproject)
        kw = {"resolution": resolution} if resolution else {}
        tr, w, hgt = calculate_default_transform(src_crs, dst_crs, data.shape[1], data.shape[0], *_bounds(x, y, dx, dy), **kw)
        dst = np.full((hgt, w), np.nan, "float32")
        rio_reproject(data, dst, src_transform=transform, src_crs=src_crs, dst_transform=tr, dst_crs=dst_crs,
                      resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
        data, transform, crs = dst, tr, dst_crs
    else:
        crs = src_crs
    with rasterio.open(out, "w", width=data.shape[1], height=data.shape[0], crs=crs, transform=transform, **profile) as f:
        f.write(data, 1)
        f.update_tags(**tags)
        f.set_band_description(1, f"{channel} {tags['quantity']} [{tags['units']}]")
    return out


def _bounds(x, y, dx, dy):
    return (min(x[0], x[-1]) - abs(dx) / 2, min(y[0], y[-1]) - abs(dy) / 2, max(x[0], x[-1]) + abs(dx) / 2, max(y[0], y[-1]) + abs(dy) / 2)


def rechunk(cube: Cube, target: str, time_chunk: int = 144, space_chunk: int = 64, storage_options: dict | None = None,
            start=None, end=None, tile: int = 256, progress=None) -> str:
    """Writes a time-series-optimized copy: chunks (time_chunk, space_chunk, space_chunk), so a
    pixel's history is a few objects instead of one per slot. Reads the source tile by tile (all
    times of a ``tile`` x ``tile`` block at once), so memory stays bounded."""
    cfg = cube.config
    a = cube.available()
    s0 = cfg.slot_of(utc(start)) if start else 0
    s1 = cfg.slot_of(utc(end)) + 1 if end else len(a)
    s1 = min(s1, len(a))
    if s1 <= s0:
        raise ValueError("no slots in the time range")
    n = s1 - s0
    fs_opts = storage_options or {}
    store = zarr.storage.LocalStore(target) if "://" not in target else zarr.storage.FsspecStore.from_url(target, storage_options=fs_opts)
    root = zarr.open_group(store=store, mode="w", zarr_format=3)
    root.attrs.update(dict(cube.root.attrs) | {"fcicube_rechunked": {"from": cube.url, "slots": [s0, s1], "time_chunk": time_chunk,
                                                                       "space_chunk": space_chunk, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}})
    for gname in cfg.groups():
        if not cube.initialized(gname):
            continue
        src = cube.root[gname]
        dst = root.create_group(gname, attributes=dict(src.attrs))
        for name, arr in src.arrays():
            dims = list(arr.metadata.dimension_names or [])
            attrs = dict(arr.attrs)
            if dims[:1] == ["time"] and arr.ndim == 3:
                t, hh, ww = n, arr.shape[1], arr.shape[2]
                tc, sc = min(time_chunk, t), min(space_chunk, hh, ww)
                out = dst.create_array(name, shape=(t, hh, ww), chunks=(tc, sc, sc), dtype=arr.dtype, fill_value=arr.fill_value,
                                       compressors=ZstdCodec(level=3), dimension_names=dims, attributes=attrs)
                for r in range(0, hh, tile):
                    for c in range(0, ww, tile):
                        out[:, r:r + tile, c:c + tile] = arr[s0:s1, r:r + tile, c:c + tile]
                        if progress:
                            progress(f"{gname}/{name} rows {r}-{min(r + tile, hh)} cols {c}-{min(c + tile, ww)}")
            elif dims[:1] == ["time"]:
                out = dst.create_array(name, shape=(n,), chunks=(min(n, 4096),), dtype=arr.dtype, fill_value=arr.fill_value, dimension_names=dims, attributes=attrs)
                out[:] = arr[s0:s1]
            else:
                out = dst.create_array(name, shape=arr.shape, chunks=arr.shape or (), dtype=arr.dtype, fill_value=arr.fill_value,
                                       dimension_names=dims or None, attributes=attrs)
                out[...] = arr[...]
        if "time" in dst:
            dst["time"][:] = (np.arange(s0, s1) * cfg.cycle_minutes).astype("int64")
    zarr.consolidate_metadata(store)
    return target
