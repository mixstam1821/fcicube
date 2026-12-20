"""Physical quantities from the cube's radiances: reflectance, brightness temperature, lon/lat.

Same formulas as fcirgb (and the FCI L1 Product User Guide):

* reflectance [%] = 100 · π · L · d² / E      (L radiance, d Earth-Sun distance in AU, E channel solar irradiance)
* brightness temperature [K] = c2·ν / (a · ln(1 + c1·ν³ / L)) − b / a
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from .channels import CHANNELS
from .geos import Geos


def reflectance(ds: xr.Dataset, channel: str) -> xr.DataArray:
    """Top-of-atmosphere reflectance in percent (not divided by the cosine of the solar zenith)."""
    c = CHANNELS[channel]
    if not c.solar:
        raise ValueError(f"{channel} is a thermal channel: use brightness_temperature")
    da = ds[channel]
    e = da.attrs["fci_coefficients"]["solar_irradiance"]
    d = ds["earth_sun_distance"]
    out = 100.0 * np.pi * da * d**2 / e
    out.attrs = {"long_name": f"{channel} TOA reflectance", "units": "%", "grid_mapping": "crs"}
    return out.rename(f"{channel}_reflectance")


def brightness_temperature(ds: xr.Dataset, channel: str) -> xr.DataArray:
    c = CHANNELS[channel]
    if c.solar:
        raise ValueError(f"{channel} is a solar channel: use reflectance")
    da = ds[channel]
    k = da.attrs["fci_coefficients"]
    nu, a, b, c1, c2 = k["wavenumber"], k["a"], k["b"], k["c1"], k["c2"]
    rad = da.where(da > 0)
    out = c2 * nu / (a * np.log1p(c1 * nu**3 / rad)) - b / a
    out.attrs = {"long_name": f"{channel} brightness temperature", "units": "K", "standard_name": "toa_brightness_temperature", "grid_mapping": "crs"}
    return out.rename(f"{channel}_bt")


def physical(ds: xr.Dataset, channel: str) -> xr.DataArray:
    """Reflectance (%) for solar channels, brightness temperature (K) for thermal ones."""
    return reflectance(ds, channel) if CHANNELS[channel].solar else brightness_temperature(ds, channel)


def geos_of(ds: xr.Dataset) -> Geos:
    a = ds["crs"].attrs
    return Geos(h=a["perspective_point_height"], a=a["semi_major_axis"], b=a["semi_minor_axis"], lon0=a["longitude_of_projection_origin"])


def add_lonlat(ds: xr.Dataset) -> xr.Dataset:
    """Adds 2-D ``lon`` / ``lat`` coordinates (degrees, NaN off the disc)."""
    xx, yy = np.meshgrid(ds.x.values, ds.y.values)
    lon, lat = geos_of(ds).scan_to_lonlat(xx, yy)
    return ds.assign_coords(lon=(("y", "x"), lon.astype("float32"), {"units": "degrees_east"}),
                            lat=(("y", "x"), lat.astype("float32"), {"units": "degrees_north"}))


def sel_lonlat(ds: xr.Dataset, lon: float, lat: float, **kw):
    """The pixel nearest to a lon/lat point (e.g. ``sel_lonlat(ds, 23.7, 37.98).ir_105``)."""
    x, y = geos_of(ds).lonlat_to_scan(lon, lat)
    if np.isnan(x):
        raise ValueError(f"({lon}, {lat}) is not visible from the satellite")
    return ds.sel(x=float(x), y=float(y), method="nearest", **kw)


def solar_zenith(ds: xr.Dataset, time) -> xr.DataArray:
    """Approximate solar zenith angle (degrees) for every pixel at a time (NOAA formulas, ~0.1°)."""
    import pandas as pd

    if "lon" not in ds.coords:
        ds = add_lonlat(ds)
    t = pd.Timestamp(time).tz_localize(None) if pd.Timestamp(time).tzinfo else pd.Timestamp(time)
    doy, hour = t.dayofyear, t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * ds.lon
    ha = np.radians(tst / 4 - 180)
    lat = np.radians(ds.lat)
    cz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    out = np.degrees(np.arccos(np.clip(cz, -1, 1)))
    out.attrs = {"long_name": "solar zenith angle", "units": "degree"}
    return out.rename("solar_zenith")
