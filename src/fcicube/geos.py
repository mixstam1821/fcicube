"""Geostationary navigation (CGMS convention, sweep axis y), vectorised with NumPy.

Scan angles are in radians, east and north positive. The same formulas as fcirgb's Rust reader.
Map coordinates of the CF/PROJ ``geos`` projection are ``scan angle * perspective_point_height``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Geos:
    #: height of the satellite above the ellipsoid, metres
    h: float = 35786400.0
    #: semi-major / semi-minor axes, metres
    a: float = 6378137.0
    b: float = 6378137.0 * (1 - 1 / 298.257223563)
    #: longitude of the sub-satellite point, degrees
    lon0: float = 0.0

    @classmethod
    def from_attrs(cls, attrs: dict) -> "Geos":
        """From the attributes of FCI's ``data/mtg_geos_projection`` variable."""
        d = cls()
        g = lambda k, v: float(np.ravel(attrs[k])[0]) if k in attrs else v  # noqa: E731
        a = g("semi_major_axis", d.a)
        if "semi_minor_axis" in attrs:
            b = g("semi_minor_axis", d.b)
        else:
            rf = g("inverse_flattening", 298.257223563)
            b = a * (1 - 1 / rf) if rf else a
        return cls(h=g("perspective_point_height", d.h), a=a, b=b, lon0=g("longitude_of_projection_origin", d.lon0))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def proj4(self) -> str:
        return f"+proj=geos +h={self.h} +a={self.a} +b={self.b} +lon_0={self.lon0} +sweep=y +units=m +no_defs"

    def cf_attrs(self) -> dict:
        """CF grid-mapping attributes (for a ``crs`` variable)."""
        return {
            "grid_mapping_name": "geostationary",
            "perspective_point_height": self.h,
            "semi_major_axis": self.a,
            "semi_minor_axis": self.b,
            "longitude_of_projection_origin": self.lon0,
            "latitude_of_projection_origin": 0.0,
            "sweep_angle_axis": "y",
            "false_easting": 0.0,
            "false_northing": 0.0,
            "proj4": self.proj4,
            "crs_wkt": _wkt(self),
        }

    # ------------------------------------------------------------ forward / inverse
    def lonlat_to_scan(self, lon, lat):
        """Longitude/latitude (degrees) -> scan angles x, y (radians). NaN where not visible."""
        lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        phi = np.radians(lat)
        lam = np.radians(lon - self.lon0)
        phic = np.arctan((self.b**2 / self.a**2) * np.tan(phi))
        cphi, sphi = np.cos(phic), np.sin(phic)
        e2 = 1 - self.b**2 / self.a**2
        rl = self.b / np.sqrt(np.maximum(1 - e2 * cphi**2, 1e-18))
        hs = self.h + self.a
        r1 = hs - rl * cphi * np.cos(lam)
        r2 = -rl * cphi * np.sin(lam)
        r3 = -rl * sphi
        visible = (r1 * cphi * np.cos(lam) + r2 * cphi * np.sin(lam) + r3 * sphi) > 0
        rn = np.sqrt(r1**2 + r2**2 + r3**2)
        x = np.arctan2(-r2, r1)
        y = np.arcsin(np.clip(-r3 / rn, -1, 1))
        return np.where(visible, x, np.nan), np.where(visible, y, np.nan)

    def scan_to_lonlat(self, x, y):
        """Scan angles x, y (radians) -> longitude, latitude (degrees). NaN off the disc."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        hs = self.h + self.a
        sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
        ab = self.a**2 / self.b**2
        k = cy**2 + ab * sy**2
        t = hs * cx * cy
        disc = t**2 - k * (hs**2 - self.a**2)
        ok = disc >= 0
        sn = (t - np.sqrt(np.where(ok, disc, 0))) / k
        s1 = hs - sn * cx * cy
        s2 = sn * sx * cy
        s3 = sn * sy
        lat = np.degrees(np.arctan(ab * s3 / np.sqrt(s1**2 + s2**2)))
        lon = self.lon0 + np.degrees(np.arctan2(s2, s1))
        return np.where(ok, lon, np.nan), np.where(ok, lat, np.nan)

    def scan_window(self, bbox, samples: int = 64):
        """Smallest scan-angle rectangle (xmin, ymin, xmax, ymax) holding the visible part of a lon/lat
        box (W, S, E, N), sampled on a grid of points; None if no part is visible."""
        w, s, e, n = bbox
        if not (w < e and s < n):
            raise ValueError(f"bbox {bbox}: needs west < east and south < north")
        lon, lat = np.meshgrid(np.linspace(w, e, samples), np.linspace(s, n, samples))
        x, y = self.lonlat_to_scan(lon, lat)
        if np.all(np.isnan(x)):
            return None
        return float(np.nanmin(x)), float(np.nanmin(y)), float(np.nanmax(x)), float(np.nanmax(y))


def _wkt(g: Geos) -> str:
    rf = g.a / (g.a - g.b) if g.a != g.b else 0
    return (
        'PROJCRS["MTG FCI geostationary",BASEGEOGCRS["WGS 84",DATUM["unnamed",ELLIPSOID["unnamed",'
        f'{g.a},{rf:.9f}]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
        'CONVERSION["Geostationary Satellite (Sweep Y)",METHOD["Geostationary Satellite (Sweep Y)"],'
        f'PARAMETER["Longitude of natural origin",{g.lon0},ANGLEUNIT["degree",0.0174532925199433]],'
        f'PARAMETER["Satellite Height",{g.h},LENGTHUNIT["metre",1]],'
        'PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],'
        'CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]]]'
    )


MTG = Geos()
