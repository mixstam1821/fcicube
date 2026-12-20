"""STAC metadata: a Collection describing the cube (datacube extension, Zarr asset) and Items for
exported COGs. Plain JSON, no extra dependency; readable by pystac, STAC browsers and catalogues."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .channels import CHANNELS
from .cube import Cube

STAC_VERSION = "1.1.0"
EXT_DATACUBE = "https://stac-extensions.github.io/datacube/v2.2.0/schema.json"
EXT_EO = "https://stac-extensions.github.io/eo/v2.0.0/schema.json"
EXT_PROJ = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"


def _iso(t) -> str:
    return np.datetime_as_string(np.datetime64(t, "s")) + "Z" if not isinstance(t, str) else t


def collection(cube: Cube, href: str | None = None, collection_id: str | None = None) -> dict:
    """A STAC Collection for the cube."""
    cfg = cube.config
    a = cube.available()
    idx = np.flatnonzero(a)
    t0 = cfg.time_of(int(idx[0])).isoformat().replace("+00:00", "Z") if idx.size else cfg.start
    t1 = cfg.time_of(int(idx[-1])).isoformat().replace("+00:00", "Z") if idx.size else None
    dims, variables = {}, {}
    dims["time"] = {"type": "temporal", "extent": [t0, t1], "step": f"PT{cfg.cycle_minutes}M"}
    for g in cfg.groups():
        if not cube.initialized(g):
            continue
        grp = cube.root[g]
        x, y = grp["x"][:], grp["y"][:]
        geos = cube.geos()
        dims[f"x_{g}"] = {"type": "spatial", "axis": "x", "extent": [float(x.min()), float(x.max())], "step": float(x[1] - x[0]),
                          "unit": "rad (scan angle)", "reference_system": geos.proj4}
        dims[f"y_{g}"] = {"type": "spatial", "axis": "y", "extent": [float(y.min()), float(y.max())], "step": float(y[1] - y[0]),
                          "unit": "rad (scan angle)", "reference_system": geos.proj4}
        for ch in cfg.channels_of(g):
            c = CHANNELS[ch]
            variables[f"{g}/{ch}"] = {"type": "data", "dimensions": ["time", f"y_{g}", f"x_{g}"], "unit": "mW m-2 sr-1 (cm-1)-1",
                                      "description": f"{ch} ({c.wavelength} µm) effective radiance; {c.quantity} via fcicube.calibrate"}
    bands = [{"name": ch, "eo:center_wavelength": CHANNELS[ch].wavelength} for ch in cfg.channels]
    cid = collection_id or f"fcicube-{Path(cube.path).stem}"
    return {
        "type": "Collection", "stac_version": STAC_VERSION, "stac_extensions": [EXT_DATACUBE, EXT_EO],
        "id": cid, "title": f"MTG FCI L1c datacube {cid}",
        "description": f"MTG FCI Level-1c FDHSI radiances over {cfg.bbox}, every {cfg.cycle_minutes} minutes, on the native "
                       f"geostationary grid, as a sharded Zarr v3 store. Built with fcicube {__version__}.",
        "license": "other", "keywords": ["MTG", "FCI", "Meteosat", "EUMETSAT", "geostationary", "zarr", "datacube"],
        "providers": [{"name": "EUMETSAT", "roles": ["producer", "licensor"], "url": "https://www.eumetsat.int"},
                      {"name": "fcicube", "roles": ["processor"]}],
        "extent": {"spatial": {"bbox": [cfg.bbox]}, "temporal": {"interval": [[t0, t1]]}},
        "summaries": {"platform": ["mtg-i1"], "instruments": ["fci"], "bands": bands, "available_slots": [int(idx.size)]},
        "cube:dimensions": dims, "cube:variables": variables,
        "assets": {"zarr": {"href": href or cube.url, "type": "application/vnd.zarr; version=3", "title": "Zarr v3 datacube",
                            "roles": ["data", "zarr"], "description": "open with fcicube.open_cube(...) or xarray.open_zarr(..., group='2km')"}},
        "links": [{"rel": "license", "href": "https://www.eumetsat.int/eumetsat-data-licensing", "title": "EUMETSAT data licensing"}],
    }


def cog_item(cog: str | Path, collection_id: str, href: str | None = None) -> dict:
    """A STAC Item for a COG written by export_cog."""
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(cog) as f:
        tags = f.tags()
        b = f.bounds
        bbox = list(transform_bounds(f.crs, "EPSG:4326", *b, densify_pts=21))
        crs = f.crs
        shape = [f.height, f.width]
        tr = list(f.transform)[:6]
    t = tags.get("time")
    ch = tags.get("channel", "")
    w, s, e, n = bbox
    proj = {"proj:code": crs.to_string() if crs.to_epsg() else None, "proj:wkt2": None if crs.to_epsg() else crs.to_wkt(), "proj:shape": shape, "proj:transform": tr}
    return {
        "type": "Feature", "stac_version": STAC_VERSION, "stac_extensions": [EXT_EO, EXT_PROJ],
        "id": Path(cog).stem, "collection": collection_id,
        "bbox": bbox, "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "properties": {"datetime": t, "platform": "mtg-i1", "instruments": ["fci"], "fcicube:quantity": tags.get("quantity"),
                       "bands": [{"name": ch, "eo:center_wavelength": CHANNELS[ch].wavelength if ch in CHANNELS else None}],
                       **{k: v for k, v in proj.items() if v is not None},
                       "created": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "assets": {"data": {"href": href or str(cog), "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                            "roles": ["data"], "title": f"{ch} {tags.get('quantity', '')} [{tags.get('units', '')}]"}},
        "links": [{"rel": "collection", "href": "./collection.json"}],
    }


def write_catalog(cube: Cube, out_dir: str | Path, cogs: list | None = None, zarr_href: str | None = None) -> Path:
    """Writes collection.json (+ one item per COG) to a folder."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    col = collection(cube, href=zarr_href)
    for c in cogs or []:
        it = cog_item(c, col["id"], href=str(Path(c).resolve()))
        (out / f"{it['id']}.json").write_text(json.dumps(it, indent=1))
        col["links"].append({"rel": "item", "href": f"./{it['id']}.json", "type": "application/geo+json"})
    col["links"] += [{"rel": "self", "href": str((out / 'collection.json').resolve())}]
    (out / "collection.json").write_text(json.dumps(col, indent=1))
    return out / "collection.json"
