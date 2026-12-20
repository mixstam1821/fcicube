"""fcicube: MTG FCI Level-1c satellite data into analysis-ready, cloud-optimized Zarr v3 datacubes.

    import fcicube
    cube = fcicube.create_cube("europe.zarr", bbox=(-12, 34, 32, 60), channels=["vis_06", "ir_105"], start="2026-06-01")
    fcicube.ingest(cube, fcicube.DataStoreSource(), "2026-06-01T10:00", "2026-06-01T12:00")
    ds = fcicube.open_cube("europe.zarr")["2km"]           # xarray, lazy
    bt = fcicube.brightness_temperature(ds, "ir_105")
"""

__version__ = "0.1.0"

from .calibrate import add_lonlat, brightness_temperature, physical, reflectance, sel_lonlat, solar_zenith  # noqa: E402
from .channels import CHANNELS, DEFAULT_CHANNELS  # noqa: E402
from .cube import Cube, CubeConfig, utc  # noqa: E402
from .geos import Geos  # noqa: E402
from .sources import DataStoreSource, LocalSource  # noqa: E402


def create_cube(store: str, bbox, channels=None, start="2026-01-01T00:00:00Z", cycle_minutes: int = 10, chunk: int = 256, shard: int = 2048,
                storage_options: dict | None = None, exist_ok: bool = False) -> Cube:
    """Creates an (empty) cube; its grids are fixed by the first ingested product."""
    return Cube.create(store, CubeConfig(bbox=list(bbox), channels=channels, start=str(start), cycle_minutes=cycle_minutes, chunk=chunk, shard=shard),
                       storage_options, exist_ok=exist_ok)


def open_cube(store: str, storage_options: dict | None = None) -> dict:
    """The cube's groups as lazy xarray Datasets: {"1km": ds, "2km": ds}."""
    return Cube.open(store, storage_options).datasets()


def ingest(cube: Cube, source, start, end, **kw):
    """Ingests every product of ``source`` whose scan starts between start and end."""
    from .pipeline import ingest as _ingest

    return _ingest(cube, source, utc(start), utc(end), **kw)


__all__ = ["CHANNELS", "DEFAULT_CHANNELS", "Cube", "CubeConfig", "DataStoreSource", "Geos", "LocalSource", "__version__", "add_lonlat",
           "brightness_temperature", "create_cube", "ingest", "open_cube", "physical", "reflectance", "sel_lonlat", "solar_zenith"]
