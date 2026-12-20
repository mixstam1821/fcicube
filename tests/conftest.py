from datetime import datetime, timezone
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pytest

from fcicube import testing
from fcicube.geos import Geos

T0 = datetime(2026, 6, 20, 10, 0, tzinfo=timezone.utc)
BBOX = (-12.0, 34.0, 32.0, 60.0)           # Europe
CHANS = ["vis_06", "nir_16", "ir_38", "ir_105", "wv_63"]
FACTOR, NCHUNKS = 16, 20                   # 348 x 348 px at "2 km", 20 body chunks


@pytest.fixture(scope="session")
def raw(tmp_path_factory) -> Path:
    """Four consecutive repeat cycles as Data Store-like zips."""
    d = tmp_path_factory.mktemp("raw")
    testing.make_series(d, T0, 4, factor=FACTOR, nchunks=NCHUNKS, channels=CHANS)
    return d


def full_disc(zip_or_dir, channel):
    """Independent reference: the whole disc of a channel as radiance, assembled from every chunk
    file with plain h5py (south at the bottom, CGMS x = -file x), plus its x/y scan angles."""
    import zipfile
    import tempfile

    p = Path(zip_or_dir)
    if p.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp())
        zipfile.ZipFile(p).extractall(tmp)
        p = tmp
    rows, ys, x = {}, {}, None
    for f in sorted(p.glob("*BODY*.nc")):
        with h5py.File(f) as h:
            g = h[f"data/{channel}/measured"]
            d = g["effective_radiance"]
            v = d[:].astype(float)
            v = np.where(v == 65535, np.nan, v * d.attrs["scale_factor"] + d.attrs["add_offset"])
            r0 = int(g["start_position_row"][()]) - 1
            yy = g["y"][:] * g["y"].attrs["scale_factor"] + g["y"].attrs["add_offset"]
            for i in range(v.shape[0]):
                rows[r0 + i] = v[i]
                ys[r0 + i] = yy[i]
            x = -(g["x"][:] * g["x"].attrs["scale_factor"] + g["x"].attrs["add_offset"])
    n = max(rows) + 1
    img = np.stack([rows[i] for i in range(n)])
    y = np.array([ys[i] for i in range(n)])
    return img, x, y


def reference_window(zip_path, channel, x_cube, y_cube):
    """The reference radiances at the cube's own x/y coordinates."""
    img, x, y = full_disc(zip_path, channel)
    ci = [int(np.argmin(np.abs(x - v))) for v in x_cube]
    ri = [int(np.argmin(np.abs(y - v))) for v in y_cube]
    assert np.allclose(x[ci], x_cube) and np.allclose(y[ri], y_cube)
    return img[np.ix_(ri, ci)]


GEOS = Geos()
