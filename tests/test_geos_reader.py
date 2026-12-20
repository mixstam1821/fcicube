import numpy as np
import pytest

from fcicube.channels import resolve
from fcicube.geos import Geos
from fcicube.grid import DiscGrid, chunks_for_rows
from fcicube.reader import ChunkFile, ChunkName

REAL = ("W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY--DIS-NC4E_C_EUMT_20260620121225_IDPFI_OPE_"
        "20260620120000_20260620120957_N_JLS_C_0073_0012.nc")


def test_geos_matches_proj():
    pyproj = pytest.importorskip("pyproj")
    g = Geos()
    lon = np.array([0.0, 23.7, -45.0, 60.0, 10.0, -70.0])
    lat = np.array([0.0, 37.9, -30.0, 10.0, 70.0, 5.0])
    x, y = g.lonlat_to_scan(lon, lat)
    t = pyproj.Transformer.from_crs("EPSG:4326", g.proj4, always_xy=True)
    px, py = t.transform(lon, lat)
    assert np.allclose(x * g.h, px, atol=0.5) and np.allclose(y * g.h, py, atol=0.5)  # metres
    lo, la = g.scan_to_lonlat(x, y)
    assert np.allclose(lo, lon, atol=1e-9) and np.allclose(la, lat, atol=1e-9)
    assert x[1] > 0 and y[1] > 0 and x[2] < 0 and y[2] < 0                            # east / north positive
    assert np.isnan(g.lonlat_to_scan(120.0, 0.0)[0])                                  # behind the Earth
    assert np.isnan(g.scan_to_lonlat(0.2, 0.0)[0])                                    # off the disc


def test_scan_window_and_grid():
    g = Geos()
    xmin, ymin, xmax, ymax = g.scan_window((-12, 34, 32, 60))
    assert xmin < 0 < xmax and 0 < ymin < ymax
    assert g.scan_window((150, 0, 160, 10)) is None
    step = 2 * 0.1556 / 5568
    grid = DiscGrid.from_chunk(-0.1556 + step * (np.arange(5568) + 0.5), 0.0 + step * (np.arange(10) + 0.5), row0=2784, nrows_total=5568)
    w = grid.window((xmin, ymin, xmax, ymax))
    assert 0 < w.r0 < w.r1 <= 5568 and w.flip_rows and not w.flip_cols
    assert np.all(np.diff(w.y()) < 0) and np.all(np.diff(w.x()) > 0)                   # north-up, west -> east
    assert chunks_for_rows(0, 10, 100, 10) == [1, 2] and chunks_for_rows(95, 100, 100, 10) == [9, 10]


def test_names_and_channels():
    n = ChunkName.parse(REAL)
    assert (n.satellite, n.product, n.coverage, n.kind, n.cycle, n.chunk) == ("MTI1", "FDHSI", "FD", "BODY", 73, 12)
    assert n.start.isoformat() == "2026-06-20T12:00:00+00:00" and n.end.minute == 9
    assert ChunkName.parse("something.nc") is None
    assert resolve("ir_105,VIS_06") == ["vis_06", "ir_105"] and len(resolve("all")) == 16
    with pytest.raises(ValueError):
        resolve("vis_07")


def test_chunk_file(raw):
    import tempfile
    import zipfile

    z = sorted(raw.glob("*.zip"))[0]
    tmp = tempfile.mkdtemp()
    zipfile.ZipFile(z).extractall(tmp)
    from pathlib import Path

    f = sorted(Path(tmp).glob("*BODY*_0001.nc"))[0]
    with ChunkFile(f) as c:
        assert set(c.channels()) == {"vis_06", "nir_16", "ir_38", "ir_105", "wv_63"}
        m = c.channel("ir_105")
        assert m.row0 == 0 and m.ncols == 348 and m.fill == 65535 and {"wavenumber", "a", "b", "c1", "c2"} <= set(m.coeffs)
        assert m.y[0] < 0 and np.all(np.diff(m.x) > 0)               # chunk 1 is south; CGMS x west -> east
        assert "solar_irradiance" in c.channel("vis_06").coeffs
        assert 1.01 < c.earth_sun_distance() < 1.02
        assert c.projection().h == 35786400.0
        assert c.read_counts("ir_105", slice(0, 3), slice(100, 110)).shape == (3, 10)
        assert c.h5["data/ir_105/measured/effective_radiance"]._filters.get("32018")  # FCIDECOMP, as real files
