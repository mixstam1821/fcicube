"""The full-disc grid of a channel group and the window of it that a cube covers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geos import Geos


@dataclass(frozen=True)
class DiscGrid:
    """Linear full-disc grid of one resolution: scan angle of global column c is ``x0 + dx*c``,
    of global row r (0 = first row of chunk 1) ``y0 + dy*r``. Derived from the chunk files."""

    x0: float
    dx: float
    ncols: int
    y0: float
    dy: float
    nrows: int

    @classmethod
    def from_chunk(cls, x: np.ndarray, y: np.ndarray, row0: int, nrows_total: int) -> "DiscGrid":
        dx = (x[-1] - x[0]) / (len(x) - 1)
        dy = (y[-1] - y[0]) / (len(y) - 1)
        return cls(x0=float(x[0]), dx=float(dx), ncols=len(x), y0=float(y[0] - dy * row0), dy=float(dy), nrows=nrows_total)

    def x(self, cols=None) -> np.ndarray:
        c = np.arange(self.ncols) if cols is None else np.asarray(cols)
        return self.x0 + self.dx * c

    def y(self, rows=None) -> np.ndarray:
        r = np.arange(self.nrows) if rows is None else np.asarray(rows)
        return self.y0 + self.dy * r

    def window(self, scan: tuple[float, float, float, float], margin: int = 2) -> "Window":
        """Rows/columns covering a scan-angle rectangle (xmin, ymin, xmax, ymax), plus a margin."""
        xmin, ymin, xmax, ymax = scan
        c = np.sort([(xmin - self.x0) / self.dx, (xmax - self.x0) / self.dx])
        r = np.sort([(ymin - self.y0) / self.dy, (ymax - self.y0) / self.dy])
        c0, c1 = max(0, int(np.floor(c[0])) - margin), min(self.ncols, int(np.ceil(c[1])) + 1 + margin)
        r0, r1 = max(0, int(np.floor(r[0])) - margin), min(self.nrows, int(np.ceil(r[1])) + 1 + margin)
        if c1 <= c0 or r1 <= r0:
            raise ValueError("the area does not overlap the disc")
        return Window(self, r0, r1, c0, c1)


@dataclass(frozen=True)
class Window:
    """A rectangle of a DiscGrid: global rows [r0, r1), columns [c0, c1). The cube stores it
    north-up and west-to-east, whatever the order of rows and columns in the files."""

    grid: DiscGrid
    r0: int
    r1: int
    c0: int
    c1: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.r1 - self.r0, self.c1 - self.c0)

    @property
    def flip_rows(self) -> bool:
        """True when global rows go south -> north (the cube's row 0 is the northernmost)."""
        return self.grid.dy > 0

    @property
    def flip_cols(self) -> bool:
        """True when global columns go east -> west (the cube's column 0 is the westernmost)."""
        return self.grid.dx < 0

    def y(self) -> np.ndarray:
        v = self.grid.y(np.arange(self.r0, self.r1))
        return v[::-1] if self.flip_rows else v

    def x(self) -> np.ndarray:
        v = self.grid.x(np.arange(self.c0, self.c1))
        return v[::-1] if self.flip_cols else v

    def orient(self, block: np.ndarray) -> np.ndarray:
        """Global-order block (rows r0..r1, cols c0..c1) -> cube order."""
        if self.flip_rows:
            block = block[::-1]
        if self.flip_cols:
            block = block[:, ::-1]
        return np.ascontiguousarray(block)

    def to_dict(self) -> dict:
        g = self.grid
        return {"r0": self.r0, "r1": self.r1, "c0": self.c0, "c1": self.c1,
                "grid": {"x0": g.x0, "dx": g.dx, "ncols": g.ncols, "y0": g.y0, "dy": g.dy, "nrows": g.nrows}}

    @classmethod
    def from_dict(cls, d: dict) -> "Window":
        return cls(DiscGrid(**d["grid"]), d["r0"], d["r1"], d["c0"], d["c1"])


def chunks_for_rows(r0: int, r1: int, nrows_total: int, nchunks: int, margin: int = 1) -> list[int]:
    """Body chunk numbers (1-based) that cover global rows [r0, r1), assuming chunks split the disc
    into equal row bands in order (as FCI does), plus ``margin`` chunks on each side for safety."""
    per = nrows_total / nchunks
    k0 = int(np.floor(r0 / per)) + 1 - margin
    k1 = int(np.floor((r1 - 1) / per)) + 1 + margin
    return list(range(max(1, k0), min(nchunks, k1) + 1))


def chunks_for_scan(ymin: float, ymax: float, nchunks: int, disc_extent: float = 0.15562, south_first: bool = True, margin: int = 1) -> list[int]:
    """Body chunks covering a band of north-south scan angles, before any file is read: FCI chunks
    are equal row bands from the south (chunk 1) to the north edge of the disc."""
    n = 10_000
    r = (np.array([ymin, ymax]) + disc_extent) / (2 * disc_extent) * n
    if not south_first:
        r = n - r[::-1]
    return chunks_for_rows(int(np.clip(np.floor(r.min()), 0, n - 1)), int(np.clip(np.ceil(r.max()), 1, n)), n, nchunks, margin)


def lonlat_grid(window: Window, geos: Geos):
    """Longitude and latitude (degrees) of every cube pixel, NaN off the disc."""
    xx, yy = np.meshgrid(window.x(), window.y())
    return geos.scan_to_lonlat(xx, yy)
