"""A north-up raster grid with square cells, and its file formats.

Row 0 is the northern edge. NoData is held as NaN. Horizontal and vertical
units must be the same (for example metres and metres); the slope and
stability functions assume it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

PathLike = Union[str, Path]


class GridError(ValueError):
    """Raised when a raster cannot be read or two rasters do not line up."""


@dataclass
class Grid:
    """Elevation (or any other) values on a regular grid.

    xll and yll are the coordinates of the lower-left corner of the grid.
    """

    z: np.ndarray
    cellsize: float
    xll: float = 0.0
    yll: float = 0.0

    def __post_init__(self) -> None:
        self.z = np.asarray(self.z, dtype="float64")
        if self.z.ndim != 2 or min(self.z.shape) < 3:
            raise GridError("a grid needs two dimensions and at least 3 x 3 cells")
        if not self.cellsize > 0:
            raise GridError("cellsize must be positive")

    @property
    def nrows(self) -> int:
        return self.z.shape[0]

    @property
    def ncols(self) -> int:
        return self.z.shape[1]

    def like(self, values: np.ndarray) -> "Grid":
        """A grid with the same georeferencing and new values."""
        return Grid(values, self.cellsize, self.xll, self.yll)

    def aligned_with(self, other: "Grid") -> bool:
        return (
            self.z.shape == other.z.shape
            and abs(self.cellsize - other.cellsize) < 1e-9
            and abs(self.xll - other.xll) < 1e-6
            and abs(self.yll - other.yll) < 1e-6
        )

    def cell_center(self, row: int, col: int):
        x = self.xll + (col + 0.5) * self.cellsize
        y = self.yll + (self.nrows - row - 0.5) * self.cellsize
        return x, y

    def sample(self, x, y, method: str = "bilinear") -> np.ndarray:
        """Values at map coordinates. NaN outside the grid.

        method is "bilinear" or "nearest". Bilinear falls back to the nearest
        cell where a neighbouring cell is NoData.
        """
        x = np.atleast_1d(np.asarray(x, dtype="float64"))
        y = np.atleast_1d(np.asarray(y, dtype="float64"))
        col = (x - self.xll) / self.cellsize - 0.5
        row = (self.yll + self.nrows * self.cellsize - y) / self.cellsize - 0.5
        inside = (col >= -0.5) & (col <= self.ncols - 0.5) & (row >= -0.5) & (row <= self.nrows - 0.5)
        col = np.clip(np.where(inside, col, 0.0), 0.0, self.ncols - 1.0)
        row = np.clip(np.where(inside, row, 0.0), 0.0, self.nrows - 1.0)

        r_near = np.rint(row).astype(int)
        c_near = np.rint(col).astype(int)
        nearest = self.z[r_near, c_near]
        if method == "nearest":
            out = nearest
        elif method == "bilinear":
            r0 = np.minimum(np.floor(row).astype(int), self.nrows - 2)
            c0 = np.minimum(np.floor(col).astype(int), self.ncols - 2)
            fr, fc = row - r0, col - c0
            out = (
                self.z[r0, c0] * (1 - fr) * (1 - fc)
                + self.z[r0, c0 + 1] * (1 - fr) * fc
                + self.z[r0 + 1, c0] * fr * (1 - fc)
                + self.z[r0 + 1, c0 + 1] * fr * fc
            )
            out = np.where(np.isnan(out), nearest, out)
        else:
            raise GridError(f"unknown sampling method {method!r}")
        return np.where(inside, out, np.nan)


def read_ascii_grid(path: PathLike) -> Grid:
    """Read an Esri ASCII grid (.asc)."""
    header = {}
    with open(path, encoding="ascii") as handle:
        while len(header) < 6:
            position = handle.tell()
            line = handle.readline()
            parts = line.split()
            if len(parts) == 2 and parts[0][0].isalpha():
                header[parts[0].lower()] = float(parts[1])
            else:
                handle.seek(position)
                break
        values = np.loadtxt(handle, dtype="float64", ndmin=2)
    try:
        nrows, ncols, cellsize = int(header["nrows"]), int(header["ncols"]), header["cellsize"]
    except KeyError as exc:
        raise GridError(f"{path}: missing header field {exc}") from exc
    if values.size != nrows * ncols:
        raise GridError(f"{path}: expected {nrows * ncols} values, found {values.size}")
    z = values.reshape(nrows, ncols)
    if "nodata_value" in header:
        z = np.where(z == header["nodata_value"], np.nan, z)
    if "xllcenter" in header:
        xll, yll = header["xllcenter"] - cellsize / 2, header["yllcenter"] - cellsize / 2
    else:
        xll, yll = header.get("xllcorner", 0.0), header.get("yllcorner", 0.0)
    return Grid(z, cellsize, xll, yll)


def write_ascii_grid(path: PathLike, grid: Grid, nodata: float = -9999.0, fmt: str = "%.4f") -> None:
    """Write an Esri ASCII grid (.asc)."""
    header = (
        f"ncols {grid.ncols}\nnrows {grid.nrows}\n"
        f"xllcorner {grid.xll:.6f}\nyllcorner {grid.yll:.6f}\n"
        f"cellsize {grid.cellsize:.6f}\nNODATA_value {nodata:g}"
    )
    np.savetxt(path, np.where(np.isnan(grid.z), nodata, grid.z), fmt=fmt, header=header, comments="")


def read_geotiff(path: PathLike, band: int = 1) -> Grid:
    """Read one band of a north-up GeoTIFF with square cells. Needs rasterio."""
    import rasterio

    with rasterio.open(path) as src:
        t = src.transform
        if abs(t.b) > 1e-12 or abs(t.d) > 1e-12 or t.e >= 0:
            raise GridError(f"{path}: raster is rotated or not north-up")
        if abs(abs(t.a) - abs(t.e)) > 1e-9 * abs(t.a):
            raise GridError(f"{path}: cells are not square; resample first")
        z = src.read(band).astype("float64")
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        return Grid(z, abs(t.a), src.bounds.left, src.bounds.bottom)


def write_geotiff(path: PathLike, grid: Grid, crs: Optional[str] = None, nodata: float = -9999.0) -> None:
    """Write a single-band float GeoTIFF. Needs rasterio."""
    import rasterio
    from rasterio.transform import from_origin

    transform = from_origin(grid.xll, grid.yll + grid.nrows * grid.cellsize, grid.cellsize, grid.cellsize)
    profile = dict(
        driver="GTiff", height=grid.nrows, width=grid.ncols, count=1,
        dtype="float32", transform=transform, nodata=nodata, crs=crs,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.where(np.isnan(grid.z), nodata, grid.z).astype("float32"), 1)
