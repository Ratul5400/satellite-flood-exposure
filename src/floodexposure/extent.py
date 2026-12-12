"""Flood extent from water masks, and floodwater depth from extent and terrain."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .grid import Grid, GridError

_FOUR = ((-1, 0), (0, -1), (0, 1), (1, 0))
_EIGHT = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def label_patches(mask: np.ndarray, connectivity: int = 8) -> Tuple[np.ndarray, int]:
    """Number each connected patch of True cells from 1. Returns (labels, count)."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = np.asarray(mask, dtype=bool)
    nrows, ncols = mask.shape
    neighbours = _FOUR if connectivity == 4 else _EIGHT
    labels = np.zeros(mask.shape, dtype=int)
    count = 0
    for r, c in zip(*np.nonzero(mask)):
        if labels[r, c]:
            continue
        count += 1
        labels[r, c] = count
        stack = [(int(r), int(c))]
        while stack:
            cr, cc = stack.pop()
            for dr, dc in neighbours:
                rr, c2 = cr + dr, cc + dc
                if 0 <= rr < nrows and 0 <= c2 < ncols and mask[rr, c2] and not labels[rr, c2]:
                    labels[rr, c2] = count
                    stack.append((rr, c2))
    return labels, count


def remove_small_patches(mask: np.ndarray, min_cells: int, connectivity: int = 8) -> np.ndarray:
    """Drop connected patches with fewer than min_cells cells."""
    if min_cells <= 1:
        return np.asarray(mask, dtype=bool).copy()
    labels, count = label_patches(mask, connectivity)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= min_cells
    keep[0] = False
    return keep[labels]


def flood_extent(
    post_water: np.ndarray,
    post_observed: np.ndarray,
    pre_water: Optional[np.ndarray] = None,
    min_cells: int = 1,
) -> np.ndarray:
    """Flood map: 1 flooded, 0 not flooded, NaN not observed.

    Flooded means water after the event that was not water before it. Without
    a pre-event mask, all post-event water is returned, rivers and lakes
    included. Patches smaller than min_cells are treated as noise.
    """
    post_water = np.asarray(post_water, dtype=bool)
    flooded = post_water if pre_water is None else post_water & ~np.asarray(pre_water, dtype=bool)
    flooded = remove_small_patches(flooded, min_cells)
    return np.where(np.asarray(post_observed, dtype=bool), flooded.astype("float64"), np.nan)


def flood_depth(dem: Grid, water: np.ndarray, percentile: float = 50.0, connectivity: int = 8) -> np.ndarray:
    """Estimate floodwater depth from a water mask and an elevation model.

    For each connected patch of water, the water surface is taken as the
    given percentile of the ground elevation along the patch's edge, and depth
    is that surface minus the ground, floored at zero. The idea follows the
    Floodwater Depth Estimation Tool of Cohen et al. (2018), simplified to one
    flat water surface per patch. On a long reach of river the surface slopes
    and one level per patch is too coarse; split the mask into reaches first.

    Pass the full water mask (flood and permanent water together) so that the
    edge of each patch is a real shoreline. Depth is NaN where the terrain is
    NoData and 0 outside the water.
    """
    water = np.asarray(water, dtype=bool)
    if water.shape != dem.z.shape:
        raise GridError("water mask and elevation grid differ in shape")
    labels, count = label_patches(water, connectivity)
    padded = np.pad(water, 1, constant_values=True)   # the grid edge is not a shoreline
    edge = np.zeros(water.shape, dtype=bool)
    nrows, ncols = water.shape
    for dr, dc in _FOUR:
        edge |= ~padded[1 + dr : 1 + dr + nrows, 1 + dc : 1 + dc + ncols]
    edge &= water & ~np.isnan(dem.z)

    depth = np.zeros(water.shape)
    for patch in range(1, count + 1):
        cells = labels == patch
        shoreline = dem.z[cells & edge]
        if shoreline.size == 0:
            ground = dem.z[cells]
            ground = ground[~np.isnan(ground)]
            if ground.size == 0:
                continue
            surface = ground.max()
        else:
            surface = np.percentile(shoreline, percentile)
        depth[cells] = np.maximum(surface - dem.z[cells], 0.0)
    return np.where(water & np.isnan(dem.z), np.nan, depth)
