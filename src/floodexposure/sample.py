"""A synthetic flood scene for examples and tests.

Generated from a random seed. It represents no real place, flood or image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .grid import Grid

RIVER_STAGE = 1.0      # elevation of the water surface before the event (m)
FLOOD_STAGE = 3.0      # elevation of the water surface during the event (m)


@dataclass
class Scene:
    dem: Grid
    pre: dict            # band name -> reflectance array before the event
    post: dict           # band name -> reflectance array during the event; NaN under cloud
    pre_sar_db: np.ndarray
    post_sar_db: np.ndarray
    true_flood: np.ndarray
    cloud: np.ndarray


def _bands(water: np.ndarray, rng: np.random.Generator) -> dict:
    def band(water_value: float, land_value: float) -> np.ndarray:
        return np.where(water, water_value, land_value) + rng.normal(0.0, 0.01, water.shape)

    return {"green": band(0.06, 0.08), "nir": band(0.02, 0.30), "swir": band(0.01, 0.20)}


def synthetic_scene(nrows: int = 100, ncols: int = 140, cellsize: float = 10.0, seed: int = 21) -> Scene:
    """A river in a broad valley, imaged before and during a flood, with a
    cloud over part of the post-event optical image."""
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:nrows, 0:ncols].astype("float64")
    y = (nrows - 1 - row) * cellsize
    x = col * cellsize
    channel_y = 0.5 * nrows * cellsize + 80.0 * np.sin(x / 260.0)
    distance = np.abs(y - channel_y)
    z = 0.012 * distance + 6.0 * (1 - np.exp(-((distance / 220.0) ** 2))) + rng.normal(0.0, 0.05, (nrows, ncols))
    dem = Grid(z, cellsize)

    river = z < RIVER_STAGE
    flooded = z < FLOOD_STAGE
    cloud = ((x - 1050.0) / 160.0) ** 2 + ((y - 520.0) / 120.0) ** 2 < 1.0

    pre = _bands(river, rng)
    post = _bands(flooded, rng)
    for name in post:
        post[name] = np.where(cloud, np.nan, post[name])

    pre_sar = np.where(river, -20.0, -9.0) + rng.normal(0.0, 0.8, (nrows, ncols))
    post_sar = np.where(flooded, -20.0, -9.0) + rng.normal(0.0, 0.8, (nrows, ncols))
    return Scene(dem, pre, post, pre_sar, post_sar, flooded & ~river, cloud)


def synthetic_route() -> List[Tuple[float, float]]:
    """A centerline that runs along the valley side, crosses the river and
    passes under the cloud."""
    return [(40.0, 900.0), (350.0, 760.0), (620.0, 430.0), (900.0, 380.0), (1150.0, 560.0), (1360.0, 700.0)]
