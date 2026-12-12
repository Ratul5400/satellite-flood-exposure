"""Open-water detection from optical and radar satellite imagery.

Optical indices (surface reflectance bands):

    NDWI  = (green - NIR)  / (green + NIR)     McFeeters (1996)
    MNDWI = (green - SWIR) / (green + SWIR)    Xu (2006)

Water is conventionally taken as index > 0. A scene-specific threshold can be
found with Otsu's method (1979), which is meaningful only when the scene
contains both water and land in fair proportion.

    Sentinel-2:   green B3, NIR B8, SWIR B11
    Landsat 8/9:  green B3, NIR B5, SWIR B6

Radar: calm open water returns little energy to a side-looking radar, so
newly flooded ground shows as a drop in backscatter between a pre-event and a
post-event image.

Cells that were not observed (cloud, shadow, NoData) must be NaN in the input
bands. They stay "not observed" in every product and are never counted as dry.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), NaN where either band is NaN or the sum is zero."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    total = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total != 0, (a - b) / total, np.nan)


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return normalized_difference(green, nir)


def mndwi(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    return normalized_difference(green, swir)


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """The threshold that best separates the values into two classes."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0 or v.min() == v.max():
        raise ValueError("need values that are not all equal")
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(hist).astype("float64")
    above = v.size - below
    weighted = np.cumsum(hist * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_below = weighted / below
        mean_above = (weighted[-1] - weighted) / above
        between = np.where((below > 0) & (above > 0), below * above * (mean_below - mean_above) ** 2, -1.0)
    # Across an empty gap between two groups every threshold scores the same;
    # take the middle of that plateau, not its lower end.
    best = np.nonzero(between >= between.max() * (1 - 1e-12))[0]
    return float((edges[best[0] + 1] + edges[best[-1] + 1]) / 2)


def water_mask(index: np.ndarray, threshold: Union[float, str] = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Classify a water index.

    threshold is a number, or "otsu" to derive one from the scene. Returns
    (water, observed, threshold used); water is False where not observed.
    """
    index = np.asarray(index, dtype="float64")
    observed = np.isfinite(index)
    used = otsu_threshold(index) if threshold == "otsu" else float(threshold)
    return observed & (np.nan_to_num(index, nan=-np.inf) > used), observed, used


def sar_water_change(
    pre_db: np.ndarray,
    post_db: np.ndarray,
    min_drop_db: float = 3.0,
    max_post_db: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """New open water from two radar backscatter images in decibels.

    A cell is flagged where backscatter fell by at least min_drop_db and, if
    max_post_db is given, the post-event value is at or below it. Returns
    (new water, observed). The thresholds depend on sensor, polarisation and
    land cover and must be set for the scene; flooded vegetation and urban
    flooding raise backscatter and are not detected this way.
    """
    pre = np.asarray(pre_db, dtype="float64")
    post = np.asarray(post_db, dtype="float64")
    observed = np.isfinite(pre) & np.isfinite(post)
    drop = np.where(observed, pre - post, 0.0)
    flagged = observed & (drop >= min_drop_db)
    if max_post_db is not None:
        flagged &= np.where(observed, post, np.inf) <= max_post_db
    return flagged, observed
