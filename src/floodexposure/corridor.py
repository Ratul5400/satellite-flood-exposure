"""Sample rasters along a pipeline centerline and its right-of-way.

The output is a table of stations (distance along the line) with one value
each, and optionally a list of linear events (route, from, to, class) that a
dynamic-segmentation tool can overlay with other layers.
"""

from __future__ import annotations

import csv
from typing import List, Sequence, Tuple

import numpy as np

from .grid import Grid

Event = Tuple[str, float, float, str]

_STATS = {"max": np.nanmax, "min": np.nanmin, "mean": np.nanmean}


def stations(vertices: Sequence[Sequence[float]], step: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points every `step` along a polyline, plus its end point.

    Returns (m, x, y, tx, ty): distance along the line, coordinates, and the
    unit tangent at each station.
    """
    xy = np.asarray(vertices, dtype="float64")[:, :2]
    if len(xy) < 2 or step <= 0:
        raise ValueError("need at least two vertices and a positive step")
    seg = np.diff(xy, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    if np.any(seg_len == 0):
        raise ValueError("centerline has repeated vertices")
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    m = np.arange(0.0, total, step)
    if total - m[-1] > 1e-9:
        m = np.append(m, total)
    index = np.clip(np.searchsorted(cum, m, side="right") - 1, 0, len(seg) - 1)
    frac = (m - cum[index]) / seg_len[index]
    x = xy[index, 0] + frac * seg[index, 0]
    y = xy[index, 1] + frac * seg[index, 1]
    return m, x, y, seg[index, 0] / seg_len[index], seg[index, 1] / seg_len[index]


def corridor_sample(
    grid: Grid,
    vertices: Sequence[Sequence[float]],
    step: float,
    half_width: float = 0.0,
    stat: str = "max",
    method: str = "bilinear",
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a raster along a centerline.

    With half_width = 0 the raster is read on the line. Otherwise each station
    is summarised across the corridor: the raster is read at points spaced one
    cell apart on a line perpendicular to the pipe, from half_width on one
    side to half_width on the other, and reduced with stat ("max", "min" or
    "mean"). Returns (m, value). A station with no data gives NaN.
    """
    if stat not in _STATS:
        raise ValueError(f"stat must be one of {sorted(_STATS)}")
    m, x, y, tx, ty = stations(vertices, step)
    if half_width <= 0:
        return m, grid.sample(x, y, method)
    count = max(1, int(np.ceil(half_width / grid.cellsize)))
    offsets = np.linspace(-half_width, half_width, 2 * count + 1)
    px = x[:, None] - ty[:, None] * offsets[None, :]
    py = y[:, None] + tx[:, None] * offsets[None, :]
    values = grid.sample(px.ravel(), py.ravel(), method).reshape(px.shape)
    empty = np.all(np.isnan(values), axis=1)
    values[empty, 0] = 0.0
    return m, np.where(empty, np.nan, _STATS[stat](values, axis=1))


def to_events(route_id: str, m: np.ndarray, labels: Sequence[str]) -> List[Event]:
    """Join consecutive stations with the same label into linear events.

    Each station stands for the stretch reaching halfway to its neighbours,
    so event boundaries fall midway between stations.
    """
    m = np.asarray(m, dtype="float64")
    if len(m) != len(labels) or len(m) < 2:
        raise ValueError("need one label per station and at least two stations")
    edges = np.concatenate([[m[0]], (m[:-1] + m[1:]) / 2.0, [m[-1]]])
    events: List[Event] = []
    start = 0
    for k in range(1, len(labels) + 1):
        if k == len(labels) or labels[k] != labels[start]:
            if edges[k] > edges[start]:
                events.append((route_id, float(edges[start]), float(edges[k]), labels[start]))
            start = k
    return events


def write_events_csv(path, events: Sequence[Event], value_field: str = "value") -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["route_id", "from_m", "to_m", value_field])
        for route_id, a, b, value in events:
            writer.writerow([route_id, f"{a:.2f}", f"{b:.2f}", value])
