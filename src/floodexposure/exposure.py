"""Exposure of a pipeline route to a mapped flood."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .corridor import Event, corridor_sample, to_events
from .grid import Grid

FLOODED = "FLOODED"
NOT_FLOODED = "NOT_FLOODED"
NOT_OBSERVED = "NOT_OBSERVED"


@dataclass
class RouteExposure:
    route_id: str
    length: float
    flooded_length: float
    not_observed_length: float
    longest_flooded_run: float
    max_depth: Optional[float]
    events: List[Event] = field(default_factory=list)

    @property
    def flooded_share_of_observed(self) -> Optional[float]:
        observed = self.length - self.not_observed_length
        return self.flooded_length / observed if observed > 0 else None


def route_exposure(
    route_id: str,
    flood: Grid,
    vertices: Sequence[Sequence[float]],
    step: float,
    half_width: float = 0.0,
    depth: Optional[Grid] = None,
) -> RouteExposure:
    """Lengths of a route that are flooded, not flooded and not observed.

    flood is a grid of 1 (flooded), 0 (not flooded) and NaN (not observed),
    as returned by extent.flood_extent. With half_width > 0 a station counts
    as flooded if any cell across the corridor is flooded, and as not observed
    only if no cell across the corridor was observed. depth, if given, is a
    grid of floodwater depth; its maximum within the corridor is reported.

    The route and the grids must share one projected coordinate system.
    """
    m, value = corridor_sample(flood, vertices, step, half_width, "max", "nearest")
    labels = [NOT_OBSERVED if np.isnan(v) else (FLOODED if v > 0 else NOT_FLOODED) for v in value]
    events = to_events(route_id, m, labels)
    lengths = {FLOODED: 0.0, NOT_FLOODED: 0.0, NOT_OBSERVED: 0.0}
    longest = 0.0
    for _, a, b, label in events:
        lengths[label] += b - a
        if label == FLOODED:
            longest = max(longest, b - a)
    max_depth = None
    if depth is not None:
        _, d = corridor_sample(depth, vertices, step, half_width, "max", "nearest")
        if np.any(np.isfinite(d)):
            max_depth = float(np.nanmax(d))
    return RouteExposure(
        route_id=route_id,
        length=float(m[-1] - m[0]),
        flooded_length=lengths[FLOODED],
        not_observed_length=lengths[NOT_OBSERVED],
        longest_flooded_run=longest,
        max_depth=max_depth,
        events=events,
    )
