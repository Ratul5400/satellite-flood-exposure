"""Map a synthetic flood from before-and-after imagery and measure how much
of a synthetic route it reaches.

Run from the repository root:  python examples/run_example.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import floodexposure as fx  # noqa: E402
from floodexposure import sample  # noqa: E402

STEP_M = 10.0
HALF_WIDTH_M = 20.0


def report(title: str, result: fx.RouteExposure) -> None:
    share = result.flooded_share_of_observed
    print(f"\n{title}")
    print(f"  route length          {result.length:8.0f} m")
    print(f"  flooded               {result.flooded_length:8.0f} m"
          + (f"  ({share:.1%} of the observed length)" if share is not None else ""))
    print(f"  not observed          {result.not_observed_length:8.0f} m")
    print(f"  longest flooded run   {result.longest_flooded_run:8.0f} m")
    if result.max_depth is not None:
        print(f"  greatest depth        {result.max_depth:8.2f} m (estimated)")


def main() -> None:
    scene = sample.synthetic_scene()
    dem, route = scene.dem, sample.synthetic_route()
    cell_area = dem.cellsize**2
    print(f"Synthetic scene: {dem.nrows} x {dem.ncols} cells of {dem.cellsize:g} m; "
          f"{scene.cloud.mean():.1%} of the post-event image is under cloud")

    pre_water, _, _ = fx.water_mask(fx.mndwi(scene.pre["green"], scene.pre["swir"]))
    post_water, observed, _ = fx.water_mask(fx.mndwi(scene.post["green"], scene.post["swir"]))
    flood = fx.flood_extent(post_water, observed, pre_water, min_cells=4)
    print(f"Permanent water before the event: {pre_water.sum() * cell_area / 1e4:.1f} ha")
    print(f"Flooded (optical, MNDWI > 0):     {np.nansum(flood) * cell_area / 1e4:.1f} ha observed")

    depth = dem.like(fx.flood_depth(dem, post_water))
    optical = fx.route_exposure("SYN-001", dem.like(flood), route, STEP_M, HALF_WIDTH_M, depth)
    report("Optical imagery", optical)
    for _, a, b, label in optical.events:
        print(f"    {a:7.0f} to {b:7.0f} m  {label}")

    new_water, sar_observed = fx.sar_water_change(scene.pre_sar_db, scene.post_sar_db, min_drop_db=5.0, max_post_db=-15.0)
    sar_flood = fx.flood_extent(new_water, sar_observed, min_cells=4)
    radar = fx.route_exposure("SYN-001", dem.like(sar_flood), route, STEP_M, HALF_WIDTH_M)
    report("Radar backscatter change", radar)

    out = ROOT / "data" / "synthetic_flood_events.csv"
    fx.write_events_csv(out, optical.events, "flood_status")
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
