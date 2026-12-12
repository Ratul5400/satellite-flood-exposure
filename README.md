# satellite-flood-exposure

Flood extent from before-and-after satellite imagery, floodwater depth from
that extent and a LiDAR elevation model, and the length of a gas pipeline
route that the flood reached.

> **Status: initial scaffold, version 0.1.0.** The example scene is
> synthetic. See "What is not here" before relying on any output.

## What it does

Flooding can expose, undermine or float a buried pipeline. The transmission
integrity rule names floods among the outside forces an operator must address
(49 CFR 192.935(b)(2)), and the distribution rule lists natural forces among
the threats to evaluate (49 CFR 192.1007(b)). Regulatory flood maps show
where a flood of a given probability is expected. Satellite imagery shows
where water actually was after a particular event. This package works with
the second kind of evidence.

| Module | What it provides |
|---|---|
| `floodexposure.water` | NDWI (McFeeters 1996) and MNDWI (Xu 2006) water indices, Otsu thresholding, and new-water detection from radar backscatter change |
| `floodexposure.extent` | Flood extent as post-event water that was not water before; removal of small patches; a simplified floodwater-depth estimate from extent and terrain (after Cohen et al. 2018) |
| `floodexposure.exposure` | Flooded, not-flooded and not-observed lengths of a route, the longest flooded run, the greatest estimated depth, and linear events |
| `floodexposure.corridor`, `grid` | Raster sampling along a centerline and across a right-of-way; Esri ASCII grids, and GeoTIFF through `rasterio` if installed |

One rule runs through all of it: **a cell that was not observed is never
counted as dry.** Cloud, shadow and NoData stay `NOT_OBSERVED` from the bands
to the route summary, and the flooded share is reported against the observed
length only. The example shows why it matters: the optical image misses a
stretch under cloud that the radar image sees.

## Quick start

Python 3.9 or later with `numpy`. `rasterio` is optional and needed only for
GeoTIFF files.

```
python examples/run_example.py
python -m unittest discover -s tests
```

```python
import floodexposure as fx

green_pre, swir_pre = fx.read_geotiff("pre_B03.tif"), fx.read_geotiff("pre_B11.tif")
green_post, swir_post = fx.read_geotiff("post_B03.tif"), fx.read_geotiff("post_B11.tif")
dem = fx.read_geotiff("dem.tif")                     # same grid as the imagery

pre_water, _, _ = fx.water_mask(fx.mndwi(green_pre.z, swir_pre.z))
post_water, observed, _ = fx.water_mask(fx.mndwi(green_post.z, swir_post.z))
flood = fx.flood_extent(post_water, observed, pre_water, min_cells=4)
depth = fx.flood_depth(dem, post_water)

result = fx.route_exposure("R1", dem.like(flood), centerline_xy, step=10.0, half_width=20.0, depth=dem.like(depth))
fx.write_events_csv("flood_events.csv", result.events, "flood_status")
```

The events file has the columns `route_id, from_m, to_m, flood_status` and can
be overlaid with other layers by a dynamic-segmentation tool.

## Input

Surface-reflectance bands and an elevation model resampled to one grid, in a
projected coordinate system, with cloud and shadow already set to NoData.
For Sentinel-2 use B3 (green), B8 (NIR) and B11 (SWIR); for Landsat 8 and 9
use B3, B5 and B6. Radar input is calibrated backscatter in decibels.

## What is not here

- **No real imagery and no operator data.** `floodexposure.sample` builds its
  scene from a random seed.
- **No image download, cloud masking, resampling or radar preprocessing.**
  Prepare the imagery with the provider's tools first.
- **No flood under vegetation or between buildings.** Open-water indices and
  the backscatter-drop rule do not detect it.
- **No scour, buoyancy or depth-of-cover calculation.** The package reports
  where water was, not what it did to the pipe.
- **No validation against surveyed high-water marks or pipeline damage.**
  TODO(author): describe any validation you carry out, with the data source.

## Limits

A satellite image records one moment. If it was taken after the peak, the
mapped extent is smaller than the flood. The depth estimate assumes one flat
water surface per connected patch, which is too coarse on a long, sloping
reach of river; it is an indication, not a hydraulic result. Radar thresholds
depend on sensor, polarisation and land cover and must be set for each scene.
The package does not show that a program complies with 49 CFR Part 192.

## Related repositories

`pipeline-dynamic-segmentation` overlays the events written here with terrain
and soil layers. TODO(author): replace the name with a link once it is public.

## Sources

Methods implemented:

- McFeeters, S. K. (1996). The use of the Normalized Difference Water Index
  (NDWI) in the delineation of open water features. *International Journal of
  Remote Sensing*, 17(7), 1425-1432.
- Xu, H. (2006). Modification of normalised difference water index (NDWI) to
  enhance open water features in remotely sensed imagery. *International
  Journal of Remote Sensing*, 27(14), 3025-3033.
- Otsu, N. (1979). A threshold selection method from gray-level histograms.
  *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62-66.
- Cohen, S., et al. (2018). Estimating floodwater depths from flood
  inundation maps and topography. *Journal of the American Water Resources
  Association*, 54(4), 847-858.

Related work by the author on flood mapping from LiDAR terrain and
multispectral imagery, and on multi-sensor change evidence:

- Debnath, R. (2026). Deep Learning-Enabled LiDAR and Multispectral Signature
  Fusion for Flood Hazard Mapping and Land-Surface Vulnerability Prediction.
  *American Journal of Advanced Technology and Engineering Solutions*,
  228-266. doi:10.63125/6mc3v739
- Debnath, R., & Dhanekula, A. (2023). AI-Driven Change Detection Using SAR,
  LiDAR, and Sentinel-2 Data for Landslide Monitoring and Disaster Early
  Warning Systems. *International Journal of Scientific Interdisciplinary
  Research*, 153-188. doi:10.63125/4y740y95

TODO(author): add volume and issue numbers to the two entries above. This
package does not contain the deep-learning model described in the 2026 paper.

## Development note

TODO(author): state how this code was developed and tested, including any
tools or assistance used.

## License

TODO(author): choose a license and add a `LICENSE` file before publishing.
