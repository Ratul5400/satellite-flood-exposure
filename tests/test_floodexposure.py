import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import floodexposure as fx  # noqa: E402
from floodexposure import sample  # noqa: E402


class WaterIndexTests(unittest.TestCase):
    def test_normalized_difference(self):
        nd = fx.normalized_difference(np.array([0.3, 0.1, 0.0, np.nan]), np.array([0.1, 0.3, 0.0, 0.2]))
        np.testing.assert_allclose(nd[:2], [0.5, -0.5])
        self.assertTrue(np.isnan(nd[2]) and np.isnan(nd[3]))

    def test_indices_separate_water_from_land(self):
        water = dict(green=0.06, nir=0.02, swir=0.01)
        land = dict(green=0.08, nir=0.30, swir=0.20)
        self.assertGreater(fx.ndwi(water["green"], water["nir"]), 0)
        self.assertLess(fx.ndwi(land["green"], land["nir"]), 0)
        self.assertGreater(fx.mndwi(water["green"], water["swir"]), 0)
        self.assertLess(fx.mndwi(land["green"], land["swir"]), 0)

    def test_otsu_finds_the_gap_between_two_groups(self):
        rng = np.random.default_rng(1)
        values = np.concatenate([rng.normal(-0.5, 0.05, 4000), rng.normal(0.6, 0.05, 1000)])
        t = fx.otsu_threshold(values)
        self.assertTrue(-0.3 < t < 0.4)
        with self.assertRaises(ValueError):
            fx.otsu_threshold(np.ones(10))

    def test_water_mask_keeps_unobserved_cells_apart(self):
        index = np.array([[0.4, -0.3], [np.nan, 0.1]])
        water, observed, used = fx.water_mask(index)
        np.testing.assert_array_equal(water, [[True, False], [False, True]])
        np.testing.assert_array_equal(observed, [[True, True], [False, True]])
        self.assertEqual(used, 0.0)
        water, _, used = fx.water_mask(index, 0.2)
        self.assertEqual(int(water.sum()), 1)

    def test_sar_change(self):
        pre = np.array([-9.0, -9.0, -20.0, -9.0, np.nan])
        post = np.array([-20.0, -10.0, -20.0, -13.0, -20.0])
        new_water, observed = fx.sar_water_change(pre, post, min_drop_db=3.0)
        np.testing.assert_array_equal(new_water, [True, False, False, True, False])
        np.testing.assert_array_equal(observed, [True, True, True, True, False])
        strict, _ = fx.sar_water_change(pre, post, min_drop_db=3.0, max_post_db=-15.0)
        np.testing.assert_array_equal(strict, [True, False, False, False, False])


class ExtentTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((8, 8), dtype=bool)
        self.mask[1:4, 1:4] = True      # 9 cells
        self.mask[4, 4] = True          # touches the block diagonally
        self.mask[6, 6] = True          # isolated cell

    def test_labelling_and_connectivity(self):
        self.assertEqual(fx.label_patches(self.mask, 8)[1], 2)
        self.assertEqual(fx.label_patches(self.mask, 4)[1], 3)
        with self.assertRaises(ValueError):
            fx.label_patches(self.mask, 6)

    def test_small_patches_removed(self):
        cleaned = fx.remove_small_patches(self.mask, 5)
        self.assertEqual(int(cleaned.sum()), 10)
        self.assertFalse(cleaned[6, 6])
        self.assertEqual(int(fx.remove_small_patches(self.mask, 1).sum()), 11)

    def test_flood_extent_excludes_permanent_water_and_marks_unobserved(self):
        post = np.zeros((6, 6), dtype=bool)
        post[2:4, :] = True
        pre = np.zeros((6, 6), dtype=bool)
        pre[2, :] = True
        observed = np.ones((6, 6), dtype=bool)
        observed[:, 5] = False
        flood = fx.flood_extent(post, observed, pre)
        self.assertTrue(np.all(flood[3, :5] == 1))
        self.assertTrue(np.all(flood[2, :5] == 0))
        self.assertTrue(np.all(np.isnan(flood[:, 5])))
        everything = fx.flood_extent(post, observed)
        self.assertEqual(np.nansum(everything), 10)

    def test_depth_recovers_a_flat_water_surface(self):
        row, col = np.mgrid[0:40, 0:60].astype("float64")
        z = 0.25 * np.abs(row - 20)              # a straight valley, 0 at the centre line
        dem = fx.Grid(z, 10.0)
        water = z < 2.6                           # true surface at 2.6, shoreline cells at 2.5
        depth = fx.flood_depth(dem, water)
        self.assertAlmostEqual(depth[20, 30], 2.5)
        self.assertAlmostEqual(depth[16, 30], 1.5)
        self.assertEqual(depth[5, 30], 0.0)
        self.assertTrue(np.all(depth[water] >= 0))

    def test_depth_handles_nodata_and_shape(self):
        dem = fx.Grid(np.ones((6, 6)), 10.0)
        dem.z[2, 2] = np.nan
        water = np.zeros((6, 6), dtype=bool)
        water[1:4, 1:4] = True
        depth = fx.flood_depth(dem, water)
        self.assertTrue(np.isnan(depth[2, 2]))
        self.assertEqual(depth[1, 1], 0.0)
        with self.assertRaises(fx.GridError):
            fx.flood_depth(dem, np.zeros((5, 5), dtype=bool))


class ExposureTests(unittest.TestCase):
    def setUp(self):
        values = np.zeros((20, 40))
        values[:, 10:18] = 1.0         # flooded band, x from 100 to 180
        values[:, 30:34] = np.nan      # not observed, x from 300 to 340
        self.flood = fx.Grid(values, 10.0)
        self.line = [(5.0, 105.0), (395.0, 105.0)]

    def test_lengths_by_class(self):
        result = fx.route_exposure("R1", self.flood, self.line, 5.0)
        self.assertAlmostEqual(result.length, 390.0)
        self.assertAlmostEqual(result.flooded_length, 80.0, delta=5.0)
        self.assertAlmostEqual(result.not_observed_length, 40.0, delta=5.0)
        self.assertAlmostEqual(result.longest_flooded_run, result.flooded_length)
        self.assertAlmostEqual(result.flooded_share_of_observed,
                               result.flooded_length / (390.0 - result.not_observed_length))
        self.assertEqual([e[3] for e in result.events],
                         [fx.NOT_FLOODED, fx.FLOODED, fx.NOT_FLOODED, fx.NOT_OBSERVED, fx.NOT_FLOODED])
        self.assertIsNone(result.max_depth)

    def test_corridor_width_and_depth(self):
        line = [(190.0, 5.0), (190.0, 195.0)]      # runs 10 m east of the flooded band
        on_line = fx.route_exposure("R1", self.flood, line, 5.0)
        self.assertEqual(on_line.flooded_length, 0.0)
        depth = fx.Grid(np.where(np.nan_to_num(self.flood.z) > 0, 1.2, 0.0), 10.0)
        corridor = fx.route_exposure("R1", self.flood, line, 5.0, half_width=25.0, depth=depth)
        self.assertAlmostEqual(corridor.flooded_length, corridor.length)
        self.assertAlmostEqual(corridor.max_depth, 1.2)


class SyntheticSceneTests(unittest.TestCase):
    def setUp(self):
        self.scene = sample.synthetic_scene()
        s = self.scene
        pre_water, _, _ = fx.water_mask(fx.mndwi(s.pre["green"], s.pre["swir"]))
        self.post_water, self.observed, _ = fx.water_mask(fx.mndwi(s.post["green"], s.post["swir"]))
        self.flood = fx.flood_extent(self.post_water, self.observed, pre_water, min_cells=4)

    def test_optical_flood_map_matches_the_truth_outside_cloud(self):
        clear = ~self.scene.cloud
        agreement = (self.flood[clear] == self.scene.true_flood[clear]).mean()
        self.assertGreater(agreement, 0.99)
        self.assertTrue(np.all(np.isnan(self.flood[self.scene.cloud])))

    def test_radar_sees_under_the_cloud(self):
        s = self.scene
        new_water, observed = fx.sar_water_change(s.pre_sar_db, s.post_sar_db, 5.0, -15.0)
        self.assertTrue(observed.all())
        self.assertGreater((new_water[s.cloud] == s.true_flood[s.cloud]).mean(), 0.98)

    def test_route_exposure_reports_the_cloud_gap(self):
        flood_grid = self.scene.dem.like(self.flood)
        depth = self.scene.dem.like(fx.flood_depth(self.scene.dem, self.post_water))
        result = fx.route_exposure("SYN-001", flood_grid, sample.synthetic_route(), 10.0, half_width=20.0, depth=depth)
        self.assertGreater(result.flooded_length, 100.0)
        self.assertGreater(result.not_observed_length, 50.0)
        self.assertAlmostEqual(result.max_depth, sample.FLOOD_STAGE, delta=0.5)
        self.assertIn(fx.NOT_OBSERVED, [e[3] for e in result.events])


if __name__ == "__main__":
    unittest.main()
