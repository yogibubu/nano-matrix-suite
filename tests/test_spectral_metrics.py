import unittest
import numpy as np
from matrix_trinity.spectral_metrics import spectral_profile_distances


class SpectralMetricTests(unittest.TestCase):
    def test_identity_and_amplitude_invariance(self):
        x = np.array([0., .2, 1., 3.])
        y = np.array([0., 1., .4, 0.])
        r = spectral_profile_distances(x, y, 7*y)
        self.assertAlmostEqual(r['overlap_coefficient'], 1.)
        self.assertLess(r['wasserstein_1'], 1e-14)
        self.assertAlmostEqual(r['candidate_area']/r['reference_area'], 7.)

    def test_translated_triangles_nonuniform_grid(self):
        x = np.array([-2., -1., -.2, 0., .3, .5, .7, 1., 2., 3.])
        a, b = (np.maximum(1-abs(x-center), 0.) for center in (0., 1.))
        r = spectral_profile_distances(x, a, b)
        self.assertAlmostEqual(r['wasserstein_1'], 1.)
        self.assertAlmostEqual(r['overlap_coefficient'], .25)
        reverse = spectral_profile_distances(x, b, a)
        self.assertAlmostEqual(reverse['wasserstein_1'], r['wasserstein_1'])

    def test_refinement_and_axis_units(self):
        x = np.array([0., 1., 3., 4.])
        a, b = np.array([0., 2., 1., 0.]), np.array([0., .2, 2., 0.])
        r = spectral_profile_distances(x, a, b)
        fine = np.linspace(0., 4., 65)
        r2 = spectral_profile_distances(fine, np.interp(fine, x, a), np.interp(fine, x, b))
        self.assertAlmostEqual(r['wasserstein_1'], r2['wasserstein_1'])
        self.assertAlmostEqual(r['overlap_coefficient'], r2['overlap_coefficient'])
        r3 = spectral_profile_distances(x*10., a, b)
        self.assertAlmostEqual(r3['wasserstein_1'], 10*r['wasserstein_1'])

    def test_reject_signed_zero_invalid_profiles(self):
        for x, a, b in (([0,1],[1,-1],[1,1]), ([0,1],[0,0],[1,1]),
                        ([1,0],[1,1],[1,1]), ([0,1],[1,np.nan],[1,1]),
                        ([0,1],[1],[1,1])):
            with self.assertRaises(ValueError):
                spectral_profile_distances(x, a, b)
