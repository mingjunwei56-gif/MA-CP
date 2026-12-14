"""Synthetic geometry tests; not evidence of real-data pose accuracy."""
import unittest
import numpy as np
from pose_icp import planar_icp

SETTINGS = dict(correspondence_m=.8, min_pairs=30, min_overlap=.6,
                max_translation_m=1., max_yaw_deg=3.)


class PoseIcpTests(unittest.TestCase):
    def setUp(self):
        self.target = np.random.default_rng(303).uniform([-8, -5], [8, 5], (600, 2))

    def test_zero_error_exact_identity(self):
        result, report = planar_icp(self.target, self.target, **SETTINGS)
        self.assertTrue(report['accepted'])
        np.testing.assert_array_equal(result, np.eye(3))

    def test_known_translation_and_yaw(self):
        angle = np.deg2rad(.8)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        source = self.target @ rotation.T + [.18, -.12]
        result, report = planar_icp(source, self.target, **SETTINGS)
        self.assertTrue(report['accepted'], report)
        corrected = source @ result[:2, :2].T + result[:2, 2]
        np.testing.assert_allclose(corrected, self.target, atol=1e-7)
        np.testing.assert_allclose(result[:2, :2] @ rotation, np.eye(2), atol=1e-7)

    def test_no_overlap_falls_back(self):
        result, report = planar_icp(self.target+100, self.target, **SETTINGS)
        self.assertFalse(report['accepted'])
        np.testing.assert_array_equal(result, np.eye(3))

    def test_degenerate_line_falls_back(self):
        points = np.column_stack([np.linspace(0, 10, 100), np.zeros(100)])
        result, report = planar_icp(points+[0, .1], points, **SETTINGS)
        self.assertEqual(report['reason'], 'degenerate_geometry')
        np.testing.assert_array_equal(result, np.eye(3))

    def test_bound_and_invalid_inputs(self):
        settings = dict(SETTINGS, max_translation_m=.01)
        result, report = planar_icp(self.target+[.18, -.12], self.target, **settings)
        self.assertEqual(report['reason'], 'correction_limit_exceeded')
        np.testing.assert_array_equal(result, np.eye(3))
        with self.assertRaises(ValueError):
            planar_icp([[np.nan, 0]], self.target, **SETTINGS)


if __name__ == '__main__':
    unittest.main()
