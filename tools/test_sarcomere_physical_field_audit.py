import unittest

import numpy as np

from sarcomere_physical_field_audit import periodic_patch, phase_proxy, structure_tensor


class PhysicalFieldAuditTests(unittest.TestCase):
    def test_spectrum_recovers_synthetic_period_and_direction(self):
        size, period = 1024, 96.0
        yy, xx = np.mgrid[:size, :size]
        theta = 0.63
        signal = np.cos(2 * np.pi * (xx * np.cos(theta) + yy * np.sin(theta)) / period)
        result = periodic_patch(signal.astype(np.float32), 0.01, 0.5, 1.5)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["period_px"], period, delta=5.0)
        angle_delta = abs((result["axis_angle_rad"] - theta + np.pi / 2) % np.pi - np.pi / 2)
        self.assertLess(angle_delta, 0.12)

    def test_period_is_stable_to_affine_intensity_change(self):
        size, period = 512, 80.0
        yy, xx = np.mgrid[:size, :size]
        image = np.cos(2 * np.pi * xx / period).astype(np.float32)
        a = periodic_patch(image, 0.01, 0.5, 1.5)
        b = periodic_patch(image * 2.4 + 0.31, 0.01, 0.5, 1.5)
        self.assertAlmostEqual(a["period_px"], b["period_px"], delta=1.0)

    def test_physical_period_scales_with_calibration(self):
        size, period = 512, 80.0
        yy, xx = np.mgrid[:size, :size]
        image = np.cos(2 * np.pi * xx / period).astype(np.float32)
        a = periodic_patch(image, 0.01, 0.5, 1.5)
        b = periodic_patch(image, 0.02, 0.5, 2.0)
        self.assertAlmostEqual(b["period_px"], a["period_px"], delta=1.0)
        self.assertAlmostEqual(b["period_um"], 2 * a["period_um"], delta=0.02)

    def test_periodic_phase_proxy_survives_missing_local_band(self):
        size, period = 512, 64.0
        yy, xx = np.mgrid[:size, :size]
        image = np.cos(2 * np.pi * xx / period).astype(np.float32)
        image[:, 220:285] *= 0.15
        result = periodic_patch(image, 0.01, 0.5, 1.5)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["period_px"], period, delta=2.0)

    def test_no_scale_is_not_implicitly_applied(self):
        # The periodic estimator requires an explicit physical scale by signature.
        with self.assertRaises(ValueError):
            periodic_patch(np.zeros((128, 128), np.float32), None, 0.5, 2.5)

    def test_phase_proxy_shapes_and_finite(self):
        yy, xx = np.mgrid[:128, :128]
        image = np.cos(2 * np.pi * xx / 32).astype(np.float32)
        phase, amplitude = phase_proxy(image, 32, 0.0)
        self.assertEqual(phase.shape, image.shape)
        self.assertTrue(np.isfinite(phase).all())
        self.assertGreater(float(amplitude.mean()), 0)

    def test_structure_tensor_orientation_is_axial_and_bounded(self):
        yy, xx = np.mgrid[:192, :192]
        # Ridges run diagonally; tensor output must remain finite and coherence bounded.
        image = np.cos((xx + 0.7 * yy) / 5).astype(np.float32)
        angle, coherence = structure_tensor(image)
        self.assertEqual(angle.shape, image.shape)
        self.assertTrue(np.isfinite(angle).all())
        self.assertGreaterEqual(float(coherence.min()), 0)
        self.assertLessEqual(float(coherence.max()), 1)


if __name__ == "__main__":
    unittest.main()
