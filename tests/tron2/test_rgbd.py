"""Geometric and timing checks without Kit."""

from pathlib import Path
import unittest

import numpy as np

from tron2_robodojo.rgbd import calibration


class CameraTests(unittest.TestCase):
    def test_optical_axis_points_at_look_at(self):
        eye = [0.3, -0.7, 1.1]
        target = [0.22, -0.1, 0.78]
        k, t = calibration(eye, target, (960, 640), 735.0)
        np.testing.assert_allclose(t[:3, 3], eye)
        self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1.0)
        pixel = k @ (t[:3, :3].T @ np.subtract(target, eye))
        np.testing.assert_allclose(pixel[:2] / pixel[2], [480, 320])
        self.assertLess(t[2, 1], 0.0)

    def test_degenerate_pose_or_optics_rejected(self):
        for target, f in [([0, 0, 0], 50), ([0, 0, -1], 50), ([1, 1, 0], 0), ([1, 1, 0], np.nan)]:
            with self.assertRaises(ValueError):
                calibration([0, 0, 0], target, (640, 480), f)

    def test_saved_frame_agrees_with_the_recorded_mask(self):
        from hashlib import sha256
        import json

        from tron2_robodojo.localize import locate

        directory = Path(__file__).resolve().parents[2] / "validation/sam3-5080"
        for tag in ("0000", "2320"):
            path = directory / f"frame-{tag}.npz"
            expected = json.loads((directory / f"sam3-{tag}.json").read_text())
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), expected["frame_sha256"])
            with np.load(path, allow_pickle=False) as image, np.load(directory / f"mask-{tag}.npz") as masks:
                result = locate(masks["mask"], image["depth"], image["K"], image["world_from_camera"])
            self.assertEqual(result["pixel_xy"], expected["pixel_xy"])
            np.testing.assert_allclose(result["point_world_m"], expected["point_world_m"], atol=1e-8)
