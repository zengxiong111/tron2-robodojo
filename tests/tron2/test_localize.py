"""Camera-plane range, coordinate conventions, and failure checks without loading Kit or SAM3."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tron2_robodojo.localize import analyze, locate, main, mint_mask, surface_point


def frame():
    rgb = np.zeros((15, 19, 3), np.uint8)
    rgb[5:10, 7:12] = [192, 221, 204]
    rgb[0:2, 0:3] = [110, 131, 110]
    rgb[11:] = [0, 255, 255]
    return dict(
        rgb=rgb,
        depth=np.full((15, 19), 2.0, dtype=np.float32),
        K=np.array([[200, 0.0, 7.5], [0.0, 100.0, 5.5], [0.0, 0.0, 1.0]]),
        world_from_camera=np.array(
            [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]]
        ),
        step=400,
    )


class LocalizationTests(unittest.TestCase):
    def test_largest_mint_component_and_optical_axis_depth(self):
        data = frame()
        result, mask = analyze(data)
        self.assertEqual(result["method"], "mint")
        self.assertEqual(result["step"], 400)
        self.assertEqual(result["status"], "located")
        self.assertEqual(result["mask_pixels"], 25)
        self.assertEqual(result["bbox_xyxy"], [7, 5, 11, 9])
        self.assertEqual(result["pixel_xy"], [9, 7])
        np.testing.assert_allclose(result["point_world_m"], [0.96, 2.02, 5.0])
        self.assertTrue(mask[7, 9])
        self.assertFalse(mask[0, 0])

    def test_blank_and_invalid_depth_are_failures(self):
        data = frame()
        data["depth"][5:9, 7:12] = np.array([np.inf, np.nan, 0.0, -1.0])[:, None]
        result, _ = analyze(data)
        self.assertEqual(result["status"], "insufficient_depth")
        self.assertEqual(result["depth_pixels"], 5)
        self.assertNotIn("point_world_m", result)
        data["rgb"].fill(0)
        result, mask = analyze(data)
        self.assertFalse(mask.any())
        self.assertEqual(result["status"], "no_detection")

    def test_selected_pixel_avoids_holes_and_depth_outliers(self):
        data = frame()
        data["depth"][6, 7] = 200.0
        mask = mint_mask(data["rgb"])
        mask[7, 9] = False
        result = locate(mask, data["depth"], data["K"], data["world_from_camera"])
        x, y = result["pixel_xy"]
        self.assertTrue(mask[y, x])
        self.assertEqual(result["optical_depth_m"], 2.0)
        self.assertLess(result["center_offset_m"], 0.025)

    def test_length_midpoint_is_robust_to_more_pixels_at_one_end(self):
        points = np.array([[x, y, 0] for x in range(21) for y in (range(-2, 3) if x < 8 else [0])])
        nearest, center = surface_point(points.astype(float))
        self.assertLess(abs(center[0] - 10.0), 1.0)
        self.assertLessEqual(abs(points[nearest, 0] - 10), 1)

    def test_asymmetric_handle_and_high_occluder_do_not_displace_the_middle(self):
        flat = [
            [x * 0.005, y * 0.001, 0.75] for x in range(-20, 21) for y in (range(-4, 2) if x < -10 else range(-1, 2))
        ]
        points = np.array(flat + [[0.025, 0.01, 0.84]] * 13)
        nearest, center = surface_point(points)
        np.testing.assert_allclose(points[nearest], [0.0, 0.0, 0.75])
        np.testing.assert_allclose(center, [0.0, 0.0, 0.75], atol=0.0001)

    def test_external_detector_sees_only_rgb_and_never_falls_back_to_mint(self):
        data = frame()

        def empty(rgb):
            self.assertIs(rgb, data["rgb"])
            return np.zeros(rgb.shape[:2], bool), {"method": "sam3", "instances": 0}

        result, _ = analyze({**data, "target_xyz": [1.0, 2.0, 3.0]}, empty)
        self.assertEqual(result["status"], "no_detection")
        self.assertEqual(result["method"], "sam3")

    def test_camera_convention_and_data_validation(self):
        data = frame()
        for change in (
            dict(K=np.zeros((3, 3))),
            dict(world_from_camera=np.diag([1, -1, 1, 1])),
            dict(step=-1),
            dict(step=True),
            dict(depth=data["depth"].astype(np.uint16)),
            dict(rgb=data["rgb"][:, :-1]),
        ):
            with self.assertRaises(ValueError):
                analyze({**data, **change})

    def test_cli_writes_mask_matching_json_and_refuses_stale_results(self):
        with TemporaryDirectory() as d:
            path, out = Path(d) / "frame.npz", Path(d) / "results"
            np.savez_compressed(path, **frame())
            with patch("sys.argv", ["localize", str(path), "--out", str(out)]), patch("builtins.print"):
                main()
                report = json.loads((out / "result.json").read_text())
                self.assertEqual(np.load(out / "mask.npy").sum(), report["mask_pixels"])
                with self.assertRaises(FileExistsError):
                    main()
