"""Synthetic pinhole images for the offline geometry validator, without Kit or a prepared robot."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tron2_robodojo import check_rgbd as check


def boxes(q, sliders):
    # Synthetic vertical and lateral translation. Put the palm clear of both fingers.
    return [(np.array([x + q[1], 0.0, q[0]]), np.eye(3), np.array([0.025, 0.025, 0.02])) for x in (0.22, -0.06, 0.06)]


class RGBDTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(
            integration="passed",
            mode="pickup",
            cameras=True,
            zero_delay=True,
            dt_s=0.001,
            reset_host_step=844,
            frames=[],
            samples=[],
        )
        self.files = {}
        # Downward camera exactly one metre above the table.
        K = np.array([[300.0, 0.0, 200.0], [0.0, 300.0, 150.0], [0.0, 0.0, 1.0]])
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        T[2, 3] = 1.765
        v, u = np.mgrid[:300, :400]
        for i, step in enumerate(check.STEPS):
            q = np.zeros(16)
            q[0] = 0.85 + 0.02 * i
            self.record["frames"].append(
                dict(step=step, physics_step=844 + step, renders=2, before=float(i), after=i + 0.5)
            )
            self.record["samples"].append(
                dict(step=step, q=q[:7].tolist(), sliders_m=[0.0, 0.0], pad_midpoint=[0.0, 0.0, q[0]])
            )
            # Front and inner faces of two boxes seen directly from above.
            depth = np.ones((300, 400), dtype=np.float32)
            d = T[2, 3] - q[0] - 0.02
            dx, dy = np.abs(u + 0.5 - 200.0) / 300, np.abs(v + 0.5 - 150.0) / 300
            surface = np.maximum(d, 0.035 / dx)
            fingers = (surface < d + 0.04) & (dx * surface < 0.085) & (dy * surface < 0.025)
            depth[fingers] = surface[fingers]
            rgb = np.zeros((300, 400, 3), dtype=np.uint8)
            rgb[fingers] = 100 + i
            self.files[f"frame-{step:04d}"] = dict(
                step=np.asarray(step), q=q, K=K.copy(), world_from_camera=T.copy(), rgb=rgb, depth=depth
            )

    def run_check(self):
        def load(path, *, allow_pickle):
            self.assertFalse(allow_pickle)
            return nullcontext(self.files[path.stem])

        with TemporaryDirectory() as folder:
            (Path(folder) / "result.json").write_text(json.dumps(self.record))
            with patch.object(check, "make_fk", return_value=boxes), patch.object(np, "load", side_effect=load):
                return check.audit(Path(folder), None)

    def test_plane_and_moving_finger_depth(self):
        out = self.run_check()
        self.assertEqual(out["status"], "passed")
        self.assertEqual(out["finger_hits_1mm"], out["finger"]["count"])
        self.assertLess(out["table"]["p95_mm"], 1e-5)
        self.assertAlmostEqual(out["frames"][-1]["previous_depth_p50_mm"], 20, places=3)

    def test_stale_geometry_even_if_frames_have_unique_bytes(self):
        depth = self.files["frame-1600"]["depth"] = self.files["frame-1200"]["depth"].copy()
        depth[10, 10] += 0.001
        with self.assertRaisesRegex(ValueError, "finger depth"):
            self.run_check()

    def test_failed_lateral_controls_keep_all_frames_and_fail_cli(self):
        # Slide the fingers six pixels sideways without lifting. Their top faces overlap
        # the old image by more than half, so a previous-depth median cannot separate them.
        for i in (1, 3):
            frame = self.files[f"frame-{check.STEPS[i]:04d}"]
            previous = self.files[f"frame-{check.STEPS[i - 1]:04d}"]
            frame["q"][0] = previous["q"][0]
            frame["q"][1] = 6 * (1.765 - frame["q"][0] - 0.02) / 300
            frame["depth"] = np.roll(previous["depth"], 6, axis=1)
            sample = self.record["samples"][i]
            sample.update(q=frame["q"][:7].tolist(), pad_midpoint=[frame["q"][1], 0, frame["q"][0]])

        with self.assertRaises(check.StaleControlFailure) as failure:
            self.run_check()
        with TemporaryDirectory() as folder:
            out = Path(folder) / "check.json"
            with patch.object(check, "audit", side_effect=failure.exception), patch(
                "sys.argv", ["check_rgbd", folder, "--out", str(out)]
            ), patch("sys.stderr"), self.assertRaises(SystemExit) as exit_info:
                check.main()
            self.assertNotEqual(exit_info.exception.code, 0)
            result = json.loads(out.read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failed_control_steps"], [400, 1200])
        self.assertEqual([row["step"] for row in result["frames"]], list(check.STEPS))
        self.assertIsNone(result["frames"][0]["previous_hits_1mm"])
        self.assertGreater(result["frames"][1]["previous_hits_1mm"], result["frames"][1]["finger"]["count"] / 2)
        self.assertGreater(result["frames"][-1]["previous_depth_p50_mm"], 5)

    def test_flattened_scene_and_reused_color(self):
        f = self.files["frame-0400"]
        f["depth"][f["depth"] == 1] += 0.008
        with self.assertRaisesRegex(ValueError, "table mismatch"):
            self.run_check()
        f["rgb"] = self.files["frame-0000"]["rgb"]
        with self.assertRaisesRegex(ValueError, "reused RGB"):
            self.run_check()

    def test_bad_depth_and_calibration(self):
        self.files["frame-0000"]["depth"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid image-plane"):
            self.run_check()
        self.files["frame-0000"]["depth"][0, 0] = 1
        self.files["frame-0400"]["K"][0, 2] += 1
        with self.assertRaisesRegex(ValueError, "calibration changed"):
            self.run_check()

    def test_corrupt_joint_feedback_and_wrong_pose(self):
        self.files["frame-0000"]["q"][3] = 0.01
        with self.assertRaisesRegex(ValueError, "joint record"):
            self.run_check()
        self.files["frame-0000"]["q"][3] = 0
        self.record["samples"][0]["pad_midpoint"][1] = 0.002
        with self.assertRaisesRegex(ValueError, "midpoint"):
            self.run_check()

    def test_missing_or_stale_dispatch_or_offset(self):
        for change in (dict(after=0.0), dict(before=None), dict(physics_step=845), dict(step=400)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                first, *others = self.record["frames"]
                check.check_clock({**self.record, "frames": [{**first, **change}, *others]})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check.check_clock({**self.record, "frames": self.record["frames"][:-1]})

    def insert_wait(self):
        self.record["episode"] = dict(physics_steps=3640, initial=dict(episode_id=71), final=dict(episode_id=71))
        old_files = self.files
        self.files = {}
        samples = self.record["samples"]
        self.record.update(frames=[], samples=[])
        for i, step in enumerate((*check.STEPS, 2400, 2800, 3200, 3600)):
            j = max(0, i - 4)
            data = old_files[f"frame-{check.STEPS[j]:04d}"]
            sample = dict(samples[j], step=step)
            self.record["samples"].append(sample)
            self.record["frames"].append(
                dict(
                    step=step,
                    physics_step=844 + step,
                    renders=2,
                    before=float(i),
                    after=i + 0.5,
                    capture_time_s=0.001 * step,
                )
            )
            self.files[f"frame-{step:04d}"] = dict(
                data,
                step=np.asarray(step),
                physics_step=844 + step,
                episode_id=71,
                capture_time_s=0.001 * step,
                pad_midpoint_m=sample["pad_midpoint"],
                dq=np.zeros(16),
            )

    def test_waiting_and_late_lift_use_measured_motion(self):
        self.insert_wait()
        out = self.run_check()
        self.assertTrue(out["has_sim_timestamps"])
        self.assertEqual(out["motion_control_steps"], [2000, 2320, 2400, 2800, 3200, 3600])
        self.assertEqual(len(out["frames"]), 11)
        self.record["frames"].pop(-2)
        with self.assertRaisesRegex(ValueError, "capture schedule"):
            self.run_check()

    def test_cross_episode_timing_and_velocity_mismatch(self):
        self.insert_wait()
        data = self.files["frame-0000"]
        for change in (
            dict(episode_id=72),
            dict(physics_step=842),
            dict(capture_time_s=0.003),
            dict(pad_midpoint_m=[0.0, 0.0, 0.0]),
            dict(dq=np.full(16, np.nan)),
        ):
            self.files["frame-0000"] = {**data, **change}
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.run_check()

    def test_no_motion_cannot_verify_timing(self):
        for i, step in enumerate(check.STEPS):
            self.record["samples"][i] = dict(self.record["samples"][0], step=step)
            self.files[f"frame-{step:04d}"] = dict(self.files["frame-0000"], step=np.asarray(step))
        with self.assertRaisesRegex(ValueError, "insufficient movement"):
            self.run_check()

    def test_rotated_box_and_parallel_ray(self):
        rays = np.array([[0.0, 0.0, 1.0], [0.0, 0.1, 1.0], [0.1, 0.0, 1.0]])
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        box = (np.array([0.0, 0.0, 1.0]), R, np.array([0.02, 0.2, 0.2]))
        np.testing.assert_allclose(check.box_depth(np.zeros(3), rays, box), [0.8, np.inf, 0.8])
