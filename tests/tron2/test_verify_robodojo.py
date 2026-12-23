"""Offline tests of the launcher. No scene, Kit application or guest is started."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tron2_robodojo import verify_robodojo as runner
from tron2_sim import NAMES


class LauncherTests(unittest.TestCase):
    def test_arm_descriptors_partition_protocol_and_share_base(self):
        cfg = SimpleNamespace(robot_name=runner.ROBOT)
        left, right = runner.Left(cfg), runner.Right(cfg)
        self.assertEqual(left.arm_joints_name + right.arm_joints_name, list(NAMES[:14]))
        self.assertEqual(left.entity_origin_pose, right.entity_origin_pose)
        self.assertEqual(left.gripper_joints_name + right.gripper_joints_name, list(runner.FINGERS))
        self.assertTrue(left.is_coupled and right.is_coupled)
        self.assertEqual(left.base_link, right.base_link)
        self.assertNotEqual(left.ee_link_name, right.ee_link_name)

    def test_changed_layout_fails_before_kit(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            layout = folder / runner.LAYOUT
            layout.parent.mkdir(parents=True)
            layout.write_text("{}")
            with patch("sys.argv", ["verify_robodojo", "--robodojo", tmp, "--out", tmp]):
                with self.assertRaisesRegex(ValueError, "general_pickup_0.json"):
                    runner.main()
            self.assertEqual(json.loads((folder / "result.json").read_text())["integration"], "failed")

    def exercise(self, *, right_elbow=-.05, command_seq=2, terminal=True):
        paths = []

        def submit(path, *, observed):
            paths.append(path)
            motion = SimpleNamespace(reached=True, published_frames=20, to_dict=lambda: {})
            return SimpleNamespace(done=lambda: True, result=lambda: motion)

        def episode(env, pool, adapter, action, *, steps, initial):
            # Supply synthetic measurements independently of the submitted path.
            runtime = SimpleNamespace(submit_trajectory=submit)
            q = np.asarray(initial.arm_q).copy()
            action(runtime, SimpleNamespace(step_id=200, q=q.copy()))
            q[[3, 10]] = [-.06, right_elbow]
            action(runtime, SimpleNamespace(step_id=3200, q=q.copy()))
            return dict(initial=dict(command_seq=1), physics_steps=steps, success=False, reward=0.,
                        done=terminal, final=dict(q=[0.] * 16, step_id=steps, command_seq=command_seq))

        report = {}
        with (patch.object(runner, "VMPool", return_value=nullcontext()),
              patch.object(runner, "run_general_pickup", side_effect=episode)):
            runner._drive(None, None, report)
        return report, paths

    def test_round_trip_and_task_success_are_independent(self):
        report, paths = self.exercise()
        self.assertFalse(report["episode"]["success"])
        self.assertEqual(report["episode"]["reward"], 0.)
        self.assertEqual(len(paths), 2)
        np.testing.assert_allclose(paths[0].positions[-1, [3, 10]], [-.06, -.05])
        np.testing.assert_allclose(paths[1].positions[-1], np.zeros(14))

    def test_reached_handles_are_insufficient(self):
        for change in (dict(right_elbow=0.), dict(command_seq=1), dict(terminal=False)):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                self.exercise(**change)

    def test_python_entry_rejects_invalid_source_and_persists_failure(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            layout = folder / runner.LAYOUT
            layout.parent.mkdir(parents=True)
            layout.write_text("{}")
            with self.assertRaisesRegex(ValueError, "general_pickup_0.json"):
                runner.run_pickup(lambda obs: {}, out=folder, robodojo=folder)
            result = json.loads((folder / "result.json").read_text())
            self.assertEqual(result["mode"], "pickup")
            self.assertEqual(result["integration"], "failed")
            self.assertNotIn("episode", result)
        with self.assertRaises(TypeError):
            runner.run_pickup(None, out=folder)

    def test_launcher_default_root_is_the_checkout_and_policy_is_forwarded(self):
        policy = lambda obs: {}
        with patch.object(runner, "_launch") as launch:
            runner.run_pickup(policy, out="out", runtime="vm")
        args, callback = launch.call_args.args
        self.assertIs(callback, policy)
        self.assertTrue(args.pickup)
        self.assertEqual(args.runtime, "vm")
        self.assertEqual(args.robodojo, Path(runner.__file__).resolve().parents[1])
