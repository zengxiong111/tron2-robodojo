"""Offline checks for the layout-0 fixture. No Kit, guest or object dynamics."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from tron2_robodojo import robodojo_scissors as scissors
from tron2_robodojo.verify_robodojo import Left, Right, ROBOT
from tron2_sim import NAMES, WristLimit
from tron2_sim.backends import MODEL_XML
from tron2_sim.backends.lab_model import FINGERS, add_fingers, prepare_model

DACH_XML = Path(os.environ.get("TRON2_RUNTIME", "runtime")) / MODEL_XML["dach"].relative_to("runtime")


class ScissorsTests(unittest.TestCase):
    def test_mount_replaces_only_left_fixed_hand_and_probe(self):
        root = ET.fromstring(
            '<mujoco><worldbody><body name="wrist_roll_L_Link"><body name="grasper_L_Link"/></body>'
            '<body name="wrist_roll_R_Link"><body name="grasper_R_Link"/></body>'
            '</worldbody><actuator/></mujoco>'
        )
        add_fingers(root)
        right = ".//body[@name='wrist_roll_R_Link']"
        before = ET.tostring(root.find(right))
        with TemporaryDirectory() as tmp:
            xml = Path(tmp) / "robot.xml"
            ET.ElementTree(root).write(xml)
            scissors.mount(xml)
            tree = ET.parse(xml)
        self.assertEqual(ET.tostring(tree.find(right)), before)
        self.assertIsNone(tree.find(".//body[@name='grasper_L_Link']"))
        self.assertIsNone(tree.find(f".//body[@name='{FINGERS[0]}_body']"))
        grip = tree.find(".//body[@name='wrist_roll_L_Link']/body[@name='grip']")
        self.assertIsNotNone(grip)
        self.assertAlmostEqual(sum(float(i.get("mass")) for i in grip.iter("inertial")), .53)
        self.assertCountEqual([j.get("name") for j in grip.iter("joint")], scissors.PADS)
        self.assertCountEqual([a.get("joint") for a in tree.findall("actuator/*")],
                              [*scissors.PADS, FINGERS[1]])
        for pad in scissors.PADS:
            motor = tree.find(f"actuator/motor[@joint='{pad}']")
            np.testing.assert_array_equal(np.fromstring(motor.get("ctrlrange"), sep=" "), [-10., 10.])
            self.assertEqual(grip.find(f".//joint[@name='{pad}']").get("type"), "slide")

    def test_pickup_descriptors_match_independent_joint_groups(self):
        cfg = SimpleNamespace(robot_name=ROBOT, pickup=True)
        left, right = Left(cfg), Right(cfg)
        self.assertEqual(left.arm_joints_name, list(NAMES[:7]))
        self.assertEqual(right.arm_joints_name, list(NAMES[7:14]))
        self.assertEqual(left.gripper_joints_name, list(scissors.PADS))
        self.assertEqual(right.gripper_joints_name, [FINGERS[1]])
        self.assertEqual(len(set(NAMES + scissors.PADS + (FINGERS[1],))), len(NAMES) + 3)
        xyz, wxyz, _ = scissors.fixture()
        self.assertEqual(left.entity_origin_pose, xyz + wxyz)
        self.assertEqual(right.entity_origin_pose, xyz + wxyz)

    def test_wrist_preflight_uses_entire_left_arm_path(self):
        _, wxyz, path = scissors.fixture()
        self.assertAlmostEqual(np.linalg.norm(wxyz), 1.)
        self.assertEqual(path.target_group, 0)
        self.assertEqual(path.positions.shape, (17, 7))
        np.testing.assert_allclose(path.timestamps, np.linspace(0., 2.4, 17))
        np.testing.assert_allclose(path.velocities[[0, -1]], 0., atol=1e-12)
        WristLimit().validate_path(path)
        spec = json.loads(Path(scissors.__file__).with_name("scissor_path.json").read_text())
        spec["positions"][8][5:] = [.65, 1.0]  # Each axis is legal by itself.
        with patch.object(Path, "read_text", return_value=json.dumps(spec)):
            with self.assertRaisesRegex(ValueError, "COUPLED_WRIST_LIMIT"):
                scissors.fixture()

    @unittest.skipUnless(find_spec("mujoco") and DACH_XML.is_file(),
                         "requires MuJoCo and the prepared DACH asset")
    def test_prepared_dach_pad_midpoint_rises_vertically(self):
        import mujoco as mj

        xyz, wxyz, path = scissors.fixture()
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "robot.xml"
            _, position, speed, _ = prepare_model(DACH_XML, source, False)
            path.validate(position, start_q=path.positions[0], velocity_limits=speed,
                          path_validator=WristLimit().validate_path)
            scissors.mount(source)
            tree = ET.parse(source)
            base = tree.find("worldbody/body[@name='base_Link']")
            base.set("pos", " ".join(map(str, xyz)))
            base.set("quat", " ".join(map(str, wxyz)))
            tree.write(source)
            model = mj.MjModel.from_xml_path(str(source))

        data = mj.MjData(model)
        left = [model.joint(k).qposadr[0] for k in NAMES[:7]]
        pads = [model.body(k).id for k in scissors.PADS]
        centers = []
        for t in np.linspace(0., path.duration, 241):
            data.qpos[left] = path.sample(t)
            mj.mj_forward(model, data)
            centers.append(data.xpos[pads].mean(axis=0))
        centers = np.array(centers)
        # Layout 0's planned pinch point is offset from the scissors' body origin.
        np.testing.assert_allclose(centers[0], [.3908, -.0361, .794], rtol=0., atol=1e-4)
        self.assertLess(np.ptp(centers[:, :2], axis=0).max(), 1e-4)
        self.assertTrue(np.all(np.diff(centers[:, 2]) >= -1e-8))
        self.assertAlmostEqual(centers[-1, 2] - centers[0, 2], .135, places=4)


class PolicyTests(unittest.TestCase):
    @staticmethod
    def frame(step):
        return SimpleNamespace(step_id=step, q=np.arange(16), target_xyz=(0., 0., .76), reward=1.)

    def test_reference_schedule_matches_original_per_physics_step(self):
        commands = scissors.PickupCommands(scissors.scripted_pickup)
        lifted = []
        for step in range(1000):
            if not step % 40:
                action = commands.decide(self.frame(step), [0., 0.])
                if action["arm"] == "lift":
                    lifted.append(step)
            self.assertAlmostEqual(commands.travel(step), .04 * np.clip((step - 160) / 300, 0., 1.))
        self.assertEqual(lifted, [800])

    def test_open_control_and_observation_boundary(self):
        observations = []

        def policy(obs):
            observations.append(obs)
            return {160: {"gripper": "open"}, 800: {"arm": "lift"}}.get(obs["step"], {})

        commands = scissors.PickupCommands(policy)
        for step in range(0, 840, 40):
            action = commands.decide(self.frame(step), np.array([.001, .002]))
            self.assertEqual(commands.travel(step), 0.)
            self.assertEqual(action["arm"], "lift" if step == 800 else "hold")
        self.assertEqual(observations[-1], {
            "step": 800, "q": tuple(map(float, range(14))), "sliders_m": (.001, .002)
        })

    def test_reversal_preserves_position_and_speed_limit(self):
        commands = scissors.PickupCommands(lambda obs: {"gripper": "close" if obs["step"] == 0 else "open"})
        commands.decide(self.frame(0), [0., 0.])
        before = commands.travel(120)
        commands.decide(self.frame(120), [.01, .01])
        self.assertAlmostEqual(before, .016)
        self.assertAlmostEqual(commands.travel(120), before)
        self.assertAlmostEqual(commands.travel(160), .04 * 80 / 300)
        self.assertAlmostEqual(commands.travel(240), 0.)
        self.assertAlmostEqual(commands.travel(800), 0.)

    def test_bad_action_and_duplicate_lift_fail_before_mutation(self):
        for bad in (None, [], {"reward": 1.}, {"arm": "teleport", "gripper": "close"}, {"gripper": []}):
            commands = scissors.PickupCommands(lambda obs: bad)
            with self.subTest(action=bad), self.assertRaises(ValueError):
                commands.decide(self.frame(0), [0., 0.])
            self.assertEqual(commands.travel(500), 0.)
            self.assertFalse(commands.lift_requested)
        commands = scissors.PickupCommands(lambda obs: {"arm": "lift"})
        commands.decide(self.frame(800), [.01, .01])
        with self.assertRaisesRegex(ValueError, "once"):
            commands.decide(self.frame(840), [.01, .01])
