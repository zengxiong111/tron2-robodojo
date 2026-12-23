"""Run the real lift and deliberate collision poses in private planning geometry."""

from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import numpy as np
from tron2_sim.backends import MODEL_XML
from tron2_sim.backends.lab_model import prepare_model

from tron2_robodojo.robodojo_scissors import fixture, mount
from tron2_robodojo.scissor_guard import LiftGuard

DACH_XML = Path(os.environ.get("TRON2_RUNTIME", "runtime")) / MODEL_XML["dach"].relative_to("runtime")
TABLE = dict(default_pos=[0, -0.05, 0.74], scale=[1.4, 1.1, 0.05], default_ori=[1, 0, 0, 0])


@unittest.skipUnless(find_spec("mujoco") and DACH_XML.is_file(), "requires MuJoCo and prepared DACH")
class LiftGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        xyz, quat, cls.path = fixture()
        cls.start = np.r_[cls.path.positions[0], np.zeros(7)]
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "robot.xml"
            prepare_model(DACH_XML, source, False)
            mount(source)
            tree = ET.parse(source)
            base = tree.find("worldbody/body[@name='base_Link']")
            base.set("pos", " ".join(map(str, xyz)))
            base.set("quat", " ".join(map(str, quat)))
            tree.write(source)
            original = source.read_bytes()
            cls.guard = LiftGuard(source, TABLE)
            if source.read_bytes() != original:
                raise AssertionError("guard modified the imported robot")

    def test_default_path_and_finger_snapshot(self):
        for travel in (0.0, 0.02, 0.035):
            with self.subTest(travel=travel):
                self.guard.validator([travel] * 2).validate_from(self.path, self.start)
        with self.assertRaisesRegex(ValueError, "finger positions"):
            self.guard.validator([np.nan, 0])

    def test_measured_pose_rejected(self):
        validator = self.guard.validator([0.0, 0.0])
        through_table = self.start.copy()
        through_table[1] -= 0.03
        with self.assertRaisesRegex(ValueError, "dojo_table"):
            validator.validate_from(self.path, through_table)
        wrist = self.start.copy()
        wrist[12:14] = [0.65, 1.0]
        with self.assertRaisesRegex(ValueError, "COUPLED_WRIST_LIMIT"):
            validator.validate_from(self.path, wrist)
        crossing = [-0.63, 3.05, -0.33, -0.31, -1.58, 0, 0, 1.99, 0.16, 1.45, -2.56, 1.29, 0, 0]
        with self.assertRaisesRegex(ValueError, r"_L_Link / .*_R_Link"):
            validator.validate_pose(crossing)
