"""Check the finger-gap decision independently of model responses or physics labels."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import unittest

import numpy as np
from tron2_sim.backends import MODEL_XML

from tron2_robodojo.check_rgbd import make_fk
from tron2_robodojo.spatial import classify

DACH = Path(os.environ.get("TRON2_RUNTIME", "runtime")) / MODEL_XML["dach"].relative_to("runtime")
DATA = Path(__file__).resolve().parents[2] / "validation/sam3-5080"
ORIGIN = np.array([0.45, -0.03, 0.8])
ROTATION = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])


def finger_boxes(q, sliders):
    # The finger axes rotate with the hand. The gap is narrower along world X than world Y.
    half = np.array([0.005, 0.016, 0.025])
    return (
        None,
        (ORIGIN - ROTATION[:, 0] * (0.045 - sliders[0]), ROTATION, half),
        (ORIGIN + ROTATION[:, 0] * (0.045 - sliders[1]), ROTATION, half),
    )


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.sample = dict(step=40, q=[0.0] * 7, sliders_m=[0.0, 0.0], pad_midpoint=ORIGIN)
        self.location = json.loads((DATA / "sam3-0000.json").read_text())
        self.location.update(step=40, point_world_m=ORIGIN, center_world_m=ORIGIN, center_offset_m=0.0)

    def check(self, relation, local=None, fk=finger_boxes):
        if local is not None:
            point = ORIGIN + ROTATION @ np.asarray(local)
            self.location.update(point_world_m=point, center_world_m=point)
        result = classify(self.location, self.sample, fk)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["relation"], relation, result)
        self.assertEqual(result["recommended_close"], {"inside": 1, "above": 0, "ambiguous": None}[relation])
        return result

    def test_rotated_fingers_and_depth_sign(self):
        p = self.check("inside", [0.030, 0, -0.020])
        np.testing.assert_allclose(p["clearance_m"], [0.010, 0.016, 0.005])
        self.check("ambiguous", [0, 0.030, -0.020])
        self.check("above", [0, 0, -0.15])
        self.check("ambiguous", [0, 0, 0.15])
        self.check("ambiguous", [0.10, 0, -0.15])

    def test_reject_edges_and_localization_disagreement(self):
        for delta in (0.023, 0.024, 0.025, 0.026, 0.027):
            self.check("ambiguous", [0, 0, -delta])
        self.check("ambiguous", [0.039, 0, 0])
        self.check("ambiguous", [0, -0.015, 0])
        self.check("inside", [0, 0, -0.020])
        self.location["center_world_m"] = ORIGIN
        self.check("ambiguous")

    def test_measured_slider_travel_and_asymmetry(self):
        self.sample.update(sliders_m=[0.030, 0.010], pad_midpoint=ORIGIN + 0.010 * ROTATION[:, 0])
        result = self.check("inside", [0.010, 0, 0])
        np.testing.assert_allclose(result["gap_half_extents_m"], [0.020, 0.016, 0.025])
        self.check("ambiguous", [-0.012, 0, 0])
        self.sample.update(sliders_m=[0.040, 0.040], pad_midpoint=ORIGIN)
        self.check("ambiguous", [0, 0, 0])

    def test_requires_reliable_synchronized_sam3(self):
        original = self.location
        for change in (
            dict(step=0),
            dict(step=True),
            dict(prompt="knife"),
            dict(status="no_detection"),
            dict(instances=2),
            dict(instances=True),
            dict(score=0.349),
            dict(score=float("nan")),
            dict(score=True),
            dict(method="mint"),
            dict(optical_depth_m=-1),
            dict(depth_pixels=8),
            dict(point_world_m=[0, 0, np.inf]),
            dict(point_world_m=[0, 0, 1e308]),
            dict(center_world_m=None),
            dict(point_world_m=[1, 2]),
        ):
            with self.subTest(change=change):
                self.location = dict(original, **change)
                self.check("ambiguous")

    def test_no_truth_and_reject_inconsistent_feedback(self):
        self.sample["scissors_xyz"] = [100, 100, -500]
        self.check("inside")
        original = self.sample
        for change in (
            dict(q=[0.0] * 6),
            dict(q=[np.nan] * 7),
            dict(sliders_m=[0.041, 0]),
            dict(pad_midpoint=ORIGIN + [0, 0.002, 0]),
        ):
            with self.subTest(change=change):
                self.sample = dict(original, **change)
                self.check("ambiguous")

    def test_corrupt_finger_geometry(self):
        def misaligned(q, slides):
            palm, first, (b, rotation, half) = finger_boxes(q, slides)
            return palm, first, (b + [0, 0, 0.001], rotation, half)

        self.check("ambiguous", fk=misaligned)

    @unittest.skipUnless(find_spec("mujoco") and DACH.is_file(), "requires MuJoCo and prepared DACH")
    def test_recorded_visible_and_occluded_scissors(self):
        fk = make_fk(DACH)
        samples = json.loads((DATA / "result.json").read_text())["samples"]
        for s, expected in ((samples[0], "inside"), (samples[-1], "ambiguous")):
            self.sample = {k: s[k] for k in ("q", "sliders_m", "pad_midpoint", "step")}
            self.location = json.loads((DATA / f"sam3-{s['step']:04d}.json").read_text())
            self.check(expected, fk=fk)
