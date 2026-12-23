"""Sampled preflight for the fixed layout-0 lift, independent of Kit dynamics.

Only check the arm collision geoms against the other arm and the static
table box. Fingers are frozen at their observed travel at submission. This
does not model the payload, clutter, tracking error or within-arm contact.
"""

from xml.etree import ElementTree as ET

import numpy as np
from tron2_sim import MuJoCoCollisionCheck, PathValidator

from .robodojo_scissors import PADS


class LiftGuard:
    def __init__(self, source, table):
        import mujoco as mj

        # The Kit importer wrote the fixed base pose into the private MJCF.
        # Compile a separate copy in memory, resolving its relative meshes.
        root = ET.parse(source).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str((source.parent / compiler.get("meshdir", ".")).resolve()))
        pos = np.asarray(table["default_pos"], dtype=float)
        size = np.asarray(table["scale"], dtype=float)
        if (
            pos.shape != (3,)
            or size.shape != (3,)
            or not np.isfinite([pos, size]).all()
            or not np.all(size > 0)
            or not table.get("static", True)
            or list(table["default_ori"]) != [1, 0, 0, 0]
        ):
            raise ValueError("expected a fixed axis-aligned table")
        ET.SubElement(
            root.find("worldbody"),
            "geom",
            name="dojo_table",
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size / 2)),
        )
        self.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.slides = [self.model.joint(name).qposadr[0] for name in PADS]
        self.details = dict(
            table_center_m=pos.tolist(),
            table_size_m=size.tolist(),
            clearance_m=0.001,
            scope="inter-arm and arm-table only, fixed finger snapshot, no payload or clutter",
        )

    def validator(self, sliders):
        if np.shape(sliders) != (2,) or not np.isfinite(sliders).all():
            raise ValueError("expected two finite finger positions")
        self.data.qpos[self.slides] = sliders
        collision = MuJoCoCollisionCheck(
            self.model, self.data, obstacle_geoms=["dojo_table"], clearance_m=self.details["clearance_m"]
        )
        return PathValidator(collision)
