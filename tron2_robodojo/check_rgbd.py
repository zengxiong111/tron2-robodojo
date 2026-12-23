"""Offline geometry audit for the fixed layout-0 RGB-D pickup camera.

    python -m tron2_robodojo.check_rgbd results/pickup --out results/check.json

Uses MuJoCo solely for forward kinematics on the prepared DACH model. Compares
image-plane depth against a known flat patch and against both finger boxes
projected from measured joint angles, without a ground-truth segmentation mask.
The wrist and held object can occlude part of either finger. Report all residuals
and allow up to 25% of predicted finger pixels per frame to miss by >= 1 mm.
Where the midpoint moves by at least 15 mm, require a median error above
5 mm when pairing that pose with the previous saved depth. At least two
such controls are needed. Static waiting frames may repeat at a fixed pose.
This detects stale renders at the sample spacing, not sub-frame timing errors
or independent RGB exposure latency. RGB is checked for size, content and reuse.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from tron2_sim import NAMES
from tron2_sim.backends import MODEL_XML
from tron2_sim.backends.lab_model import prepare_model

from .robodojo_scissors import PADS, fixture, mount

STEPS = (0, 400, 800, 1200, 1600, 2000, 2320)
TABLE_Z = 0.765
MIN_HIT_FRACTION = 0.75


class StaleControlFailure(ValueError):
    """Keep all frame diagnostics when one or more motion controls fail."""

    def __init__(self, report):
        self.report = report
        super().__init__(f"stale-frame control did not discriminate at steps {report['failed_control_steps']}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def array(value, shape):
    a = np.asarray(value, dtype=float)
    require(a.shape == shape and np.isfinite(a).all(), f"expected finite array of shape {shape}")
    return a


def make_fk(xml):
    """Create a private model using the same finger geometry as the Kit importer."""
    import mujoco as mj

    position, quat, _ = fixture()
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "check.xml"
        prepare_model(xml, source)
        mount(source)
        tree = ET.parse(source)
        root = tree.find("worldbody/body[@name='base_Link']")
        root.set("pos", " ".join(map(str, position)))
        root.set("quat", " ".join(map(str, quat)))
        tree.write(source)
        model = mj.MjModel.from_xml_path(str(source))

    data = mj.MjData(model)
    joints = [model.joint(k).qposadr[0] for k in (*NAMES[:7], *PADS)]
    geoms = [model.body_geomadr[model.body(k).id] for k in ("grip", *PADS)]
    require(all(i >= 0 and model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX for i in geoms), "expected hand boxes")

    def evaluate(q, sliders):
        data.qpos[joints] = np.r_[q[:7], sliders]
        mj.mj_forward(model, data)
        return [
            (data.geom_xpos[i].copy(), data.geom_xmat[i].reshape(3, 3).copy(), model.geom_size[i].copy()) for i in geoms
        ]

    return evaluate


def rays(u, v, K, T):
    """Unit optical-Z rays in world coordinates through pixel centers."""
    directions = np.stack(((u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(u)), axis=-1)
    return directions @ T[:3, :3].T


def plane_error_mm(depth, K, T):
    v, u = np.mgrid[: depth.shape[0] : 2, : depth.shape[1] : 2]
    xyz = T[:3, 3] + rays(u, v, K, T) * depth[::2, ::2, None]
    # A strip of the tabletop beyond the clutter. Do not filter pixels by height.
    roi = (np.abs(xyz[..., 0]) < 0.57) & (xyz[..., 1] > 0.24) & (xyz[..., 1] < 0.43)
    return np.abs(xyz[..., 2][roi] - TABLE_Z) * 1000


def box_depth(origin, directions, box):
    """Nearest positive intersection with an oriented box, infinity for a miss."""
    center, rotation, half_extent = box
    start = (origin - center) @ rotation
    dirs = directions @ rotation
    dirs = np.where(dirs == 0, 1e-30, dirs)
    a, b = (-half_extent - start) / dirs, (half_extent - start) / dirs
    near = np.minimum(a, b).max(axis=-1)
    far = np.maximum(a, b).min(axis=-1)
    return np.where((near > 0) & (near < far), near, np.inf)


def finger_pixels(size, K, T, boxes):
    """Crop to the projected hand, then exclude rays blocked by its palm."""
    origin = T[:3, 3]
    signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    corners = np.vstack([c + (signs * h) @ R.T for c, R, h in boxes])
    uvz = (corners - origin) @ T[:3, :3] @ K.T
    require(np.all(uvz[:, 2] > 0), "hand behind camera")
    uv = uvz[:, :2] / uvz[:, 2:]
    x0, y0 = np.maximum(0, np.floor(uv.min(axis=0))).astype(int)
    x1, y1 = np.minimum(size, np.ceil(uv.max(axis=0))).astype(int)
    require(x1 > x0 and y1 > y0, "hand outside frame")
    v, u = np.mgrid[y0:y1, x0:x1]
    directions = rays(u, v, K, T)
    layers = np.stack([box_depth(origin, directions, b) for b in boxes])
    expected = layers.min(axis=0)
    visible = np.isfinite(expected) & (layers.argmin(axis=0) != 0)
    return v[visible], u[visible], expected[visible]


def check_clock(report):
    require(
        report["integration"] == "passed"
        and report["mode"] == "pickup"
        and report["cameras"] is True
        and report["zero_delay"] is True
        and report["dt_s"] == 0.001,
        "expected a completed zero-delay pickup capture",
    )
    steps = []
    previous = -np.inf
    timestamps = []
    for frame in report["frames"]:
        step = frame["step"]
        before, after = array([frame["before"], frame["after"]], (2,))
        require(previous <= before < after and frame["renders"] > 0, "stale render dispatcher")
        require(
            type(step) is int and frame["physics_step"] == report["reset_host_step"] + step, "misaligned physics step"
        )
        steps.append(step)
        timestamps.append("capture_time_s" in frame)
        previous = after
    require(set(STEPS).issubset(steps) and steps == sorted(set(steps)), "incomplete capture sequence")
    require(all(timestamps) or not any(timestamps), "mixed capture versions")
    if any(timestamps):
        episode = report["episode"]
        require(episode["initial"]["episode_id"] == episode["final"]["episode_id"], "inconsistent episode identifiers")
        expected = sorted(set(range(0, episode["physics_steps"], 400)) | {2320})
        require(steps == expected, "unexpected capture schedule")


def check_metadata(frame, record, report, sample):
    """Original captures had step and q only. Later captures also identify the episode."""
    keys = {"episode_id", "physics_step", "dq", "capture_time_s", "pad_midpoint_m"}
    if "capture_time_s" not in record:
        require(not keys.intersection(frame.keys()), "missing capture timestamp")
        return
    require(keys.issubset(frame.keys()), "incomplete frame metadata")
    require(
        np.array_equal(frame["episode_id"], report["episode"]["initial"]["episode_id"])
        and np.array_equal(frame["physics_step"], record["physics_step"]),
        "capture belongs to another episode or physics step",
    )
    require(
        np.array_equal(frame["capture_time_s"], record["capture_time_s"])
        and abs(record["capture_time_s"] - record["step"] * report["dt_s"]) < 1e-8,
        "misaligned simulation time",
    )
    require(np.array_equal(frame["pad_midpoint_m"], sample["pad_midpoint"]), "wrong capture midpoint")
    array(frame["dq"], (16,))


def stats(errors):
    return dict(count=int(errors.size), p50_mm=float(np.median(errors)), p95_mm=float(np.percentile(errors, 95)))


def audit(folder, xml):
    report = json.loads((folder / "result.json").read_text())
    check_clock(report)
    fk = make_fk(xml)
    samples = {s["step"]: s for s in report["samples"]}
    rows, tables, fingers = [], [], []
    seen = {}
    previous = previous_midpoint = None
    controls = []
    failed_controls = []
    for record in report["frames"]:
        step = record["step"]
        sample = samples[step]
        with np.load(folder / f"frame-{step:04d}.npz", allow_pickle=False) as frame:
            require(frame["step"].shape == () and frame["step"].item() == step, "wrong capture step")
            check_metadata(frame, record, report, sample)
            rgb, depth = frame["rgb"], frame["depth"]
            q = array(frame["q"], (16,))
            K = array(frame["K"], (3, 3))
            T = array(frame["world_from_camera"], (4, 4))
        require(
            depth.ndim == 2 and depth.dtype.kind == "f" and np.isfinite(depth).all() and np.min(depth) > 0,
            "invalid image-plane depth",
        )
        require(rgb.dtype == np.uint8 and rgb.shape == (*depth.shape, 3) and np.ptp(rgb) > 0, "invalid RGB")
        if previous is None:
            require(
                K[0, 0] > 0
                and K[1, 1] > 0
                and np.allclose(K[2], [0, 0, 1])
                and K[0, 1] == K[1, 0] == 0
                and np.allclose(T[3], [0, 0, 0, 1])
                and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
                and np.linalg.det(T[:3, :3]) > 0,
                "invalid pinhole calibration",
            )
            initial_K, initial_T = K, T
        else:
            require(
                previous.shape == depth.shape and np.array_equal(K, initial_K) and np.array_equal(T, initial_T),
                "fixed camera calibration changed",
            )

        require(np.array_equal(q[:7], sample["q"]), "joint record does not match capture")
        boxes = fk(q, array(sample["sliders_m"], (2,)))
        centers = np.stack([b[0] for b in boxes[1:]])
        for image in (rgb, depth):
            digest = sha256(image.tobytes()).digest()
            if digest in seen:
                require(np.max(np.abs(centers - seen[digest])) < 0.00025, f"reused RGB or depth at step {step}")
            else:
                seen[digest] = centers
        midpoint = centers.mean(axis=0)
        fk_error = 1000 * np.linalg.norm(midpoint - array(sample["pad_midpoint"], (3,)))
        require(fk_error < 1, f"finger midpoint mismatch at step {step}")
        table = plane_error_mm(depth, K, T)
        require(table.size >= 1000 and np.percentile(table, 95) < 1, f"table mismatch at step {step}")
        v, u, expected = finger_pixels(depth.shape[::-1], K, T, boxes)
        delta = 1000 * (depth[v, u] - expected)
        errors = np.abs(delta)
        hits = int(np.sum(errors < 1))
        require(errors.size >= 100 and hits >= errors.size * MIN_HIT_FRACTION, f"finger depth mismatch at step {step}")
        row = dict(
            step=step,
            table=stats(table),
            finger=stats(errors),
            fk_midpoint_mm=float(fk_error),
            finger_hits_1mm=hits,
            previous_hits_1mm=None,
            nearer_misses=int(np.sum(delta <= -1)),
            farther_misses=int(np.sum(delta >= 1)),
        )
        if previous is not None:
            stale = 1000 * np.abs(previous[v, u] - expected)
            row["previous_hits_1mm"] = int(np.sum(stale < 1))
            row["previous_depth_p50_mm"] = float(np.median(stale))
            row["midpoint_delta_mm"] = float(1000 * np.linalg.norm(midpoint - previous_midpoint))
            if row["midpoint_delta_mm"] >= 15:
                controls.append(step)
                if row["previous_depth_p50_mm"] <= 5:
                    failed_controls.append(step)
        previous, previous_midpoint = depth, midpoint
        tables.append(table)
        fingers.append(errors)
        rows.append(row)

    result = dict(
        status="failed" if failed_controls else "passed",
        scope="fixed camera, layout 0, image-plane depth",
        frames=rows,
        motion_control_steps=controls,
        failed_control_steps=failed_controls,
        has_sim_timestamps="capture_time_s" in report["frames"][0],
        table=stats(np.concatenate(tables)),
        finger=stats(np.concatenate(fingers)),
        finger_hits_1mm=sum(r["finger_hits_1mm"] for r in rows),
        max_fk_midpoint_mm=max(r["fk_midpoint_mm"] for r in rows),
    )
    if failed_controls:
        result["error"] = StaleControlFailure.__name__
        raise StaleControlFailure(result)
    require(len(controls) >= 2, "insufficient movement for stale-frame controls")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    runtime = Path(os.environ.get("TRON2_RUNTIME", "runtime"))
    parser.add_argument("--xml", type=Path, default=runtime / MODEL_XML["dach"].relative_to("runtime"))
    args = parser.parse_args()
    if args.out.resolve() == (args.folder / "result.json").resolve():
        parser.error("choose an output distinct from the original result.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = audit(args.folder, args.xml)
    except StaleControlFailure as exc:
        args.out.write_text(json.dumps(exc.report, indent=2, allow_nan=False) + "\n")
        parser.error(str(exc))
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        args.out.write_text(json.dumps(dict(status="failed", error=type(exc).__name__)) + "\n")
        parser.error(str(exc))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
