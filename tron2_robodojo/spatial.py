"""Check a visible SAM3 scissors point against the measured DACH finger gap.

The question is "close only if the scissors are between the fingers". This
is a geometric recommendation for a single open-hand observation, not an
actuator command or a guarantee of contact. "above" means the *gripper* is
above the target. Callers must bind the image to its episode and select the
appropriate instruction before using this result.
"""

import numpy as np

# Conservative fixture-specific guard bands, not a calibrated error model.
EDGE_MARGIN_M = 0.002
MAX_MIDPOINT_ERROR_M = 0.001


def _numeric(value, *shapes):
    a = np.asarray(value)
    if a.shape not in shapes or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("invalid measurement")
    return a.astype(float, copy=False)


def _detection(location):
    if (
        location["method"] != "sam3"
        or location["prompt"] != "scissors"
        or location["status"] != "located"
        or type(location["instances"]) is not int
        or location["instances"] != 1
        or not 0.35 <= _numeric(location["score"], ()) <= 1
    ):
        raise ValueError("unreliable detection")
    area, count = location["mask_pixels"], location["depth_pixels"]
    if (
        type(area) is not int
        or type(count) is not int
        or not max(12, area / 2) <= count <= area
        or _numeric(location["optical_depth_m"], ()) <= 0
    ):
        raise ValueError("insufficient depth")
    point = _numeric(location["point_world_m"], (3,))
    center = _numeric(location["center_world_m"], (3,))
    return point, float(np.linalg.norm(point - center))


def _gap(sample, fk):
    q = _numeric(sample["q"], (7,), (14,), (16,))
    sliders = _numeric(sample["sliders_m"], (2,))
    # PhysX can overshoot the slide end stops slightly.
    if np.any(sliders < -1e-5) or np.any(sliders > 0.04 + 1e-5):
        raise ValueError("invalid slider travel")
    _, (a, rotation, half), (b, other_rotation, other_half) = fk(q[:7], sliders)
    a, b = _numeric(a, (3,)), _numeric(b, (3,))
    rotation, half = _numeric(rotation, (3, 3)), _numeric(half, (3,))
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(rotation), 1)
        or not np.allclose(rotation, _numeric(other_rotation, (3, 3)), atol=1e-7)
        or not np.allclose(half, _numeric(other_half, (3,)), atol=1e-7)
        or np.any(half <= 0)
    ):
        raise ValueError("invalid finger boxes")
    span = (b - a) @ rotation
    if not np.allclose(span[1:], 0, atol=1e-7):
        raise ValueError("misaligned finger boxes")
    bounds = np.array([abs(span[0]) / 2 - half[0], half[1], half[2]])
    midpoint = (a + b) / 2
    error = float(np.linalg.norm(midpoint - _numeric(sample["pad_midpoint"], (3,))))
    if error >= MAX_MIDPOINT_ERROR_M:
        raise ValueError("finger midpoint mismatch")
    return midpoint, rotation, bounds, error


def classify(location, sample, fk):
    """Return JSON-ready relation, recommended_close (1/0/None) and diagnostics.

    Pass a localize.analyze result, the corresponding step/q/sliders_m/
    pad_midpoint readings, and one check_rgbd.make_fk instance per worker.
    The sample may contain simulator annotations. None of them are used.
    """
    refused = dict(relation="ambiguous", recommended_close=None)
    try:
        step = sample["step"]
        if type(step) is not int or step < 0 or type(location["step"]) is not int or location["step"] != step:
            return dict(refused, reason="step mismatch")
        with np.errstate(over="raise", invalid="raise"):
            point, offset = _detection(location)
            midpoint, rotation, bounds, error = _gap(sample, fk)
            local = (point - midpoint) @ rotation
            clearance = bounds - np.abs(local)
            margin = EDGE_MARGIN_M + error + offset
            if not np.isfinite(margin) or not np.isfinite(clearance).all():
                return dict(refused, reason="invalid measurement")
    except ValueError as exc:
        return dict(refused, reason=str(exc))
    except (KeyError, TypeError, OverflowError, FloatingPointError):
        return dict(refused, reason="invalid measurement")

    info = dict(
        step=step,
        point_local_m=local.tolist(),
        gap_half_extents_m=bounds.tolist(),
        clearance_m=clearance.tolist(),
        midpoint_error_m=error,
        margin_m=margin,
    )
    # The entire uncertainty band must fit inside both lateral boundaries.
    # Point transforms can round exact boundary cases in either direction.
    margin += 1e-12
    if np.min(clearance[:2]) <= margin:
        return dict(refused, reason="outside or near lateral boundary", **info)
    if clearance[2] > margin:
        return dict(relation="inside", recommended_close=1, reason="inside finger gap", **info)
    # The DACH fingertips extend along local -Z. Only call a point below the
    # tips if the hand is also above it in world coordinates.
    if local[2] < -bounds[2] - margin and midpoint[2] - point[2] > bounds[2] + margin:
        return dict(relation="above", recommended_close=0, reason="point below fingertips", **info)
    return dict(refused, reason="near fingertips or toward palm", **info)
