"""Locate a visible target surface from a calibrated RGB-D frame, without simulator labels.

Use --sam3 with a local Transformers checkpoint for text segmentation. With no
checkpoint the largest mint-colored component is a separate NumPy baseline.
Depth is positive optical-axis distance in metres. The chosen point is a real
depth sample near the middle cross section of a thin, horizontal object.
An occluded object can bias it. It supplies no collision guarantee.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np


def mint_mask(rgb):
    """Find the largest 8-connected mint patch. Other green objects can match."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    # Pale green under this scene's lighting. A pure cyan blade and a
    # strongly saturated yellow handle should both be excluded.
    candidate = (r >= 80) & (b >= 80) & (g - r >= 7) & (g - b >= 4) & (np.abs(r - b) <= 42)
    h, w = candidate.shape
    padded = np.pad(candidate, 1).ravel()
    stride = w + 2
    offsets = (-stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1)
    largest = []
    for start in np.flatnonzero(padded):
        if not padded[start]:
            continue
        padded[start] = False
        region = [int(start)]
        for pixel in region:
            for delta in offsets:
                i = pixel + delta
                if padded[i]:
                    padded[i] = False
                    region.append(i)
        if len(region) > len(largest):
            largest = region
    out = np.zeros_like(padded)
    out[largest] = True
    return out.reshape(h + 2, w + 2)[1:-1, 1:-1]


class Sam3:
    """One local detector, reusable for multiple images. No model downloads."""

    def __init__(self, checkpoint, prompt="scissors", threshold=0.35):
        from transformers import Sam3Model, Sam3Processor

        if not prompt.strip() or not 0 <= threshold <= 1:
            raise ValueError("invalid SAM3 prompt or confidence threshold")
        self.prompt, self.threshold = prompt, threshold
        self.processor = Sam3Processor.from_pretrained(checkpoint, local_files_only=True)
        self.model = Sam3Model.from_pretrained(checkpoint, local_files_only=True).eval()

    def __call__(self, rgb):
        from PIL import Image
        import torch

        inputs = self.processor(images=Image.fromarray(rgb), text=self.prompt, return_tensors="pt")
        with torch.inference_mode():
            outputs = self.model(**inputs)
            result = self.processor.post_process_instance_segmentation(
                outputs, threshold=self.threshold, mask_threshold=0.5, target_sizes=[rgb.shape[:2]]
            )[0]
        scores = result["scores"]
        meta = dict(method="sam3", prompt=self.prompt, threshold=self.threshold, instances=len(scores))
        if not len(scores):
            return np.zeros(rgb.shape[:2], dtype=bool), meta
        i = int(scores.argmax())
        meta["score"] = float(scores[i])
        return result["masks"][i].cpu().numpy().astype(bool), meta


def surface_point(world):
    """Find a central visible pixel, limiting the influence of isolated depth outliers."""
    median = np.median(world, axis=0)
    radius = np.linalg.norm(world - median, axis=1)
    # Suppress fingers and table edges at mask boundaries. For a thin object
    # lying on a table use about three robust sigmas with a 5 mm height floor.
    dz = np.abs(world[:, 2] - median[2])
    keep = np.flatnonzero((radius <= 4 * np.quantile(radius, 0.75)) & (dz <= max(0.005, 4.5 * np.median(dz))))
    points = world[keep] - median
    centered = points - points.mean(axis=0)
    values, axes = np.linalg.eigh(centered.T @ centered)
    # Handles occupy many more pixels than blades. Give both ends equal
    # weight along the long axis, trimming the outermost 1% at both ends.
    projected = points @ axes
    lo, hi = np.quantile(projected, [0.01, 0.99], axis=0)
    middle = (hi + lo) / 2
    # For elongated targets estimate width and height near mid-length so
    # a partially hidden handle does not pull the point to one side.
    section = projected[np.abs(projected[:, 2] - middle[2]) <= (hi[2] - lo[2]) * 0.05]
    if len(section) >= 5 and values[2] > 4 * values[1]:
        middle[:2] = np.median(section[:, :2], axis=0)
    center = middle @ axes.T + median
    offsets = np.linalg.norm(world[keep] - center, axis=1)
    return keep[np.argmin(offsets)], center


def locate(mask, depth, K, world_from_camera, min_pixels=12):
    """Back-project pixel centers with OpenCV axes (+X right, +Y down, +Z forward)."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or mask.shape != depth.shape or depth.dtype.kind != "f":
        raise ValueError("expected a binary mask and matching floating-point depth plane")
    if type(min_pixels) is not int or min_pixels < 1:
        raise ValueError("invalid pixel count")
    k, t = np.asarray(K, dtype=float), np.asarray(world_from_camera, dtype=float)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.isclose(k[1, 0], 0)
    ):
        raise ValueError("invalid camera intrinsics")
    rot = t[:3, :3] if t.shape == (4, 4) else None
    if (
        rot is None
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rot), 1)
    ):
        raise ValueError("invalid camera transform")
    area = int(mask.sum())
    row, col = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    report = dict(mask_pixels=area, depth_pixels=len(row))
    if area < min_pixels:
        return dict(report, status="no_detection")
    rows, cols = np.nonzero(mask)
    report["bbox_xyxy"] = [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]
    if len(row) < max(min_pixels, area / 2):
        return dict(report, status="insufficient_depth")
    pixels = np.column_stack([col + 0.5, row + 0.5, np.ones(len(row))])
    local = (pixels @ np.linalg.inv(k).T) * depth[row, col, None]
    world = local @ rot.T + t[:3, 3]
    # A geometric center can be hidden or fall in a hole. Report both the
    # estimate and the closest measured point, plus their separation.
    nearest, center = surface_point(world)
    return dict(
        report,
        status="located",
        pixel_xy=[int(col[nearest]), int(row[nearest])],
        optical_depth_m=float(local[nearest, 2]),
        point_world_m=world[nearest].tolist(),
        center_world_m=center.tolist(),
        center_offset_m=float(np.linalg.norm(world[nearest] - center)),
    )


def analyze(frame, detector=None):
    rgb, depth, step = frame["rgb"], frame["depth"], np.asarray(frame["step"])
    if step.shape or step.dtype.kind not in "iu" or int(step) < 0:
        raise ValueError("invalid step")
    if rgb.ndim != 3 or rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
        raise ValueError("expected an aligned RGB uint8 image and depth")
    if detector is None:
        mask, meta = mint_mask(rgb), dict(method="mint")
    else:
        mask, meta = detector(rgb)
    report = locate(mask, depth, frame["K"], frame["world_from_camera"])
    report.update(meta, step=int(step), shape=list(depth.shape))
    return report, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new directory for result.json and mask.npy")
    parser.add_argument("--sam3", type=Path, help="local Transformers SAM3 directory for CPU inference")
    parser.add_argument("--prompt", default="scissors")
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    detector = Sam3(args.sam3, args.prompt, args.threshold) if args.sam3 else None
    with np.load(args.frame, allow_pickle=False) as frame:
        report, mask = analyze(frame, detector)
    report.update(elapsed_s=time.monotonic() - started, frame_sha256=sha256(args.frame.read_bytes()).hexdigest())
    np.save(args.out / "mask.npy", mask, allow_pickle=False)
    record = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "result.json").write_text(record + "\n")
    print(record)
    if report["status"] != "located":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
