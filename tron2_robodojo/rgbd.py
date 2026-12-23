"""Fixed external RGB-D camera. Imports Kit only after the stage is ready."""

import numpy as np


def calibration(eye, look_at, size, focal_px):
    """Return pixel-edge origin intrinsics and the OpenCV camera-to-world pose."""
    z = np.subtract(look_at, eye, dtype=float)
    if (
        z.shape != (3,)
        or not np.isfinite(z).all()
        or np.linalg.norm(z[:2]) < 1e-9
        or len(size) != 2
        or any(type(dim) is not int or dim < 1 for dim in size)
        or not np.isfinite(focal_px)
        or focal_px <= 0
    ):
        raise ValueError("expected a finite, nonvertical view and valid intrinsics")
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = eye
    w, h = size
    K = np.array([[focal_px, 0.0, w / 2], [0.0, focal_px, h / 2], [0.0, 0.0, 1.0]])
    return K, T


class Capture:
    def __init__(self, env, out, report):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        from env.camera_manager.capture.render_sync import zero_delay_active

        self.env = env
        self.sim = getattr(env.sim, "unwrapped", env.sim).sim
        self.out = out
        self.report = report
        self.size = (960, 640)
        self.K, self.T = calibration((0.00, -0.56, 1.61), (0.02, -0.04, 0.78), self.size, 735.0)
        report.update(cameras=True, zero_delay=zero_delay_active(), frames=[])
        if not report["zero_delay"]:
            raise RuntimeError("RGB-D requires the Isaac Lab zero-delay rendering experience")
        print("Initializing capture", report["zero_delay"], flush=True)
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, "/World/TRON2Camera")
        camera.CreateFocalLengthAttr(24.0)
        camera.CreateHorizontalApertureAttr(24.0 * self.size[0] / self.K[0, 0])
        camera.CreateVerticalApertureAttr(24.0 * self.size[1] / self.K[1, 1])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.025, 8.0))
        usd = self.T @ np.diag([1.0, -1.0, -1.0, 1.0])
        camera.AddTransformOp().Set(Gf.Matrix4d(*usd.T.flatten().tolist()))
        self.product = rep.create.render_product(str(camera.GetPath()), self.size)
        self.color = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
        self.color.attach([self.product])
        self.depth.attach([self.product])
        print("Warming up RGB-D", flush=True)
        self.render(6)

    def render(self, n):
        from env.camera_manager.capture.render_sync import dispatcher_time, wait_for_latest_cameras

        before = int(self.sim.current_time_step_index)
        a = dispatcher_time()
        passes = wait_for_latest_cameras(self.env, min_passes=n)
        b = dispatcher_time()
        if before != int(self.sim.current_time_step_index):
            raise RuntimeError("camera advanced physics")
        return dict(physics_step=before, renders=passes, before=a, after=b)

    def save(self, frame, midpoint):
        from PIL import Image

        step = int(frame.step_id)
        # Keep the reference sequence and continue sampling while a model is active.
        if step != 2320 and step % 400:
            return
        info = self.render(2)
        if (
            info["before"] is None
            or info["after"] is None
            or not info["after"] > info["before"]
            or info["physics_step"] != self.report["reset_host_step"] + step
        ):
            raise RuntimeError("unconfirmed RGB-D delivery or incorrect physics step")
        rgb = np.asarray(self.color.get_data())[..., :3].copy()
        depth = np.asarray(self.depth.get_data()).squeeze().copy()
        print("RGBD", step, info, rgb.shape, depth.shape, flush=True)
        if depth.shape != self.size[::-1] or rgb.shape != (*depth.shape, 3):
            raise RuntimeError("empty render")
        if rgb.dtype != np.uint8 or depth.dtype != np.float32 or not np.any(np.isfinite(depth) & (depth > 0)):
            raise RuntimeError("invalid RGB-D buffers")
        path = self.out / f"frame-{step:04d}"
        np.savez_compressed(
            path.with_suffix(".npz"),
            rgb=rgb,
            depth=depth,
            K=self.K,
            world_from_camera=self.T,
            step=step,
            q=frame.q,
            dq=frame.dq,
            capture_time_s=frame.sim_time_s,
            episode_id=frame.episode_id,
            pad_midpoint_m=midpoint,
            physics_step=info["physics_step"],
        )
        Image.fromarray(rgb).save(path.with_suffix(".png"))
        self.report["frames"].append(dict(step=step, capture_time_s=frame.sim_time_s, **info))

    def close(self):
        self.depth.detach([self.product.path])
        self.color.detach([self.product.path])
        self.product.destroy()


def offline_stand(root, folder):
    """Substitute only the stand reference while loading the original layout."""
    from pathlib import Path
    from unittest.mock import patch

    from pxr import Sdf, UsdUtils

    from env.scene_manager.objects import geometry

    source = (root / "Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd").resolve()
    dest = folder / "stand.usdc"
    layer = Sdf.Layer.OpenAsAnonymous(str(source))
    UsdUtils.ModifyAssetPaths(layer, lambda p: "" if p.startswith(("https:", "http:", "/home/")) else p)
    if not layer.Export(str(dest)):
        raise RuntimeError("cannot stage local stand materials")
    add = geometry.add_reference_to_stage

    def local(usd_path, *args, **kwargs):
        if Path(usd_path).resolve() == source:
            print("Using local stand materials", flush=True)
            usd_path = str(dest)
        return add(usd_path, *args, **kwargs)

    return patch.object(geometry, "add_reference_to_stage", local)
