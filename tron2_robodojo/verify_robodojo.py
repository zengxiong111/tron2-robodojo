"""Live TRON2 control integration on RoboDojo's General Pickup scene.

    python -m tron2_robodojo.verify_robodojo --pickup --out results/dojo

Use Isaac Lab 2.3, the Fast-RUA checkout of RoboDojo with its official
arx_x5/0/general_pickup_0.json assets, and the prepared DACH QEMU guest.
Use --rgbd with --pickup to capture a fixed external camera. Control checks remain
separate from the official episode result for picking up the scissors.
"""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np

from tron2_sim import IsaacLabAdapter, JointTrajectory, NAMES, ResetSpec, VMPool
from tron2_sim.backends import MODEL_XML
from tron2_sim.backends.lab_model import ANCHOR, FINGERS, import_dach, prepare_model
from .robodojo_control import run_general_pickup

ROOT = Path(__file__).resolve().parents[1]

REVISION = "09bd5f5e762b949f5858ece31347ce62057b3a5e"
LAYOUT = "Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_0.json"
ASSET_REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
HASHES = {
    LAYOUT: "7d8ff4adb75e08ac7c7bdb0f8a0429cd7fedd6c9138a074d9f143c0fb8761ddd",
    "src/eval_client/eval_env.py": "3ae75304d8a840ede2589441f987824f50b2a89cc2ef37f4d43ce0a8dbc4fd88",
    "env/environment/isaac/direct_rl_env.py": "151096897a8da352aed474dc840a74a02164af422af7fa9cae38a9681871b0ca",
    "task/RoboDojo/tasks/general_pickup.py": "1a9eef7fe518f9d2c6805ad1a8f97c1045fa83726f84b9c63f67ffdfabbc40a7",
    "Assets/Object/RoboDojo/Clutter/ball/00001/object.usdz":
        "e081ac1e847b5e3042bbc726f7404d83916dbb611bdade6071faadebc5189b46",
    "Assets/Object/RoboDojo/Clutter/cutter/00000/object.usdz":
        "9723ebdf203c8f128eb24b0028ce4d6cd8a23f0e52f43c215eb24ed5ed34839d",
    "Assets/Object/RoboDojo/Clutter/garage/00017/object.usdz":
        "7f0fb319dfd7f5f91746dfdac4a18e6a81876f392ee9dec695efd1995f98704e",
    "Assets/Object/RoboDojo/Clutter/jeans/00000/object.usdz":
        "0acb83ed7af7b9c402592176e20d53276bc1b16aa412df24415e69812523d25e",
    "Assets/Object/RoboDojo/Clutter/mini_fan/00000/object.usdz":
        "2ba6a0641b7bb131a48fac86a2999688a57688088d081b5ca44d8969f5dd1a71",
    "Assets/Object/RoboDojo/Clutter/pen/00002/object.usdz":
        "d4c612004fb864e4e7db30e455aadcc0571e195f62246da9029aabf614f1583e",
    "Assets/Object/RoboDojo/Clutter/piano/00000/object.usdz":
        "d5f7efa06b37a09b915003a31990b04bf73c129b5d61c865fd21faa10cfa9e2e",
    "Assets/Object/RoboDojo/Clutter/racket/00003/object.usdz":
        "60453a47ecdb1c313901d32d8d70fc4f997f339711f71472f273d5ebcd458923",
    "Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd":
        "6c4b9ec4cd325f6e47d862b87e7dddbe9adc5e9a5aa0f04224c47d0f16a600a8",
    "Assets/Object/RoboDojo/Rigid/scissor/00000/object.usdz":
        "2a66fb3a38baf987cbf6788365fa39e476f770396dd883df9659a317b490594e",
    "Assets/Room/Simple_Room_nolight/simple_room_nolight.usd":
        "699c27f4a28af012a8e6fb7e5daaab9f87e0a6fcb6fa874912e73a70fe48e88d",
}
# The fixed DACH torso stands outside the near edge of the original table.
BASE = (0., -.90, 1.21)
ROT = (2**-.5, 0., 0., 2**-.5)
ROBOT = "DACH_TRON2A"


def _config(root, device, pickup=False):
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    folder = root / "env_cfg"
    cfg = load_yaml(str(folder / "arx_x5.yml"))
    cfg.update(task_name="general_pickup", num_envs=1, device_id=0, eval_batch=False, seed=0,
               eval_num=1, policy_name="tron2_control", physx_monitor_enabled=False)
    parts = {k: load_yaml(str(folder / k / (v + ".yml"))) for k, v in cfg["config"].items()}
    parts.update(task_env=load_yaml(str(root / "task/RoboDojo/config/general_pickup.yml")),
                 eval_cfg=cfg, deploy_cfg=dict(port=0, host="127.0.0.1"))
    config, _ = process_config(process_randomization(OmegaConf.create(parts)), task_name="general_pickup")
    config.sim.update(dt=.001, decimation=1, render_interval=40, seed=[0], device=device)
    config.sim.scene.num_envs = 1
    config.camera = dict(annotator={}, default_frequency=25)
    config.robot.robots = [dict(robot_name=ROBOT, robot_type="arm", coupled=True, need_planner=False,
                                pickup=pickup)]
    return config


class _Arm:
    """Two RoboDojo arm descriptors share one articulation and two slide probes."""

    def __init__(self, cfg):
        self.robot_name = cfg.robot_name
        self.robot_type = "arm"
        self.is_coupled = True
        self.entity_origin_pose = list(BASE + ROT)
        self.base_link = "base_Link"
        self.ee_link_name = f"wrist_roll_{'LR'[self.side]}_Link"
        self.arm_joints_name = list(NAMES[7*self.side:7*self.side+7])
        self.gripper_joints_name = [FINGERS[self.side]]
        if getattr(cfg, "pickup", False):
            from .robodojo_scissors import PADS, fixture
            pos, quat, _ = fixture()
            self.entity_origin_pose = pos + quat
            if self.side == 0:
                self.gripper_joints_name = list(PADS)
        self.ee_type = "hand"  # raw joint observation, no X5 mimic conversion
        self.delta_matrix = self.inv_delta_matrix = np.eye(3)
        self.camera = None


class Left(_Arm):
    side = 0


class Right(_Arm):
    side = 1


def _register(app, source, effort, pickup=False):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")
    app.update()

    @sim_utils.clone
    def spawn(prim_path, cfg, translation=None, orientation=None):
        return import_dach(source, prim_path, translation, orientation)

    def get_robot_config():
        drives = {
            "controller": ImplicitActuatorCfg(joint_names_expr=list(NAMES), stiffness=0., damping=0.,
                                              effort_limit_sim=dict(zip(NAMES, abs(effort).max(axis=1).tolist()))),
            "fingers": ImplicitActuatorCfg(joint_names_expr=list(FINGERS), stiffness=4., damping=.2,
                                           effort_limit_sim=1.),
        }
        if pickup:
            from .robodojo_scissors import PADS
            drives["fingers"] = ImplicitActuatorCfg(joint_names_expr=[FINGERS[1]], stiffness=4.,
                                                    damping=.2, effort_limit_sim=1.)
            drives["pads"] = ImplicitActuatorCfg(joint_names_expr=list(PADS), stiffness=400.,
                                                 damping=8., effort_limit_sim=10.)
        return ArticulationCfg(prim_path="/World/TRON2", articulation_root_prim_path=ANCHOR,
                               spawn=sim_utils.SpawnerCfg(func=spawn), actuators=drives)

    # The upstream module imports cuRobo even when planners are disabled.
    # Keep the optional dependency out of this process and fail if requested.
    def no_planner(*args, **kwargs):
        raise RuntimeError("this run must use the stock TRON2 controller")

    planner = ModuleType("env.planner_manager.curobo_planner")
    planner.CuroboPlanner = no_planner
    sys.modules.setdefault(planner.__name__, planner)
    from env.robot_manager import robot_manager

    desc = ModuleType("env.robot_manager.robot_class.tron2")
    desc.Left, desc.Right = Left, Right
    asset = ModuleType("env.robot_manager.robot_config.tron2")
    asset.get_robot_config = get_robot_config
    sys.modules[desc.__name__] = desc
    sys.modules[asset.__name__] = asset
    robot_manager.ROBOT_CLASS_REGISTRY[ROBOT] = dict(module="tron2", classes=("Left", "Right"))
    robot_manager.ROBOT_CONFIG_REGISTRY[ROBOT] = "tron2"


def _drive(env, adapter, report, runtime_dir="runtime"):
    start = np.zeros(14)
    bent = start.copy()
    bent[[3, 10]] = [-.06, -.05]
    handles, samples = [], []

    def action(runtime, frame):
        if frame.step_id in (200, 3200):
            if handles and (not handles[-1].done() or not handles[-1].result().reached):
                raise RuntimeError("outgoing trajectory did not settle")
            target = bent if not handles else start
            path = JointTrajectory.rest_to_rest(frame.q[:14], target, 1.2)
            handles.append(runtime.submit_trajectory(path, observed=frame))
        samples.append((frame.q[3], frame.q[10]))

    with VMPool(runtime=runtime_dir) as pool:
        result = run_general_pickup(env, pool, adapter, action, steps=8000, initial=ResetSpec(arm_q=start, seed=0))
    report["episode"] = result
    report["motions"] = [h.result().to_dict() for h in handles]
    report["min_elbow_rad"] = np.min(samples, axis=0).tolist()
    error = max(abs(np.asarray(result["final"]["q"][:14])))
    report["final_error_rad"] = float(error)
    if (len(handles) != 2 or not all(h.result().reached and h.result().published_frames > 1 for h in handles)
            or np.any(np.min(samples, axis=0) > bent[[3, 10]] + .01) or not error <= .01
            or result["final"]["command_seq"] <= result["initial"]["command_seq"]
            or not result["done"] or result["physics_steps"] != result["final"]["step_id"]):
        raise RuntimeError("TRON2 arm integration acceptance failed")


def _trial(app, args, source, report, policy):
    root = args.robodojo.resolve()
    sys.path[:0] = [str(root), str(root / "XPolicyLab")]
    _, position, speed, effort = prepare_model(args.xml.resolve(), source, False)
    if args.pickup:
        from .robodojo_scissors import mount, drive, fixture
        mount(source)
        report["base_xyz"], report["base_wxyz"], _ = fixture()
    _register(app, source, effort, args.pickup)
    from src.eval_client import eval_env

    # Like Fast-RUA, drive the controller in-process, without a policy socket.
    eval_env.WsModelClient = lambda **kw: SimpleNamespace(call=lambda **kw: None)
    config = _config(root, args.device, args.pickup)
    if args.rgbd:
        config.sim.use_fabric = True
    env = eval_env.create_eval_env(config, app)
    try:
        env.robot_action_dim_info = dict(arm_dim=[7, 7], ee_dim=[2 if args.pickup else 1, 1])
        if Path(env.seed_manager.seed_info[0]["scene_layout"]).resolve() != (root / LAYOUT).resolve():
            raise RuntimeError("unexpected layout 0")
        print("Resetting General Pickup with verified assets", flush=True)
        if args.rgbd:
            from .rgbd import offline_stand
            with offline_stand(root, source.parent):
                env.reset(seed=[0])
        else:
            env.reset(seed=[0])
        host = getattr(env.sim, "unwrapped", env.sim)
        robot = host.scene["robot0"]
        if not robot.is_fixed_base:
            raise RuntimeError("DACH must be a fixed-base articulation")
        report["fixed_base"] = True
        layout = env.scene_manager.layout_manager
        name = layout.get_instance_name(env_idx=0, label="target")
        if not name or "scissor" not in name.lower():
            raise RuntimeError("expected the layout 0 scissors")
        rigid = layout.get_layout_records(0, "Rigid")
        if len(rigid) != 9:
            raise RuntimeError("expected scissors and eight other rigid bodies")
        target_xyz = np.asarray(layout.get_instance_pose(env_idx=0, inst_name=name)[0])
        report.update(target=name, rigid_count=len(rigid), target_xyz=target_xyz.tolist(),
                      root_xyz=robot.data.root_pos_w[0].cpu().tolist(),
                      joints=list(robot.joint_names), device=str(host.sim.device),
                      reset_host_step=int(host.sim.current_time_step_index), dt_s=float(host.physics_dt))
        print("Ready", name, report["root_xyz"], report["target_xyz"], flush=True)
        np.testing.assert_allclose(report["root_xyz"], report["base_xyz"], atol=.001, rtol=0)
        adapter = IsaacLabAdapter(robot, env_ids=[0], dt=host.physics_dt, joint_limits=position,
                                  effort_limits=effort, velocity_limits=speed,
                                  clock=lambda: host.sim.current_time_step_index * .001)
        if args.pickup:
            camera = None
            if args.rgbd:
                from .rgbd import Capture
                camera = Capture(env, args.out, report)
            try:
                drive(env, adapter, report, args.runtime, policy, camera, source=source)
            finally:
                if camera is not None:
                    camera.close()
        else:
            _drive(env, adapter, report, args.runtime)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo", type=Path, default=ROOT)
    parser.add_argument("--runtime", type=Path, help="TRON2 runtime directory (default $TRON2_RUNTIME or runtime)")
    parser.add_argument("--xml", type=Path, help="DACH XML, defaults to the prepared model in --runtime")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rgbd", action="store_true")
    parser.add_argument("--pickup", action="store_true", help="try the pre-aligned scissors grasp")
    parser.add_argument("--out", type=Path, default=Path("results/dojo"))
    args = parser.parse_args()
    if args.rgbd and not args.pickup:
        parser.error("--rgbd requires --pickup")
    return _launch(args, None)


def run_pickup(policy, *, out, robodojo=None, xml=None, device="cpu", runtime=None, rgbd=False):
    """Run one pre-aligned episode in a fresh process.

    policy(obs) is synchronous at 25 Hz. obs contains step (1 ms units),
    q (14 arm angles) and sliders_m (two finger displacements). Return a
    dictionary with optional gripper (close/open/hold) and arm (lift/hold)
    commands. Hold continues the current command. Lift is a one-shot script.
    Object poses and terminal rewards are reserved for the evaluation report.

    Read out/result.json after the process exits. Kit may exit on app.close().
    """
    args = SimpleNamespace(robodojo=ROOT if robodojo is None else Path(robodojo),
                           out=Path(out), xml=xml, device=device, pickup=True, runtime=runtime, rgbd=rgbd)
    if not callable(policy):
        raise TypeError("expected a callable pickup policy")
    return _launch(args, policy)


def _launch(args, policy):
    args.runtime = Path(args.runtime or os.environ.get("TRON2_RUNTIME", "runtime")).resolve()
    args.xml = Path(args.xml) if args.xml else args.runtime / MODEL_XML["dach"].relative_to("runtime")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "result.json"
    report = dict(integration="running", task="general_pickup", robot=ROBOT, layout=LAYOUT,
                  layout_sha256=HASHES[LAYOUT], robodojo_revision=REVISION, assets_revision=ASSET_REVISION,
                  base_xyz=BASE, base_wxyz=ROT, cameras=False, mode="pickup" if args.pickup else "elbows")
    path.write_text(json.dumps(report) + "\n")
    app = None
    try:
        for filename, digest in HASHES.items():
            hasher = sha256()
            with (args.robodojo / filename).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != digest:
                raise ValueError(f"expected RoboDojo {REVISION} with original {filename}")
        from isaaclab.app import AppLauncher
        for package in ("isaaclab", "isaacsim", "torch"):
            try:
                report[package] = version(package)
            except PackageNotFoundError:
                report[package] = "unknown"
        # Load Replicator and its schemas at startup, before Kit constructs the
        # stage. The optional external RGB-D camera is attached after reset.
        launcher = AppLauncher(headless=True, device=args.device, enable_cameras=args.rgbd,
                               kit_args="--/app/extensions/registryEnabled=false "
                                        "--enable isaacsim.sensors.camera --enable isaacsim.replicator.behavior")
        app = launcher.app
        with tempfile.TemporaryDirectory(prefix="tron2-dojo-", dir=args.out) as tmp:
            _trial(app, args, Path(tmp) / "robot.xml", report, policy)
        report["integration"] = "passed"
        print("TRON2_DOJO_CONTROL_PASS", path, "pickup", report["episode"]["success"], flush=True)
    except Exception as exc:
        report.update(integration="failed", error=f"{type(exc).__name__}: {exc}")
        if app is not None:
            import omni.kit.app
            import traceback
            traceback.print_exc()
            omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if app is not None:
            app.close()
    return report


if __name__ == "__main__":
    main()
