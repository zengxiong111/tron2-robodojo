"""A pre-aligned contact test for the mint-green scissors in RoboDojo layout 0.

Use with verify_robodojo --pickup. The IK waypoints are specific to this
fixture. A policy selects the gripper commands and the lift start time.
"""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from tron2_sim import JointTrajectory, ResetSpec, VMPool, WristLimit
from tron2_sim.backends.lab_model import FINGERS
from tron2_sim.gripper import add_parallel_gripper

from .robodojo_control import run_general_pickup

PADS = ("grip_a", "grip_b")


def fixture():
    spec = json.loads(Path(__file__).with_name("scissor_path.json").read_text())
    path = JointTrajectory(spec["positions"], spec["timestamps"], spec["velocities"], target_group=0)
    WristLimit().validate_path(path)
    return spec["base_xyz"], spec["base_wxyz"], path


def mount(source):
    """Replace the left probe and the original fixed hand, keeping 530 g."""
    tree = ET.parse(source)
    root = tree.getroot()
    wrist = root.find(".//body[@name='wrist_roll_L_Link']")
    for body_name in ("grasper_L_Link", FINGERS[0] + "_body"):
        wrist.remove(wrist.find(f"body[@name='{body_name}']"))
    motors = root.find("actuator")
    motors.remove(motors.find(f"motor[@joint='{FINGERS[0]}']"))
    add_parallel_gripper(root, wrist, pos="-.0317 0 -.0812")
    grip = wrist.find("body[@name='grip']")
    # Supply inertia explicitly to the MJCF importer. The Lab actuator below
    # owns the drive, so no second MJCF position servo should be created.
    for name, mass in (("grip", .44), ("grip_a", .045), ("grip_b", .045)):
        body = grip if name == "grip" else grip.find(f"body[@name='{name}']")
        geom = body.find("geom")
        geom.set("mass", str(mass))
        radii = np.fromstring(geom.get("size"), sep=" ")
        inertia = (np.sum(radii**2) - radii**2) * mass / 3
        ET.SubElement(body, "inertial", mass=str(mass), pos="0 0 0", diaginertia=" ".join(map(str, inertia)))
        if name in PADS:
            motors.remove(motors.find(f"position[@joint='{name}']"))
            ET.SubElement(motors, "motor", name=name + "_motor", joint=name, ctrllimited="true",
                          ctrlrange="-10 10", gear="1")
    tree.write(source, encoding="utf-8", xml_declaration=True)


def scripted_pickup(obs):
    if obs["step"] == 160:
        return {"gripper": "close"}
    if obs["step"] == 800:
        return {"arm": "lift"}
    return {}


class PickupCommands:
    """Decode one policy action every 40 ms and interpolate fingers every 1 ms."""

    def __init__(self, policy):
        self.policy = policy
        self.change_step = 0
        self.start = self.goal = 0.
        self.lift_requested = False

    def travel(self, step):
        # 40 mm in 300 ms. Reversals continue at the same limited speed.
        delta = .04 * (step - self.change_step) / 300
        return self.start + float(np.clip(self.goal - self.start, -delta, delta))

    def decide(self, frame, sliders):
        step = int(frame.step_id)
        command = self.policy(dict(step=step, q=tuple(map(float, frame.q[:14])),
                                   sliders_m=tuple(map(float, sliders))))
        if not isinstance(command, dict) or command.keys() - {"gripper", "arm"}:
            raise ValueError("expected a dictionary with optional gripper and arm commands")
        gripper = command.get("gripper", "hold")
        arm = command.get("arm", "hold")
        if (not isinstance(gripper, str) or gripper not in ("open", "close", "hold")
                or not isinstance(arm, str) or arm not in ("hold", "lift")):
            raise ValueError("invalid pickup action")
        if arm == "lift" and self.lift_requested:
            raise ValueError("the left-arm lift can only be requested once per episode")
        if gripper != "hold":
            goal = .04 if gripper == "close" else 0.
            if goal != self.goal:
                self.start = self.travel(step)
                self.change_step = step
                self.goal = goal
        if arm == "lift":
            self.lift_requested = True
        return {"gripper": gripper, "arm": arm}


def drive(env, adapter, report, runtime_dir, policy, camera=None, *, source):
    import torch

    from .scissor_guard import LiftGuard

    guard = LiftGuard(source, env.scene_manager.config["env0"]["Table"])
    robot = adapter.articulation
    data = robot.data
    pads = [robot.joint_names.index(k) for k in PADS]
    fingers = [robot.body_names.index(k) for k in PADS]
    _, _, path = fixture()
    start = np.r_[path.positions[0], np.zeros(7)]
    target = data.joint_pos.new_zeros((1, 2))
    envs = torch.tensor([0], device=target.device)
    ids = torch.tensor(pads, device=target.device)
    robot.write_joint_state_to_sim(target, target, joint_ids=ids, env_ids=envs)
    robot.set_joint_position_target(target, joint_ids=ids, env_ids=envs)
    layout = env.scene_manager.layout_manager
    names = [r["inst_name"] for r in layout.get_layout_records(0, "Rigid")]
    others = [n for n in names if n != report["target"]]
    if len(set(others)) != 8:
        raise RuntimeError("expected eight distinct non-target objects")

    def xyz(name):
        position = np.asarray(layout.get_instance_pose(env_idx=0, inst_name=name)[0], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise RuntimeError(f"invalid position for {name}")
        return position.copy()

    origin = {n: xyz(n) for n in names}
    report["initial_objects"] = {
        n: np.concatenate(layout.get_instance_pose(env_idx=0, inst_name=n)).tolist() for n in names
    }
    trace = report["samples"] = []
    motion = None
    commands = PickupCommands(scripted_pickup if policy is None else policy)
    report["policy"] = "scripted" if policy is None else "external"

    def gripper(frame):
        # Close over 300 ms with a 10 N cap. Never constrain the scissors.
        target.fill_(commands.travel(frame.step_id))
        robot.set_joint_position_target(target, joint_ids=ids, env_ids=envs)

    def action(runtime, frame):
        nonlocal motion
        sliders = data.joint_pos[0, pads].detach().cpu().numpy()
        others_rise = max(xyz(n)[2] - origin[n][2] for n in others)
        trace.append(dict(step=int(frame.step_id), q=list(frame.q[:7]), sliders_m=sliders.tolist(),
                          pad_midpoint=data.body_pos_w[0, fingers].mean(0).cpu().tolist(),
                          scissors_xyz=xyz(report["target"]).tolist(), max_other_rise_m=float(others_rise)))
        if frame.step_id % 400 == 0:
            print("Pickup", frame.step_id, "jaw travel", sliders, "pad midpoint",
                  np.round(trace[-1]["pad_midpoint"], 5), "target", np.round(trace[-1]["scissors_xyz"], 5),
                  flush=True)
        if camera is not None:
            camera.save(frame, trace[-1]["pad_midpoint"])
        command = commands.decide(frame, sliders)
        trace[-1]["action"] = command
        if command["arm"] == "lift":
            validator = guard.validator(sliders)
            report["lift_preflight"] = dict(**guard.details, step=int(frame.step_id), sliders_m=sliders.tolist(),
                                            max_dt_s=validator.max_dt_s, max_step_rad=validator.max_step_rad,
                                            status="pending")
            motion = runtime.submit_trajectory(path, observed=frame, path_validator=validator,
                                                require_path_validator=True)
            report["lift_preflight"]["status"] = "passed"
        if motion is not None and motion.done() and not motion.result().reached:
            raise RuntimeError(f"lift motion failed: {motion.result().status}")

    with VMPool(runtime=runtime_dir) as pool:
        result = run_general_pickup(env, pool, adapter, action, steps=8000, gripper=gripper,
                                    initial=ResetSpec(arm_q=start, seed=0))
    report["episode"] = result
    report["other_rise_m"] = max(max(s["max_other_rise_m"] for s in trace),
                                 max(float(xyz(n)[2] - origin[n][2]) for n in others))
    report["motion_at_end"] = motion.result().to_dict() if motion is not None and motion.done() else None
    if not result["done"] or result["final"]["command_seq"] <= result["initial"]["command_seq"]:
        raise RuntimeError("incomplete episode or missing controller feedback")
    if motion is None and policy is not None and not result["success"]:
        # A no-op policy can expire without issuing a trajectory.
        report["pickup_passed"] = False
        return
    if not report["motion_at_end"]:
        raise RuntimeError("incomplete grasp test")
    end = report["motion_at_end"]
    # A successful lift normally ends the official task before the final
    # waypoint. Releasing the lease then cancels the remaining command.
    if (end["published_frames"] < 2 or
            (end["status"] != "reached" and (end["status"], end["reason"]) != ("reset", "episode_ended"))):
        raise RuntimeError(f"invalid motion result at termination: {end['status']}")
    report["pickup_passed"] = bool(result["success"] and report["other_rise_m"] <= .05)
