"""Offline EvalEnv contract checks, without Kit, RoboDojo assets or QEMU."""

from contextlib import contextmanager
from importlib.util import find_spec
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tron2_robodojo.robodojo_control import run_general_pickup
from tron2_sim import ControllerClient, HostTiming, IsaacLabAdapter, MotorCommand, MotorFeedback, NAMES, ResetSpec, VMPool
from tron2_sim.client import EESample
from tron2_sim.pool import _VM

if find_spec("torch"):
    import torch


class Bridge:
    def __init__(self, session):
        self.session = session
        self.sequence = self.closed = 0
        self.command = None
        self.reply_ms = 0.1

    def exchange(self, state):
        if self.closed:
            raise AssertionError("attempted to use an expired motor bridge")
        self.sequence += 1
        if self.command is None:
            self.command = MotorCommand(1, state.positions.copy(), np.zeros(16),
                                        np.zeros(16), np.ones(16), np.zeros(16))
        return MotorFeedback(self.command, 15 + self.sequence, 1, (0.,)*3, (0.,)*3, self.reply_ms)

    def close(self):
        self.closed += 1


@contextmanager
def guests(size=1):
    bridges = []

    def connect(**kwargs):
        bridge = Bridge(f"session-{len(bridges)}")
        bridges.append(bridge)
        return bridge

    def fk():
        return EESample(1, time.monotonic_ns(), ((0., 0., 0., 1., 0., 0., 0.),)*2)

    with (patch.object(_VM, "start"), patch.object(_VM, "stop"), patch.object(_VM, "abort"),
          patch.object(_VM, "port", 1234, create=True), patch.object(_VM, "control_port", 1235, create=True),
          patch("tron2_sim.pool.MotorBridge", side_effect=connect),
          patch.object(ControllerClient, "status", return_value={"ready": True, "servo_ready": True}),
          patch.object(ControllerClient, "get_ee_sample", side_effect=fk),
          VMPool(size) as pool):
        yield pool, bridges


class SingleRobot:
    is_initialized = True
    num_instances = 1

    def __init__(self, *, head=True):
        self.joint_names = (*NAMES[:7], "finger_l", *NAMES[7:14], "finger_r")
        if head:
            self.joint_names += NAMES[14:][::-1]
        fingers = ("finger_l", "finger_r")
        controlled = tuple(name for name in self.joint_names if name not in fingers)
        self.actuators = {
            "motor": SimpleNamespace(joint_names=controlled, is_implicit_model=True),
            "grip": SimpleNamespace(joint_names=fingers, is_implicit_model=False),
        }
        self.data = d = SimpleNamespace(_sim_timestamp=0.)
        self.steps = self.writes = self.resets = 0
        shape = (self.num_instances, len(self.joint_names))
        d.joint_pos = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape) * 0.01
        d.joint_vel = torch.zeros(shape)
        d.joint_acc = torch.zeros(shape)
        d.applied_torque = torch.ones(shape)
        d.joint_effort_target = torch.full(shape, 3.0)
        d.joint_pos_target = torch.zeros(shape)
        d.joint_pos_limits = torch.tensor([-2., 1.]).expand(*shape, 2).clone()
        d.joint_effort_limits = torch.full(shape, 18.)
        d.joint_vel_limits = torch.full(shape, 6.)
        d.joint_stiffness = torch.zeros(shape)
        d.joint_stiffness[:, [7, 15]] = 100.
        d.joint_damping = torch.zeros(shape)

    def set_joint_effort_target(self, target, *, joint_ids, env_ids):
        self.data.joint_effort_target[env_ids[:, None], joint_ids] = target
        self.writes += 1

    def set_joint_position_target(self, target, *, joint_ids, env_ids):
        self.data.joint_pos_target[env_ids[:, None], joint_ids] = target

    def write_joint_state_to_sim(self, position, velocity, *, joint_ids, env_ids):
        self.data.joint_pos[env_ids[:, None], joint_ids] = position
        self.data.joint_vel[env_ids[:, None], joint_ids] = velocity
        self.data.joint_acc[env_ids[:, None], joint_ids] = 0
        self.resets += 1

    def flush_and_step(self):
        self.steps += 1
        d = self.data
        d.applied_torque.copy_(d.joint_effort_target)
        d.joint_acc.copy_(d.applied_torque)
        d.joint_vel += d.joint_acc * 0.001
        d.joint_pos += d.joint_vel * 0.001
        d._sim_timestamp += 0.001


class EvalFixture:
    """Mirror the coupled-arm layout and step ownership of 09bd5f5e."""

    num_envs = 1
    task_name = "general_pickup"
    step_lim = 200
    physx_monitor_enabled = False
    height = 0.
    extra_steps = 0

    def __init__(self):
        self.success, self.end_flag, self.take_action_cnt = [True], [False], [0]
        self.unstable_envs = set()
        robot = self.robot = SingleRobot()
        self.clock = SimpleNamespace(current_time_step_index=600, get_physics_dt=lambda: .001)
        scene = SimpleNamespace(articulations={"robot0": robot})
        self.host = SimpleNamespace(cfg=SimpleNamespace(decimation=1), physics_dt=.001, scene=scene,
                                    sim=self.clock, _sim_step_counter=500)
        self.sim = SimpleNamespace(unwrapped=self.host)
        arms = [SimpleNamespace(type="target", arm_joint_indices=list(range(i, i+7)),
                                gripper_joint_indices=[i+7]) for i in (0, 8)]
        self.robot_manager = SimpleNamespace(scene=scene, robot_list=arms, robot_key=[robot, robot])
        self.adapter = IsaacLabAdapter(
            robot, env_ids=(0,), dt=.001, joint_limits=np.tile([-1.5, 1.5], (16, 1)),
            effort_limits=torch.full((16,), 20.), clock=lambda: self.clock.current_time_step_index * .001,
        )
        self.layout = SimpleNamespace(layout_valid=[True], get_instance_name=lambda **_: "apple",
                                      get_instance_pose=lambda **_: ([0., 0., self.height], None))
        self.scene_manager = SimpleNamespace(layout_manager=self.layout)
        parser = SimpleNamespace(pre_state=[{"apple": {"pose": [0., 0., 0.]}}])
        self.reward_manager = SimpleNamespace(env=self, check_list=[[]], func_parser=parser, step=self.score)
        self.registrations = 0
        self.evaluations = []
        self.renders = []

    def run_reward(self):
        self.registrations += 1
        self.reward_manager.check_list[0].append([("is_lift", dict(label="target", z_threshold=.1))])

    def score(self, env_idx_list):
        self.evaluations.append(self.robot.steps)
        if self.height > .1:
            self.reward_manager.check_list[0].pop(0)

    def is_episode_end(self):
        if not self.reward_manager.check_list[0]:
            self.end_flag[0] = True
        elif self.take_action_cnt[0] >= self.step_lim:
            self.end_flag[0], self.success[0] = True, False
        return self.end_flag[0]

    def get_control_empty(self, env_idx_list):
        return [0]

    def sim_step(self, *, render):
        self.robot.flush_and_step()
        self.clock.current_time_step_index += 1 + self.extra_steps
        self.host._sim_step_counter += 1
        if render:
            self.renders.append(self.robot.steps)


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class DojoTests(unittest.TestCase):
    def play(self, env, action=lambda *_: None, **kwargs):
        with guests() as (pool, _):
            return run_general_pickup(env, pool, env.adapter, action, steps=85, timing=HostTiming(),
                                      initial=ResetSpec(arm_q=np.zeros(14)), **kwargs)

    def test_native_loop_only_scores_after_actions_and_stops_at_first_success(self):
        env = EvalFixture()
        env.run_reward()  # Fast-RUA.open already did this.
        calls = []

        def action(runtime, frame):
            calls.append(frame.step_id)
            env.height = .1 if frame.step_id == 0 else .101

        result = self.play(env, action)
        self.assertTrue(result["success"] and result["done"])
        self.assertEqual(result["reward"], 1.)
        self.assertEqual(env.registrations, 1)
        self.assertEqual(calls, [0, 40])
        self.assertEqual(env.evaluations, [40, 80])
        self.assertEqual(env.renders, [40, 80])
        self.assertEqual(result["physics_steps"], 80)
        self.assertEqual(result["final"]["step_id"], 80)

    def test_initial_success_flag_never_grants_reward(self):
        env = EvalFixture()
        result = self.play(env)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["reward"], 0.)
        self.assertFalse(result["done"] or result["success"])
        self.assertEqual(env.registrations, 1)
        self.assertEqual(env.evaluations, [40, 80, 85])
        env = EvalFixture()
        env.step_lim = 1
        result = self.play(env)
        self.assertEqual(result["physics_steps"], 40)
        self.assertTrue(result["done"])
        self.assertFalse(result["success"] or result["truncated"])

    def test_wrong_task_robot_binding_or_step_config_rejected_before_physics(self):
        for alter in (lambda e: setattr(e, "task_name", "stack_blocks"),
                      lambda e: e.robot_manager.robot_key.pop(),
                      lambda e: e.robot_manager.robot_key.__setitem__(1, SingleRobot()),
                      lambda e: e.robot_manager.robot_list[0].arm_joint_indices.pop(),
                      lambda e: setattr(e.host.cfg, "decimation", 3),
                      lambda e: setattr(e.host, "physics_dt", 1/60),
                      lambda e: e.reward_manager.check_list[0].append([("is_lift", {"label": "other"})]),
                      lambda e: setattr(e, "height", .11),
                      lambda e: e.unstable_envs.add(0)):
            env = EvalFixture()
            alter(env)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                self.play(env)
            self.assertEqual(env.robot.steps, 0)

    def test_extra_steps_and_effort_override_are_detected(self):
        env = EvalFixture()
        env.extra_steps = 1
        with self.assertRaisesRegex(RuntimeError, "one RoboDojo physics step"):
            self.play(env)
        env = EvalFixture()
        with self.assertRaisesRegex(RuntimeError, "one RoboDojo physics step"):
            self.play(env, lambda *_: setattr(env.host.cfg, "decimation", 2))
        self.assertEqual(env.robot.steps, 0)
        for field, message in (("joint_effort_target", "overwritten"), ("joint_stiffness", "PD gains")):
            env = EvalFixture()

            def overwrite(frame):
                getattr(env.robot.data, field)[0, 0] = 42.

            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, message):
                self.play(env, gripper=overwrite)
            self.assertEqual(env.robot.steps, 0)
