"""Run a host-owned General Pickup episode with RoboDojo commit 09bd5f5e.

Pass the reset object returned by src.eval_client.eval_env.create_eval_env
(Fast-RUA's wrapper exposes it as .env). The host must supply the TRON2
embodiment, an initialized IsaacLabAdapter for its articulation and a VMPool.
This module never substitutes another robot, creates a scene or closes Kit.
"""

import math
import time

from tron2_sim import HostTiming, IsaacLabAdapter, VMPool


def _host(env, adapter, timing):
    if getattr(env, "task_name", None) != "general_pickup":
        raise ValueError("expected RoboDojo general_pickup from create_eval_env")
    if not isinstance(adapter, IsaacLabAdapter) or adapter.env_ids != (0,) or env.num_envs != 1:
        raise ValueError("expected one IsaacLabAdapter on row 0 of a single environment")
    host = getattr(env.sim, "unwrapped", env.sim)
    if host.cfg.decimation != 1 or not all(
            math.isclose(dt, timing.dt, rel_tol=0, abs_tol=1e-10)
            for dt in (host.physics_dt, host.sim.get_physics_dt(), adapter.dt)):
        raise ValueError("configure RoboDojo for 1 ms physics and decimation 1 before creating the scene")

    # Coupled arms have separate descriptors but share one Lab articulation.
    robot = adapter.articulation
    manager = env.robot_manager
    if (not robot.is_initialized or robot.num_instances != 1 or manager.scene is not host.scene
            or not any(asset is robot for asset in host.scene.articulations.values())
            or len(manager.robot_list) != len(manager.robot_key)):
        raise ValueError("TRON2 must be the initialized articulation of the active RoboDojo scene")
    arms = []
    for desc, key in zip(manager.robot_list, manager.robot_key):
        if desc.type != "target":
            continue
        if key is not robot or set(desc.gripper_joint_indices).intersection(adapter.indices):
            raise ValueError("expected the TRON2 target and independent gripper joints")
        arms.extend(desc.arm_joint_indices)
    # IsaacLabAdapter has resolved every protocol name (including explicit
    # aliases). Neither the asset filename nor a robot_name string is proof.
    if sorted(arms) != sorted(adapter.indices[:14]):
        raise ValueError("RoboDojo must target all 14 TRON2 arm joints exactly once")
    if (not env.success[0] or env.end_flag[0] or env.take_action_cnt[0] != 0 or env.step_lim < 1
            or 0 in env.unstable_envs or not env.scene_manager.layout_manager.layout_valid[0]):
        raise ValueError("reset a valid, stable General Pickup layout before attaching")
    if env.get_control_empty(env_idx_list=[0]) != [0]:
        raise ValueError("RoboDojo's position control queue must be empty")
    return host


def _reward_setup(env):
    reward = env.reward_manager
    layout = env.scene_manager.layout_manager
    name = layout.get_instance_name(env_idx=0, label="target")
    if reward.env is not env or not name or name not in reward.func_parser.pre_state[0]:
        raise ValueError("reset must initialize the General Pickup target and reward state")
    z = reward.func_parser.pre_state[0][name]["pose"][2]
    pos, _ = layout.get_instance_pose(env_idx=0, inst_name=name)
    if not math.isfinite(z) or not math.isfinite(pos[2]) or pos[2] - z > .1:
        raise ValueError("expected a finite target that was not already lifted at activation")
    # Fast-RUA.open already registers this check. Registering it twice would
    # require two successive lifts and an empty list would grant free success.
    if not reward.check_list[0]:
        env.run_reward()
    if reward.check_list[0] != [[("is_lift", {"label": "target", "z_threshold": .1})]]:
        raise ValueError("expected exactly the native General Pickup target lift check")
    if env.is_episode_end():
        raise RuntimeError("RoboDojo returned a terminal initial state")
    return name, z


def _score(env, name, initial_z):
    layout = env.scene_manager.layout_manager
    if layout.get_instance_name(env_idx=0, label="target") != name:
        raise RuntimeError("General Pickup target changed during action")
    pos, _ = layout.get_instance_pose(env_idx=0, inst_name=name)
    lift = pos[2] - initial_z
    if not math.isfinite(lift):
        raise RuntimeError("non-finite target height")
    env.reward_manager.step(env_idx_list=[0])
    ended = bool(env.is_episode_end())
    if ended != bool(env.end_flag[0]):
        raise RuntimeError("inconsistent RoboDojo termination flags")
    if 0 in env.unstable_envs or not layout.layout_valid[0]:
        raise RuntimeError("unstable General Pickup layout")
    # success starts True in EvalEnv. It is conclusive only at termination.
    success = ended and bool(env.success[0])
    if success and (env.reward_manager.check_list[0] or not lift > .1):
        raise RuntimeError("terminal success without a verified target lift")
    return ended, success, float(lift)


def run_general_pickup(env, pool: VMPool, adapter: IsaacLabAdapter, action, *, steps,
                       initial=None, timing=HostTiming(mode="realtime"), gripper=None):
    """Drive an already reset single-row EvalEnv for at most `steps` physics steps.

    Supply a stationary ResetSpec via initial if reset's gravity steps left
    the zero-gain arm moving. action(runtime, frame) runs at observation_hz.
    Each call counts as one EvalEnv action, including a partial final period.
    gripper(frame) can stage independent finger commands every physics step.
    Both callbacks must return promptly without advancing the world.

    A step budget exhausted before native termination returns truncated=True
    and success=False. The host owns observations, video, reset and shutdown.
    """
    import torch

    if type(steps) is not int or steps < 1 or not callable(action):
        raise ValueError("expected positive steps and a callable action")
    host = _host(env, adapter, timing)
    sim = host.sim
    start = int(sim.current_time_step_index)
    counter = int(host._sim_step_counter)

    def check_step(k):
        if (host.cfg.decimation != 1 or sim.current_time_step_index != start + k
                or host._sim_step_counter != counter + k):
            raise RuntimeError("expected exactly one RoboDojo physics step per controller step")

    name, initial_z = _reward_setup(env)
    check_step(0)
    data = adapter.articulation.data
    ids = adapter.indices.tolist()
    with pool.attach(adapter) as session:
        session.begin_episode(initial=initial)
        try:
            frame = session.runtime.snapshot()
            first = frame.to_dict()
            start_wall = time.monotonic()
            for k in range(steps):
                if timing.due(k):
                    action(session.runtime, frame)
                    env.take_action_cnt[0] += 1
                check_step(k)
                session.before_step(sim_time_s=(start + k) * timing.dt)
                if gripper is not None:
                    gripper(frame)
                check_step(k)
                adapter.verify_efforts()
                if (torch.any(data.joint_stiffness[0, ids] != 0)
                        or torch.any(data.joint_damping[0, ids] != 0)):
                    raise RuntimeError("unexpected TRON2 PD gains before the scene flush")
                target = data.joint_effort_target[0, ids].clone()
                # CustomDirectRLEnv.sim_step owns flush, physics, render and
                # scene.update. EvalEnv.step would also apply position control.
                env.sim_step(render=timing.due(k + 1, render=True))
                check_step(k + 1)
                frame = session.after_step(sim_time_s=(start + k + 1) * timing.dt)
                if (not torch.equal(data.joint_effort_target[0, ids], target)
                        or not torch.equal(data.applied_torque[0, ids], target)):
                    raise RuntimeError("RoboDojo changed the zero-gain controller effort")
                if env.physx_monitor_enabled:
                    env._check_physx_broken_envs()
                    env._check_endpose_finite([0])
                if timing.due(k + 1) or k + 1 == steps:
                    ended, success, lift = _score(env, name, initial_z)
                    check_step(k + 1)
                    if ended:
                        break
                if timing.mode == "realtime":
                    delay = frame.sim_time_s - (time.monotonic() - start_wall)
                    if delay > 0:
                        time.sleep(delay)
            return dict(task=env.task_name, target=name, initial_z_m=float(initial_z), lift_m=lift,
                        done=ended, success=success,
                        reward=float(success), truncated=not ended, actions=int(env.take_action_cnt[0]),
                        physics_steps=int(sim.current_time_step_index - start), initial=first,
                        final=frame.to_dict(), health=session.runtime.health().to_dict())
        finally:
            session.end_episode()
