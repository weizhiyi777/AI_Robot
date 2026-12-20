"""LIBERO 运行时探针（P1 设计依据）：body 名 / 动作范围 / 夹爪约定 / 桌面高度。

用法：
    .venv-libero/bin/python scripts/probe_libero.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

try:
    from ai_robot.sim.gpu_render import enable_nvidia_egl

    enable_nvidia_egl()
except Exception:  # noqa: BLE001
    pass

import numpy as np

# torch shim（同 spike_libero）
try:
    import torch  # noqa: F401
except ImportError:
    import io
    import pickle
    import types
    import zipfile

    def _load(path, *a, **k):  # noqa: ANN001, ANN003
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith("data.pkl"))

            class _U(pickle.Unpickler):
                def persistent_load(self, pid):  # noqa: ANN001
                    return None

            return _U(io.BytesIO(zf.read(name))).load()

    shim = types.ModuleType("torch")
    shim.load = _load  # type: ignore[attr-defined]
    sys.modules["torch"] = shim

from libero.libero import benchmark  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

suite = benchmark.get_benchmark_dict()["libero_spatial"]
suite = suite() if isinstance(suite, type) else suite
task = suite.get_task(0)
bddl = suite.get_task_bddl_file_path(0)
print(f"task: {task.name}")
print(f"instruction: {task.language}")

env = OffScreenRenderEnv(
    bddl_file_name=bddl,
    camera_names=["agentview", "robot0_eye_in_hand"],
    camera_heights=128,
    camera_widths=128,
    control_freq=20,
    horizon=1000,
    ignore_done=True,
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    use_object_obs=True,
)
env.reset()
init_states = suite.get_task_init_states(0)
obs = env.set_init_state(init_states[0])

print("\n=== action spec ===")
try:
    print("env.action_spec:", env.action_spec())
except Exception as e:  # noqa: BLE001
    print("action_spec 不可用:", e)
try:
    print("action_space:", env.action_space)
except Exception as e:  # noqa: BLE001
    print("action_space 不可用:", e)

print("\n=== sim 结构 ===")
model = env.sim.model
names = [model.body_id2name(i) for i in range(model.nbody)]
print(f"body 数={len(names)}")
for kw in ("table", "arena", "floor", "agentview", "robot0", "plate", "bowl", "basket", "cabinet", "drawer"):
    hits = [n for n in names if n and kw in n]
    if hits:
        print(f"  [{kw}] {hits[:8]}")

print("\n=== 关键 body 位置 ===")
data = env.sim.data
for n in names:
    if n and any(k in n for k in ("table", "plate", "bowl_1", "bowl_2")) and "site" not in n:
        bid = model.body_name2id(n)
        print(f"  {n:40s} xpos={np.round(data.body_xpos[bid], 3).tolist()}")

print("\n=== robot / eef ===")
print("robot0_eef_pos:", np.round(obs["robot0_eef_pos"], 3).tolist())
print("robot0_eef_quat:", np.round(obs["robot0_eef_quat"], 3).tolist())
print("robot0_gripper_qpos:", np.round(obs["robot0_gripper_qpos"], 4).tolist())
print("robot0_joint_pos:", np.round(obs["robot0_joint_pos"], 3).tolist())
try:
    home = env.robot.init_joint_qpos
    print("robot.init_joint_qpos:", np.round(home, 3).tolist())
except Exception as e:  # noqa: BLE001
    print("init_joint_qpos 不可用:", e)

print("\n=== 控制器增益/范围 ===")
try:
    ctrl = env.controller_controller if hasattr(env, "controller_controller") else None
except Exception:  # noqa: BLE001
    ctrl = None
for attr in ("controller", "robot", "_ref_joint_actuator_ids"):
    if hasattr(env, attr):
        print(f"  env.{attr}: {type(getattr(env, attr))}")
try:
    osc = env.controller
    print("  controller type:", type(osc))
    for a in ("kp", "ki", "kd", "ko", "output_max", "output_min", "position_limits"):
        if hasattr(osc, a):
            print(f"    {a} = {getattr(osc, a)}")
except Exception as e:  # noqa: BLE001
    print("  controller 属性读取失败:", e)


def step_and_report(action, label, n=20):
    eef0 = obs_holder[0]["robot0_eef_pos"].copy()
    g0 = obs_holder[0]["robot0_gripper_qpos"].copy()
    for _ in range(n):
        o, *_ = env.step(np.asarray(action, dtype=float))
        obs_holder[0] = o
    eef1 = obs_holder[0]["robot0_eef_pos"]
    g1 = obs_holder[0]["robot0_gripper_qpos"]
    print(
        f"  {label:28s} deef={np.round(eef1 - eef0, 4).tolist()} "
        f"gripper_qpos={np.round(g1, 4).tolist()} (Δ={np.round(g1 - g0, 4).tolist()})"
    )


obs_holder = [obs]
print("\n=== 动作实验（每组 20 步 = 1s）===")
step_and_report([0, 0, 0, 0, 0, 0, 0], "零动作")
step_and_report([0, 0, 0, 0, 0, 0, -1], "夹爪 -1")
step_and_report([0, 0, 0, 0, 0, 0, 1], "夹爪 +1")
step_and_report([0.05, 0, 0, 0, 0, 0, 0], "x +0.05")
step_and_report([0, 0, 0.05, 0, 0, 0, 0], "z +0.05")
step_and_report([0, 0, 0, 0, 0, 0.3, 0], "yaw +0.3")

print("\n=== 每步耗时 ===")
import time

t = time.perf_counter()
for _ in range(30):
    env.step(np.zeros(7))
dt = (time.perf_counter() - t) / 30
print(f"  step 平均 {dt * 1000:.1f}ms -> {1 / dt:.1f} Hz")

env.close()
print("PROBE DONE")
