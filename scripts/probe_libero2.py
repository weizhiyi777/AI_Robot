"""LIBERO 探针 2：解包 wrapper 拿到 robot/controller、验证朝向控制与桌面高度。

用法：
    .venv-libero/bin/python scripts/probe_libero2.py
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
env = OffScreenRenderEnv(
    bddl_file_name=suite.get_task_bddl_file_path(0),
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
obs = env.set_init_state(suite.get_task_init_states(0)[0])

print("=== wrapper 结构 ===")
print("type(env):", type(env).__module__ + "." + type(env).__name__)
for attr in ("env", "robot", "robots", "controller", "sim", "model", "metadata"):
    print(f"  hasattr(env, {attr!r}) = {hasattr(env, attr)}")
inner = getattr(env, "env", None)
print("type(env.env):", type(inner).__module__ + "." + type(inner).__name__ if inner else None)
if inner is not None:
    for attr in ("robots", "controller", "sim", "model", "agentview_camera", "_ref_joint_actuator_ids"):
        print(f"  hasattr(env.env, {attr!r}) = {hasattr(inner, attr)}")

robot = None
for holder in (inner, env):
    if holder is not None and hasattr(holder, "robots"):
        robot = holder.robots[0]
        break
if robot is not None:
    print("\n=== robot ===")
    print("type:", type(robot).__module__ + "." + type(robot).__name__)
    for attr in ("init_joint_qpos", "controller", "gripper", "model", "sim"):
        if hasattr(robot, attr):
            v = getattr(robot, attr)
            print(f"  {attr}: {type(v).__name__} {np.round(v, 3).tolist() if isinstance(v, np.ndarray) else ''}")
    ctrl = getattr(robot, "controller", None)
    if ctrl is not None:
        print("  controller type:", type(ctrl).__name__)
        for a in ("kp", "ki", "kd", "ko", "output_max", "output_min", "position_limit", "nullspace_KP"):
            if hasattr(ctrl, a):
                print(f"    {a} = {getattr(ctrl, a)}")
else:
    print("拿不到 robot")

print("\n=== 桌面高度 ===")
model, data = env.sim.model, env.sim.data
tid = model.body_name2id("table")
geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == tid]
tops = []
for g in geoms:
    gz = data.geom_xpos[g][2]
    size = model.geom_size[g]
    gtype = model.geom_type[g]
    if gtype == 6:  # box
        tops.append(gz + size[2])
    else:
        tops.append(gz)
print(f"  table body z={data.body_xpos[tid][2]:.4f} geoms={len(geoms)} top_z={max(tops):.4f}")

print("\n=== 朝向控制（绕 z 转 0.4 rad，20 步）===")


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_of(q):
    R = quat_to_mat(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


y0 = yaw_of(obs["robot0_eef_quat"])
o = obs
for _ in range(20):
    o, *_ = env.step(np.array([0, 0, 0, 0, 0, 0.4, 0]))
y1 = yaw_of(o["robot0_eef_quat"])
print(f"  yaw {y0:.3f} -> {y1:.3f} (Δ={y1 - y0:.3f})")

print("\n=== 单步满幅位移（action=1.0）===")
p0 = o["robot0_eef_pos"].copy()
o, *_ = env.step(np.array([1.0, 0, 0, 0, 0, 0, 0]))
p1 = o["robot0_eef_pos"]
print(f"  单步 x 位移 = {p1[0] - p0[0]:.4f} m （action=1.0 时）")

print("\n=== 位置保持（KP 下零动作 20 步）===")
q0 = o["robot0_eef_pos"].copy()
for _ in range(20):
    o, *_ = env.step(np.zeros(7))
print(f"  漂移 = {np.round(o['robot0_eef_pos'] - q0, 4).tolist()}")

env.close()
print("PROBE2 DONE")
