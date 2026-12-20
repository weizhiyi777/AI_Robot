"""LIBERO 探针 3：查清朝向控制为何无响应（control_ori / 力矩饱和 / 步数积累）。"""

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


def make_env():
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
    return env, obs


def quat_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def euler(q):
    R = quat_to_mat(q)
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    roll = np.arctan2(R[2, 1], R[2, 2])
    return np.array([roll, pitch, yaw])


env, obs = make_env()
robot = env.robots[0]
ctrl = robot.controller
print("=== OSC 控制器参数 ===")
for a in sorted(dir(ctrl)):
    if a.startswith("_"):
        continue
    v = getattr(ctrl, a)
    if isinstance(v, (int, float, np.ndarray, bool, str)):
        print(f"  {a} = {np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v}")

print("\n=== 逐步打印：纯 yaw 动作 = 1.0 ===")
o = obs
e0 = euler(o["robot0_eef_quat"])
print(f"  t=0  euler={np.round(e0, 3).tolist()} pos={np.round(o['robot0_eef_pos'], 3).tolist()}")
for i in range(1, 6):
    o, *_ = env.step(np.array([0, 0, 0, 0, 0, 1.0, 0]))
    e = euler(o["robot0_eef_quat"])
    print(
        f"  t={i}  euler={np.round(e, 3).tolist()} "
        f"Δyaw={e[2] - e0[2]:+.4f} pos={np.round(o['robot0_eef_pos'], 3).tolist()}"
    )

print("\n=== 换个思路：看 goal 与实际 ===")
try:
    print("  ctrl.goal_ori:", np.round(getattr(ctrl, "goal_ori", np.zeros(3)), 3).tolist())
except Exception as e:  # noqa: BLE001
    print("  无 goal_ori:", e)
print("  ctrl 属性:", [a for a in dir(ctrl) if "goal" in a or "ori" in a])

print("\n=== 力矩饱和检查：command vs actual ===")
for _ in range(10):
    o, *_ = env.step(np.array([0, 0, 0, 0, 0, 1.0, 0]))
print(
    f"  10 步后 Δyaw={euler(o['robot0_eef_quat'])[2] - e0[2]:+.4f} "
    f"ctrl={np.round(env.sim.data.ctrl, 2).tolist()}"
)
print(f"  actuator_ctrlrange[6:12]={np.round(env.sim.model.actuator_ctrlrange[6:12], 2).tolist()}")

print("\n=== 对照：平移 10 步 action=1.0 ===")
p0 = o["robot0_eef_pos"].copy()
for _ in range(10):
    o, *_ = env.step(np.array([1.0, 0, 0, 0, 0, 0, 0]))
print(f"  Δx={o['robot0_eef_pos'][0] - p0[0]:+.4f} m")

env.close()
print("PROBE3 DONE")
