"""LIBERO 冒烟测试（P0）：验证环境、离屏渲染、GT 物体位姿、成功判定可用。

用法（需用 LIBERO venv 运行）：
    .venv-libero/bin/python scripts/spike_libero.py
    .venv-libero/bin/python scripts/spike_libero.py --suite libero_spatial --task 0 --steps 50

产出：
    artifacts/libero_spike/{agentview,robot0_eye_in_hand}.png   双相机首帧
    stdout: obs 键名、GT 物体位姿、每步耗时、check_success 结果
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def bootstrap_gl() -> str:
    """在导入 mujoco/robosuite 之前配置 EGL（复用本项目的 GPU 引导）。"""
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from ai_robot.sim.gpu_render import enable_nvidia_egl

        return "nvidia-egl" if enable_nvidia_egl() else "mesa-cpu"
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__}: {e})"


def ensure_torch() -> str:
    """`libero.libero.benchmark` 用 ``torch.load`` 读 ``.init`` 初始状态文件。

    实测这些文件只是 ``torch.save`` 的壳（zip 内只有 ``data.pkl``，无 tensor
    存储），内容是普通 numpy 数组。因此 torch 缺失时提供一个等价加载器兑底，
    避免为一个 pickle 读取器拉几百 MB 的 torch；若环境里装了真 torch 则优先用它。
    """
    try:
        import torch  # noqa: F401

        return "real-torch"
    except ImportError:
        pass

    import io
    import pickle
    import types
    import zipfile

    def _load(path, *args, **kwargs):  # noqa: ANN001, ANN003
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith("data.pkl"))

            class _U(pickle.Unpickler):
                def persistent_load(self, pid):  # noqa: ANN001
                    return None

            return _U(io.BytesIO(zf.read(name))).load()

    shim = types.ModuleType("torch")
    shim.load = _load  # type: ignore[attr-defined]
    sys.modules["torch"] = shim
    return "shim(zip+pickle)"


def get_task(suite_name: str, task_id: int):
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise SystemExit(f"未知 suite {suite_name!r}，可选：{sorted(suites)}")
    suite = suites[suite_name]
    if isinstance(suite, type):  # 该版本返回类，需实例化
        suite = suite()
    task = suite.get_task(task_id)
    return suite, task


def get_init_states(suite, task_id: int):
    """兼容不同版本的初始状态 API。"""
    for name in ("get_task_init_states", "get_task_init_state"):
        fn = getattr(suite, name, None)
        if fn is None:
            continue
        try:
            return fn(task_id)
        except TypeError:
            continue
    raise AttributeError("suite 没有 get_task_init_states(task_id)")


def main() -> int:
    ap = argparse.ArgumentParser(description="LIBERO 冒烟测试")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0, help="初始状态索引")
    ap.add_argument("--steps", type=int, default=50, help="零动作 rollout 步数")
    ap.add_argument("--out", default="artifacts/libero_spike")
    args = ap.parse_args()

    backend = bootstrap_gl()
    print(f"[gl] MUJOCO_GL={os.environ.get('MUJOCO_GL')} backend={backend}")

    print(f"[torch] {ensure_torch()}")

    import mujoco
    import numpy as np
    import robosuite
    from PIL import Image

    from libero.libero.envs import OffScreenRenderEnv

    print(f"[ver] mujoco={mujoco.__version__} robosuite={robosuite.__version__}")

    suite, task = get_task(args.suite, args.task)
    print(f"[task] suite={args.suite} id={args.task}")
    print(f"       name={getattr(task, 'name', '?')}")
    print(f"       instruction={getattr(task, 'language', getattr(task, 'goal', '?'))}")
    bddl_file = None
    fn = getattr(suite, "get_task_bddl_file_path", None)
    if fn is not None:
        bddl_file = fn(args.task)  # 完整路径（含 problem_folder 子目录）
    bddl_file = bddl_file or getattr(task, "bddl_file", None)
    print(f"       bddl={bddl_file}")

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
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

    t0 = time.perf_counter()
    env.reset()
    init_states = get_init_states(suite, args.task)
    state = init_states[args.episode]
    obs = env.set_init_state(state)
    print(f"[env] reset+set_init_state 耗时 {time.perf_counter() - t0:.2f}s")

    # ---- 观测键 ----
    img_keys = [k for k in obs if k.endswith("_image")]
    state_keys = sorted(
        k for k in obs if not k.endswith("_image") and not k.endswith("_depths")
    )
    print(f"[obs] 图像键: {img_keys}")
    print(f"[obs] 状态键({len(state_keys)}): {state_keys}")

    # ---- GT 物体位姿（use_object_obs=True 时直接给）----
    gt = {
        k: [round(float(v), 4) for v in obs[k]]
        for k in state_keys
        if k.endswith("_pos") and not k.startswith("robot0")
    }
    print(f"[gt] 物体位姿({len(gt)}): {json.dumps(gt, ensure_ascii=False)}")

    # ---- 保存双相机首帧 ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in img_keys:
        path = out / f"{k}.png"
        Image.fromarray(obs[k]).save(path)
        print(f"[img] {path} shape={obs[k].shape}")

    # ---- 成功判定（初始态应为 False）----
    s0 = bool(env.check_success())
    print(f"[success] 初始态 check_success={s0}")

    # ---- 零动作 rollout + 每步耗时 ----
    action = np.zeros(7)
    times: list[float] = []
    for i in range(args.steps):
        t = time.perf_counter()
        obs, _reward, _done, _info = env.step(action)
        times.append(time.perf_counter() - t)
    times.sort()
    n = len(times)
    print(
        f"[rollout] {args.steps} 步 | 每步中位 {times[n // 2] * 1000:.1f}ms "
        f"| p95 {times[int(n * 0.95)] * 1000:.1f}ms "
        f"| 等效 {1 / (times[n // 2]):.0f} Hz"
    )
    print(f"[success] rollout 后 check_success={bool(env.check_success())}")

    env.close()

    # ---- 顺带验证本项目在该 venv 下可运行 ----
    try:
        import ai_robot  # noqa: F401

        print(f"[ai_robot] import ok -> {ai_robot.__file__}")
    except Exception as e:  # noqa: BLE001
        print(f"[ai_robot] FAIL: {type(e).__name__}: {e}")
        return 1

    print("SPIKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
