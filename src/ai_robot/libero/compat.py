"""LIBERO 兼容层：EGL 引导、torch shim、suite / env 工厂。

把 P0 冒烟测试里踩出来的坑集中在这里，供 backend 与脚本复用：
- ``bootstrap_gl()``：导入 mujoco 之前启用 NVIDIA EGL（复用本项目引导）；
- ``ensure_torch()``：``libero.libero.benchmark`` 用 ``torch.load`` 读 ``.init``，
  实测那些文件只是 torch.save 的壳（zip 内只有 data.pkl、无 tensor 存储），
  因此 torch 缺失时用等价加载器兜底，免掉几百 MB 依赖；
- ``load_suite()``：该版本 ``get_benchmark_dict()`` 返回的是类，需实例化。
"""

from __future__ import annotations

import os
import sys

__all__ = ["bootstrap_gl", "ensure_torch", "load_suite", "make_env"]


def bootstrap_gl() -> str:
    """在导入 mujoco/robosuite 之前配置 EGL；返回渲染后端标识。"""
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from ..sim.gpu_render import enable_nvidia_egl

        return "nvidia-egl" if enable_nvidia_egl() else "mesa-cpu"
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__}: {e})"


def _relax_weights_only(torch) -> None:  # noqa: ANN001
    """torch 2.6 起 ``torch.load`` 默认 ``weights_only=True``。

    LIBERO 的 ``get_task_init_states`` 等第三方调用加载的 .pt 内含 numpy
    对象（numpy 1.x 模块路径不在 torch 默认白名单），会抛 UnpicklingError
    —— 装真 torch 前由 shim 加载（不检查）所以未暴露。这里 wrap 默认
    ``weights_only=False``（这些文件来自本仓库/官方数据，可信）；
    调用方显式传入的值优先（``setdefault`` 不覆盖）。
    """
    if getattr(torch, "_ai_robot_weights_only_relaxed", False):
        return
    orig_load = torch.load

    def _load(*args, **kwargs):  # noqa: ANN001, ANN002
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _load
    torch._ai_robot_weights_only_relaxed = True  # type: ignore[attr-defined]


def ensure_torch() -> str:
    """保证 ``import torch`` 可用（真 torch 优先，否则装 shim）。"""
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    else:
        _relax_weights_only(torch)
        return "real-torch"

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


def load_suite(suite_name: str):
    """实例化 LIBERO suite（兼容返回类/返回实例两种版本）。"""
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise ValueError(f"未知 suite {suite_name!r}，可选：{sorted(suites)}")
    suite = suites[suite_name]
    return suite() if isinstance(suite, type) else suite


def make_env(
    bddl_file: str,
    *,
    cameras: tuple[str, ...] = ("agentview", "robot0_eye_in_hand"),
    width: int = 128,
    height: int = 128,
    control_freq: float = 20.0,
    horizon: int = 1000,
    use_camera_obs: bool = True,
):
    """构造 LIBERO 离屏环境。

    ``use_camera_obs=False`` 时 env.step 不再每步渲染两路相机，改由
    ``LiberoBackend.render`` 按需调用 ``env.sim.render``，可显著降低
    CPU 渲染开销（图像内容与相机观测一致）。
    """
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_names=list(cameras),
        camera_heights=height,
        camera_widths=width,
        control_freq=control_freq,
        horizon=horizon,
        ignore_done=True,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=bool(use_camera_obs),
        use_object_obs=True,
    )
