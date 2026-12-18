"""NVIDIA GPU 离屏渲染引导（不改系统库 / 不改容器配置）。

容器里只要有 NVIDIA 设备节点和 CUDA 用户态库，就可以把与内核驱动同版本的
`libnvidia-gl-*` 用户态图形库解压到项目 `assets/nvidia-gl/`（见
`scripts/setup_gpu_render.sh`）。本模块在首次渲染前：

1. 用 RTLD_GLOBAL 预加载 EGL 依赖库（glsi / eglcore）；
2. 生成指向该目录的 glvnd EGL vendor JSON，并设置
   `__EGL_VENDOR_LIBRARY_DIRS`，让 EGL 优先选择 NVIDIA GPU。

若没有设备节点或库文件，则静默回退到系统默认（Mesa/llvmpipe CPU）。
设置环境变量 `AI_ROBOT_GPU_RENDER=0` 可强制禁用 GPU 渲染。
"""

from __future__ import annotations

import ctypes
import json
import os
import tempfile
from pathlib import Path

_STATE: bool | None = None
_LIB_DIR: Path | None = None


def _candidate_dirs() -> list[Path]:
    env_dir = os.environ.get("AI_ROBOT_NVIDIA_GL_DIR")
    dirs: list[Path] = []
    if env_dir:
        dirs.append(Path(env_dir))
    project_root = Path(__file__).resolve().parents[3]
    dirs.append(project_root / "assets" / "nvidia-gl" / "lib")
    dirs.append(Path("/opt/nvidia-gl/usr/lib/x86_64-linux-gnu"))
    return dirs


def _find_lib_dir() -> Path | None:
    for d in _candidate_dirs():
        if (d / "libEGL_nvidia.so.0").exists():
            return d
    return None


def enable_nvidia_egl() -> bool:
    """尝试启用 NVIDIA EGL 离屏渲染；返回是否成功完成引导。"""
    global _STATE, _LIB_DIR
    if _STATE is not None:
        return _STATE

    flag = os.environ.get("AI_ROBOT_GPU_RENDER", "1").strip().lower()
    if flag in {"0", "false", "off", "no"}:
        _STATE = False
        return False
    if not Path("/dev/nvidiactl").exists():
        _STATE = False
        return False

    lib_dir = _find_lib_dir()
    if lib_dir is None:
        _STATE = False
        return False

    # 预加载 EGL 依赖（glsi 在 eglcore 之前），使其 SONAME 可被 dlopen 解析
    for pattern in (
        "libnvidia-tls.so.*",
        "libnvidia-glsi.so.*",
        "libnvidia-eglcore.so.*",
    ):
        matches = sorted(lib_dir.glob(pattern))
        if not matches:
            continue
        # 优先真实文件，避免误加载同名悬空链接
        real = [p for p in matches if p.is_file() and not p.is_symlink()]
        target = (real or matches)[0]
        try:
            ctypes.CDLL(str(target), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            _STATE = False
            return False

    vendor_dir = Path(tempfile.gettempdir()) / "ai_robot_nvidia_egl"
    json_path = vendor_dir / "10_nvidia.json"
    try:
        vendor_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "file_format_version": "1.0.0",
            "ICD": {
                "library_path": str(
                    (lib_dir / "libEGL_nvidia.so.0").absolute()
                )
            },
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        _STATE = False
        return False

    vendor_dirs = [str(vendor_dir)]
    existing = os.environ.get("__EGL_VENDOR_LIBRARY_DIRS")
    if existing:
        vendor_dirs.extend(d for d in existing.split(":") if d)
    else:
        system_dir = Path("/usr/share/glvnd/egl_vendor.d")
        if system_dir.is_dir():
            vendor_dirs.append(str(system_dir))
    os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = ":".join(
        dict.fromkeys(vendor_dirs)
    )

    _LIB_DIR = lib_dir
    _STATE = True
    return True


def gpu_render_enabled() -> bool:
    """是否已启用基于 NVIDIA EGL 的 GPU 渲染。"""
    return enable_nvidia_egl()


def render_backend() -> str:
    """当前渲染后端标识：`nvidia-egl` 或 `mesa-cpu`。"""
    return "nvidia-egl" if enable_nvidia_egl() else "mesa-cpu"
