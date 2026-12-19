"""MuJoCo 仿真封装（M1）。

只做最基本的封装：加载场景、步进物理、离屏渲染、读取状态。
后续的 L1 技能层 / L2 决策层都会建立在它之上。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# 必须在 import mujoco 之前设置：Linux headless 环境使用 EGL 离屏渲染；
# macOS 交给 MuJoCo 选择原生 GLFW/OpenGL 后端。
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from .gpu_render import enable_nvidia_egl

enable_nvidia_egl()

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE = (
    PROJECT_ROOT
    / "assets/menagerie/mujoco_menagerie/franka_emika_panda/scene.xml"
)


def _default_camera() -> "mujoco.MjvCamera":
    """俯视 Panda 工作区的自由相机。"""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.3, 0.0, 0.45)
    cam.distance = 1.6
    cam.azimuth = 135
    cam.elevation = -25
    return cam


class PandaSim:
    """Franka Panda 的 MuJoCo 仿真封装：步进 + 渲染 + 状态读取。"""

    def __init__(
        self,
        scene_path: str | Path | None = None,
        model: mujoco.MjModel | None = None,
    ):
        if model is not None:
            self.scene_path = None
            self.model = model
        else:
            self.scene_path = Path(scene_path) if scene_path else DEFAULT_SCENE
            if not self.scene_path.exists():
                raise FileNotFoundError(
                    f"找不到场景文件: {self.scene_path}\n"
                    "请先运行 scripts/fetch_assets.sh 拉取 mujoco_menagerie 模型。"
                )
            self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None
        self._scene_option = mujoco.MjvOption()
        self._scene_option.sitegroup[:] = 0  # 不渲染 tcp 等 site 标记
        self.render_shadows = True
        self.reset()

    # ---- 生命周期 -------------------------------------------------
    def reset(self) -> None:
        """回到关键帧 home（若存在），并刷新运动学状态。"""
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_size = None

    def __enter__(self) -> "PandaSim":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- 物理步进 -------------------------------------------------
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def set_ctrl(self, ctrl) -> None:
        self.data.ctrl[:] = np.asarray(ctrl, dtype=float)

    # ---- 状态读取 -------------------------------------------------
    def get_state(self) -> dict:
        hand_pos = self.get_body_pos("hand")
        cube_pos = self.get_body_pos("cube")
        return {
            "time": float(self.data.time),
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "hand_pos": hand_pos,
            "cube_pos": cube_pos,
        }

    def get_body_pos(self, name: str) -> np.ndarray:
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, name
        )
        if body_id < 0:
            return np.zeros(3)
        return self.data.xpos[body_id].copy()

    # ---- 离屏渲染 -------------------------------------------------
    def _get_renderer(self, width: int, height: int) -> mujoco.Renderer:
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(
                self.model, height=height, width=width
            )
            self._renderer_size = (width, height)
            self._renderer.scene.flags[
                mujoco.mjtRndFlag.mjRND_SHADOW
            ] = int(self.render_shadows)
        return self._renderer

    def set_shadows(self, enabled: bool) -> None:
        """开启/关闭实时阴影（关闭可大幅提速，后续推流用）。"""
        self.render_shadows = bool(enabled)
        if self._renderer is not None:
            self._renderer.scene.flags[
                mujoco.mjtRndFlag.mjRND_SHADOW
            ] = int(self.render_shadows)

    def render(self, width: int = 640, height: int = 480, camera=None) -> np.ndarray:
        """离屏渲染一帧，返回 (H, W, 3) uint8 RGB。"""
        renderer = self._get_renderer(width, height)
        if camera is None:
            camera = _default_camera()
        renderer.update_scene(
            self.data, camera=camera, scene_option=self._scene_option
        )
        return renderer.render()
