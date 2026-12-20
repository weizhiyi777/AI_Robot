"""本地 MuJoCo 渲染器：只做运动学重建 + 离屏渲染，不做物理步进。"""

from __future__ import annotations

import io

import mujoco
import numpy as np
from PIL import Image

from ..sim.env import PandaSim
from ..sim.scene import build_task_model

CAMERAS = ("front", "wrist")


def encode_jpeg(rgb: np.ndarray, quality: int = 75) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


class LocalRenderer:
    """用与云端同源的模型，按收到/插值后的状态在本机渲染。"""

    def __init__(
        self,
        model=None,
        *,
        shadows: bool = True,
        camera_map: dict[str, str] | None = None,
    ):
        self.model = model if model is not None else build_task_model()
        self.sim = PandaSim(model=self.model)
        self.sim.set_shadows(shadows)
        self._shadows = bool(shadows)
        # 路名 -> 模型内相机名（如 front -> agentview）；None = 同名
        self.camera_map = dict(camera_map or {})

    def set_shadows(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._shadows:
            self.sim.set_shadows(enabled)
            self._shadows = enabled

    def apply(self, state) -> None:
        """把状态写进本地 MjData；只做 mj_forward，不 mj_step。"""
        data = self.sim.data
        data.qpos[:] = state.qpos
        data.qvel[:] = state.qvel
        data.time = float(state.sim_time)
        mujoco.mj_forward(self.model, data)

    def render(self, camera: str, width: int, height: int) -> np.ndarray:
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera: {camera!r}")
        name = self.camera_map.get(camera, camera)
        return self.sim.render(width=width, height=height, camera=name)

    def close(self) -> None:
        self.sim.close()
