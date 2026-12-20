"""L0 仿真后端接口约定（Protocol）。

本项目有两个实现：

- ``sim/env.PandaSim``        —— 原 M2/M3 场景（自建 MuJoCo 模型）
- ``libero/backend.LiberoBackend`` —— LIBERO/robosuite 场景

**只约定“读”侧**：状态读取与渲染。步进（``step``）刻意不进协议，因为两者的
步进语义不同 —— PandaSim 是纯物理步（``step(n)``），LiberoBackend 是带动作的
控制步（``step(action7)``），由各自的 L1 控制器负责驱动。

技能层（``skills/pick_place``）只依赖下面这些方法 + ``data.time``。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SimBackend(Protocol):
    """L0 后端必须提供的读取接口。"""

    @property
    def data(self) -> Any:
        """需暴露 ``time``（当前仿真/控制时间，秒）。"""
        ...

    def get_body_pos(self, name: str) -> Any:
        """body 世界坐标 (3,)；不存在时返回零向量。"""
        ...

    def render(
        self, width: int = 640, height: int = 480, camera: Any = None
    ) -> Any:
        """离屏渲染一帧，返回 (H, W, 3) uint8 RGB。"""
        ...

    def get_state(self) -> dict:
        ...

    def set_shadows(self, enabled: bool) -> None:
        ...

    def close(self) -> None:
        ...


#: 后端必须具备的属性/方法名，用于运行时自检（Protocol 在 3.10 上
#: 对非方法成员的 isinstance 检查不可靠，故显式列出）。
SIM_BACKEND_REQUIRED = ("data", "get_body_pos", "render", "get_state",
                        "set_shadows", "close")


def missing_members(obj: Any, required: tuple[str, ...]) -> list[str]:
    """返回 obj 缺失的成员名（用于接口符合性自检）。"""
    return [m for m in required if not hasattr(obj, m)]
