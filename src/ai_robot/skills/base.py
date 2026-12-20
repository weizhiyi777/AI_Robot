"""L1 控制器接口约定（Protocol）。

本项目有两个实现：

- ``skills/controller.SkillController``   —— IK + 关节平滑 + 500Hz 物理步
- ``libero/controller.LiberoController``  —— robosuite OSC_POSE 增量 + 20Hz 控制步

``skills/pick_place.PickPlaceSkill`` 只依赖下面这套签名，因此同一份技能状态机
可以跑在两个后端上（P1 的验证方式：脚本化抓放在 LIBERO 上 4/5 成功）。

必需成员见 ``CONTROLLER_REQUIRED``，用 ``missing_members()`` 做自检。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..sim.backend import missing_members
from ..sim.spec import SceneSpec


@runtime_checkable
class Controller(Protocol):
    """L1 控制器必须提供的动作接口。"""

    #: 后端（技能层通过 ``c.sim.get_body_pos(...)`` 取真值）
    sim: Any
    #: 场景规格（决定抓取/抬升/释放高度与名称解析）
    spec: SceneSpec
    #: 夹爪状态，需暴露 ``value``（0..255，255=全开）
    gripper: Any
    #: 每个控制周期的回调（录像/指标用），可为 None
    on_tick: Any
    #: 打断事件（任意带 ``is_set()`` 的对象），置位后应抛 Interrupted
    cancel_event: Any

    def tcp_pose(self) -> tuple[Any, Any]:
        """返回 (位置 (3,), 世界系旋转矩阵 (3,3))。"""
        ...

    def move_to_pose(
        self,
        pos: Any,
        quat: Any,
        *,
        gripper: float | None = None,
        pos_tol: float = 0.015,
        rot_tol: float = 0.05,
        timeout: float = 8.0,
        blend_tol: float | None = None,
        blend_rot_tol: float | None = None,
    ) -> bool:
        """移动到目标末端位姿；gripper: 1=张开 0=闭合 None=保持。"""
        ...

    def set_gripper(
        self, openness: float, timeout: float = 2.0, *, wait: bool = True
    ) -> bool:
        """0=全闭，1=全开。"""
        ...

    def wait(self, seconds: float) -> None: ...

    def hold(self) -> None: ...

    def go_home(self, timeout: float = 8.0) -> bool: ...

    def tick(self, n: int = 1) -> None: ...

    def run_for(self, seconds: float) -> None: ...

    def reset(self) -> None:
        """后端 reset 之后同步控制器内部状态。"""
        ...


CONTROLLER_REQUIRED = (
    "sim",
    "spec",
    "gripper",
    "tcp_pose",
    "move_to_pose",
    "set_gripper",
    "wait",
    "hold",
    "go_home",
    "tick",
    "run_for",
    "reset",
)


def check_controller(obj: Any) -> list[str]:
    """返回控制器缺失的成员名（空列表 = 符合约定）。"""
    missing = missing_members(obj, CONTROLLER_REQUIRED)
    if not missing and not hasattr(obj.gripper, "value"):
        missing.append("gripper.value")
    return missing
