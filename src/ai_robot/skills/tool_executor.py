"""可被上层 Agent 调用的机器人技能工具执行器。

设计目标：

- 上层（DeepSeek 监督/规划）只输出结构化的工具名与参数；
- 工具执行器负责注册、参数/前置条件检查、步数统计、异常兜底和调用历史；
- 工具本身可以是规则原语、经典视觉伺服，或包装后的 VLA/学习策略；
- 执行器不读取物体真值，前置条件只检查 proprio/图像等部署时可获得的信息。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from .vla_skill import DUMMY_ACTION


@dataclass
class ToolResult:
    """一次工具调用的结果，供 Agent 观察并决定下一步。"""

    ok: bool = False
    steps: int = 0
    message: str = ""
    reason: str = ""
    data: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ToolSpec:
    name: str
    handler: Callable[[dict], ToolResult]
    description: str = ""
    parameters: dict = field(default_factory=dict)
    precondition: Callable[[dict], tuple[bool, str]] | None = None
    #: 单次 episode 内最多允许调用次数；None 表示不限制。
    max_calls: int | None = None


class ToolExecutor:
    """轻量工具注册与执行层。"""

    def __init__(self, log: Callable | None = None):
        self._tools: dict[str, ToolSpec] = {}
        self._counts: dict[str, int] = {}
        self.log = log or (lambda *a, **k: None)
        self.history: list[dict] = []

    def register(
        self,
        name: str,
        handler: Callable[[dict], ToolResult],
        *,
        description: str = "",
        parameters: dict | None = None,
        precondition: Callable[[dict], tuple[bool, str]] | None = None,
        max_calls: int | None = None,
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            handler=handler,
            description=description,
            parameters=dict(parameters or {}),
            precondition=precondition,
            max_calls=max_calls,
        )
        self._counts.setdefault(name, 0)

    def has(self, name: str) -> bool:
        return name in self._tools

    def available(self) -> dict[str, dict]:
        return {
            name: {
                "description": spec.description,
                "parameters": spec.parameters,
                "max_calls": spec.max_calls,
            }
            for name, spec in self._tools.items()
        }

    def calls_of(self, name: str) -> int:
        return int(self._counts.get(name, 0))

    def execute(
        self,
        name: str,
        arguments: dict | None = None,
        *,
        log: Callable | None = None,
    ) -> ToolResult:
        log = log or self.log
        args = dict(arguments or {})
        spec = self._tools.get(name)
        if spec is None:
            res = ToolResult(
                ok=False,
                message=f"未知工具: {name}",
                reason="unknown_tool",
            )
            self._record(name, args, res, 0.0)
            return res
        if spec.max_calls is not None and self.calls_of(name) >= spec.max_calls:
            res = ToolResult(
                ok=False,
                message=f"工具 {name} 已达调用上限 {spec.max_calls}",
                reason="max_calls",
            )
            self._record(name, args, res, 0.0)
            return res

        if spec.precondition is not None:
            try:
                ok, reason = spec.precondition(args)
            except Exception as e:  # noqa: BLE001
                ok, reason = False, f"precondition_error: {e}"
            if not ok:
                res = ToolResult(
                    ok=False,
                    message=f"工具 {name} 前置条件不满足: {reason}",
                    reason="precondition",
                )
                self._record(name, args, res, 0.0)
                log(f"[tool] 拒绝 {name}: {reason}")
                return res

        t0 = time.perf_counter()
        try:
            res = spec.handler(args)
            if not isinstance(res, ToolResult):
                res = ToolResult(ok=bool(res), message=str(res))
        except Exception as e:  # noqa: BLE001
            res = ToolResult(
                ok=False,
                message=f"{type(e).__name__}: {e}",
                reason="exception",
            )
        elapsed = time.perf_counter() - t0
        if not res.data.get("no_count", False):
            self._counts[name] = self.calls_of(name) + 1
        self._record(name, args, res, elapsed)
        log(
            f"[tool] {name}#{self.calls_of(name)} "
            f"ok={res.ok} steps={res.steps} elapsed={elapsed:.2f}s "
            f"msg={res.message}"
        )
        return res

    def _record(
        self,
        name: str,
        arguments: dict,
        result: ToolResult,
        elapsed_s: float,
    ) -> None:
        self.history.append(
            {
                "name": name,
                "arguments": dict(arguments),
                "ok": bool(result.ok),
                "steps": int(result.steps),
                "message": result.message,
                "reason": result.reason,
                "elapsed_s": round(elapsed_s, 3),
            }
        )


# ---------------------------------------------------------------------------
# 通用原子动作工具的实现辅助
# ---------------------------------------------------------------------------


def open_gripper(
    backend: Any,
    *,
    steps: int = 6,
    max_steps: int | None = None,
) -> tuple[int, bool]:
    """保持末端不动并张开夹爪；返回 (执行步数, 是否提前成功)。"""
    used = 0
    limit = steps if max_steps is None else min(steps, max_steps)
    for _ in range(max(0, limit)):
        backend.step(
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        )
        used += 1
        try:
            if backend.check_success():
                return used, True
        except Exception:  # noqa: BLE001
            pass
    return used, False


def move_vertical(
    backend: Any,
    *,
    target_z: float | None = None,
    dz_cmd: float = 0.5,
    steps: int = 10,
    gripper_cmd: float = -1.0,
    max_steps: int | None = None,
) -> tuple[int, bool]:
    """垂直抬升/下降，保持 XY 不动；返回 (执行步数, 是否提前成功)。"""
    used = 0
    limit = steps if max_steps is None else min(steps, max_steps)
    for _ in range(max(0, limit)):
        eef = np.asarray(backend.obs.get("robot0_eef_pos"), dtype=float)
        if target_z is not None:
            if dz_cmd >= 0 and float(eef[2]) >= float(target_z):
                break
            if dz_cmd < 0 and float(eef[2]) <= float(target_z):
                break
        backend.step(
            np.array(
                [0.0, 0.0, float(dz_cmd), 0.0, 0.0, 0.0, float(gripper_cmd)],
                dtype=np.float32,
            )
        )
        used += 1
        try:
            if backend.check_success():
                return used, True
        except Exception:  # noqa: BLE001
            pass
    return used, False


__all__ = [
    "ToolExecutor",
    "ToolResult",
    "ToolSpec",
    "DUMMY_ACTION",
    "open_gripper",
    "move_vertical",
]
