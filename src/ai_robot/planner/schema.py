"""M3 动作 chunk schema、数据类与安全校验（护栏）。"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from ..sim.scene import DEFAULT_SPEC
from ..sim.spec import SceneSpec

# 流式计划哨兵：模型输出结束（无更多 op）
STREAM_END = object()

# 工作空间安全范围（超出则限幅；定义已归一到 SceneSpec，这里保留模块级名字兼容）
WORKSPACE = DEFAULT_SPEC.workspace

SKILL_OPS = {"pick", "place", "pick_and_place", "home", "flip"}


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    instruction: str
    plan: str = ""
    ops: list[dict] = field(default_factory=list)
    status: str = "in_progress"
    raw: dict | None = None
    latency: float = 0.0
    reasoning: str | None = None
    version: int = 0
    instr_id: int = 0
    round_index: int = 0
    source: str = "llm"  # "llm" | "mock"
    usage: dict | None = None
    # 流式计划：模型边生成边把合法 op 推入队列，执行器可立即消费
    streaming: bool = False
    prefetched: bool = False
    executing: bool = False
    error: BaseException | None = None
    done_event: threading.Event = field(
        default_factory=threading.Event, repr=False
    )
    _op_queue: "queue.Queue | None" = field(default=None, repr=False)

    # ---- 流式计划接口 ---------------------------------------------
    def init_stream(self) -> None:
        self.streaming = True
        self._op_queue = queue.Queue()
        self.done_event.clear()

    def push_op(self, op: dict) -> None:
        """追加一个已校验的 op，并唤醒等待中的执行器。"""
        self.ops.append(op)
        if self._op_queue is not None:
            self._op_queue.put(op)

    def finish_stream(self, *, error: BaseException | None = None) -> None:
        if error is not None:
            self.error = error
        if self._op_queue is not None:
            self._op_queue.put(STREAM_END)
        self.done_event.set()

    def next_op(self, timeout: float = 0.02) -> Any:
        """取下一个流式 op；无可用时抛 queue.Empty；结束返回 STREAM_END。"""
        assert self._op_queue is not None
        return self._op_queue.get(timeout=timeout)


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _r(v: float, n: int = 4) -> float:
    return round(float(v), n)


def validate_op(item: Any, i: int, spec: SceneSpec | None = None) -> dict:
    """校验并规范化单个 op（流式/整包校验共用）。

    spec: 场景规格，决定名称解析与工作空间限幅；缺省为原 M2 场景。
    """
    spec = spec or DEFAULT_SPEC
    if not isinstance(item, dict):
        raise PlanError(f"chunk[{i}] 必须是对象")
    op = str(item.get("op") or item.get("skill") or "").strip()
    if not op:
        raise PlanError(f"chunk[{i}] 缺少 op")

    if op in SKILL_OPS:
        out: dict[str, Any] = {"op": op}
        if op in ("pick", "flip", "pick_and_place"):
            if "object" in item or "block" in item:
                raw = item.get("object", item.get("block"))
                try:
                    out["object"] = spec.resolve_object(raw)
                except ValueError as e:
                    raise PlanError(f"chunk[{i}] {e}") from e
        if op in ("place", "pick_and_place"):
            if "bin" in item or "target" in item:
                raw = item.get("bin", item.get("target"))
                try:
                    out["bin"] = spec.resolve_receptacle(raw)
                except ValueError as e:
                    raise PlanError(f"chunk[{i}] {e}") from e
        return out

    if op == "move_to":
        pos = item.get("pos")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 3):
            raise PlanError(f"chunk[{i}] move_to 需要 pos=[x,y,z]")
        x, y, z = (float(v) for v in pos)
        cx = _clamp(x, *spec.workspace["x"])
        cy = _clamp(y, *spec.workspace["y"])
        cz = _clamp(z, *spec.workspace["z"])
        new_op: dict[str, Any] = {
            "op": "move_to",
            "pos": [_r(cx), _r(cy), _r(cz)],
        }

        quat = item.get("quat", "top_down")
        if quat in (None, "top_down", "down"):
            new_op["quat"] = "top_down"
        elif quat == "keep":
            new_op["quat"] = "keep"
        elif isinstance(quat, (list, tuple)) and len(quat) == 4:
            q = [float(v) for v in quat]
            norm = sum(v * v for v in q) ** 0.5
            if norm < 1e-6:
                raise PlanError(f"chunk[{i}] quat 非法（零向量）")
            new_op["quat"] = [_r(v / norm, 5) for v in q]
        else:
            raise PlanError(f"chunk[{i}] quat 非法")

        g = item.get("gripper", None)
        if g is not None:
            new_op["gripper"] = _r(_clamp(float(g), 0.0, 1.0), 3)
        return new_op

    if op == "set_gripper":
        if "open" not in item:
            raise PlanError(f"chunk[{i}] set_gripper 需要 open")
        return {
            "op": "set_gripper",
            "open": _r(_clamp(float(item["open"]), 0.0, 1.0), 3),
        }

    if op == "wait":
        sec = float(item.get("seconds", 0.2))
        return {"op": "wait", "seconds": _r(_clamp(sec, 0.0, 3.0), 2)}

    raise PlanError(f"chunk[{i}] 未知 op: {op!r}")


def validate_plan(
    data: Any,
    instruction: str = "",
    *,
    max_ops: int = 20,
    spec: SceneSpec | None = None,
) -> Plan:
    """校验 LLM 输出的 JSON 并转换为安全的 Plan。"""
    if not isinstance(data, dict):
        raise PlanError("输出必须是 JSON 对象")

    chunk = data.get("chunk", [])
    if chunk is None:
        chunk = []
    if not isinstance(chunk, list):
        raise PlanError("chunk 必须是数组")
    if len(chunk) > max_ops:
        raise PlanError(f"chunk 过长 ({len(chunk)} > {max_ops})")

    plan_text = str(data.get("plan", "") or "")
    status = str(data.get("status", "in_progress") or "in_progress")
    if status not in ("in_progress", "done"):
        status = "in_progress"

    ops = [validate_op(item, i, spec) for i, item in enumerate(chunk)]

    return Plan(
        instruction=instruction,
        plan=plan_text,
        ops=ops,
        status=status,
        raw=data,
    )
