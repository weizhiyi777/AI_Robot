"""M3 动作 chunk schema、数据类与安全校验（护栏）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..sim.scene import TABLE_TOP_Z

# 工作空间安全范围（超出则限幅）
WORKSPACE = {
    "x": (0.28, 0.82),
    "y": (-0.42, 0.42),
    "z": (TABLE_TOP_Z + 0.008, 0.72),
}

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


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


def _r(v: float, n: int = 4) -> float:
    return round(float(v), n)


def validate_plan(
    data: Any,
    instruction: str = "",
    *,
    max_ops: int = 20,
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

    ops: list[dict] = []
    for i, item in enumerate(chunk):
        if not isinstance(item, dict):
            raise PlanError(f"chunk[{i}] 必须是对象")
        op = str(item.get("op") or item.get("skill") or "").strip()
        if not op:
            raise PlanError(f"chunk[{i}] 缺少 op")

        if op in SKILL_OPS:
            ops.append({"op": op})
            continue

        if op == "move_to":
            pos = item.get("pos")
            if not (isinstance(pos, (list, tuple)) and len(pos) == 3):
                raise PlanError(f"chunk[{i}] move_to 需要 pos=[x,y,z]")
            x, y, z = (float(v) for v in pos)
            cx = _clamp(x, *WORKSPACE["x"])
            cy = _clamp(y, *WORKSPACE["y"])
            cz = _clamp(z, *WORKSPACE["z"])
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
            ops.append(new_op)
            continue

        if op == "set_gripper":
            if "open" not in item:
                raise PlanError(f"chunk[{i}] set_gripper 需要 open")
            ops.append(
                {
                    "op": "set_gripper",
                    "open": _r(_clamp(float(item["open"]), 0.0, 1.0), 3),
                }
            )
            continue

        if op == "wait":
            sec = float(item.get("seconds", 0.2))
            ops.append(
                {"op": "wait", "seconds": _r(_clamp(sec, 0.0, 3.0), 2)}
            )
            continue

        raise PlanError(f"chunk[{i}] 未知 op: {op!r}")

    return Plan(
        instruction=instruction,
        plan=plan_text,
        ops=ops,
        status=status,
        raw=data,
    )
