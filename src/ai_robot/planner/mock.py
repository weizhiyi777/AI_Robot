"""规则版决策（mock）：离线测试或 API 不可用时的回退。"""

from __future__ import annotations

from .commands import parse_command
from .schema import Plan

_KIND_TO_OP = {
    "pick_place": "pick_and_place",
    "pick": "pick",
    "home": "home",
}


def mock_plan(
    instruction: str,
    obs: dict | None = None,
    image_jpeg=None,
    context: str | None = None,
) -> Plan:
    cmd = parse_command(instruction)
    kind = cmd.kind
    op_name = _KIND_TO_OP.get(kind, "pick_and_place")
    op: dict = {"op": op_name}
    if op_name in ("pick", "flip", "pick_and_place") and cmd.object:
        op["object"] = cmd.object
    if op_name in ("place", "pick_and_place") and cmd.bin:
        op["bin"] = cmd.bin
    return Plan(
        instruction=instruction,
        plan=f"规则匹配: {kind}",
        ops=[op],
        status="done",
        source="mock",
    )
