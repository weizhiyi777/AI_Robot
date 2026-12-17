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
    kind = parse_command(instruction).kind
    op = _KIND_TO_OP.get(kind, "pick_and_place")
    return Plan(
        instruction=instruction,
        plan=f"规则匹配: {kind}",
        ops=[{"op": op}],
        status="done",
        source="mock",
    )
