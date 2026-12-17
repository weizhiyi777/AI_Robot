"""M2 最小文字指令解析（规则版，后续会被 L2 LLM 决策层替换）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Command:
    kind: str  # "pick_place" | "pick" | "home"
    text: str


def parse_command(text: str) -> Command:
    """把一句自然语言指令映射到当前已实现的技能。"""
    t = text.strip().lower()

    if any(k in t for k in ("回", "复位", "home", "reset", "原点")):
        return Command("home", text)

    # 含"放"的优先按完整抓放处理
    if any(k in t for k in ("放", "place", "put")):
        return Command("pick_place", text)

    if any(k in t for k in ("抓", "拿", "pick", "grab")):
        return Command("pick", text)

    # 兜底：提到方块/箱子默认做完整抓放
    if any(k in t for k in ("方块", "箱子", "block", "box", "bin")):
        return Command("pick_place", text)

    return Command("pick_place", text)
