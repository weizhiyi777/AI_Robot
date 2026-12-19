"""M2 最小文字指令解析（规则版，后续会被 L2 LLM 决策层替换）。"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Command:
    kind: str  # "pick_place" | "pick" | "home"
    text: str
    object: str | None = None
    bin: str | None = None


_BLOCK_COLOR_TO_NAME = {
    "红": "red_block",
    "绿": "green_block",
    "蓝": "blue_block",
}
_BIN_COLOR_TO_NAME = {
    "蓝": "blue_bin",
    "绿": "green_bin",
}


def parse_command(text: str) -> Command:
    """把一句自然语言指令映射到当前已实现的技能（mock / CLI 用）。"""
    t = text.strip().lower()

    block_match = re.search(r"(红|绿|蓝)色?方?块", t)
    bin_match = re.search(r"(蓝|绿)色?(?:方?框|箱(?:子)?)", t)
    obj = _BLOCK_COLOR_TO_NAME.get(block_match.group(1)) if block_match else None
    bin_name = _BIN_COLOR_TO_NAME.get(bin_match.group(1)) if bin_match else None

    if any(k in t for k in ("回", "复位", "home", "reset", "原点")):
        return Command("home", text, obj, bin_name)

    # 含"放"的优先按完整抓放处理
    if any(k in t for k in ("放", "place", "put")):
        return Command("pick_place", text, obj, bin_name)

    if any(k in t for k in ("抓", "拿", "pick", "grab")):
        return Command("pick", text, obj, bin_name)

    # 兜底：提到方块/箱子默认做完整抓放
    if any(k in t for k in ("方块", "箱子", "block", "box", "bin")):
        return Command("pick_place", text, obj, bin_name)

    return Command("pick_place", text, obj, bin_name)
