"""LIBERO bddl 任务文件解析。

bddl 里有决策与评测需要的全部语义信息：

    (:language pick up the black bowl ... )          # 自然语言指令
    (:fixtures main_table - table ...)               # 场景固定件（桌/柜/灶）
    (:objects akita_black_bowl_1 ... - akita_black_bowl)   # 可抓物体
    (:obj_of_interest akita_black_bowl_1 plate_1)    # 本任务涉及的对象
    (:goal (And (On akita_black_bowl_1 plate_1)))    # 成功条件
    (:init (On akita_black_bowl_1 main_table_...))   # 初始关系
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


def _block(text: str, key: str) -> str | None:
    """取出 ``(:key ...)`` 顶层括号块（按括号深度配对）。"""
    i = text.find("(:%s" % key)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        ch = text[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[i : j + 1]
    return None


def _split_typed(block_body: str) -> dict[str, str]:
    """解析 ``name1 name2 - typeA name3 - typeB`` 形式，返回 {name: type}。

    按 '-' 切分后：第 0 段全是名字；后续每段的第一个 token 是**上一段名字**
    的类型，其余 token 才是本段的名字（最后一段可能只有类型没有名字）。
    """
    out: dict[str, str] = {}
    parts = block_body.split("-")
    prev_names: list[str] = []
    for idx, part in enumerate(parts):
        tokens = re.findall(r"[A-Za-z0-9_]+", part)
        if idx == 0:
            prev_names = tokens
            continue
        if not tokens:
            continue
        typ = tokens[0]
        for name in prev_names:
            out[name] = typ
        prev_names = tokens[1:]
    for name in prev_names:  # 末尾未闭合的名字
        out.setdefault(name, "")
    return out


@dataclass
class BddlTask:
    """一个 bddl 任务的语义摘要。"""

    path: str
    language: str = ""
    objects: dict[str, str] = field(default_factory=dict)  # name -> type
    fixtures: dict[str, str] = field(default_factory=dict)  # name -> type
    obj_of_interest: list[str] = field(default_factory=list)
    goals: list[tuple[str, str]] = field(default_factory=list)  # (On a b)
    inits: list[tuple[str, str]] = field(default_factory=list)
    regions: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )

    @property
    def goal_object(self) -> str | None:
        """被放置的物体（On 的第一个参数）。"""
        return self.goals[0][0] if self.goals else None

    @property
    def goal_target(self) -> str | None:
        """放置目标（On 的第二个参数）。"""
        return self.goals[0][1] if self.goals else None

    @classmethod
    def from_file(cls, path: str | Path) -> "BddlTask":
        text = Path(path).read_text(encoding="utf-8", errors="replace")

        lang_block = _block(text, "language") or ""
        language = lang_block[len("(:language") :].strip().rstrip(")").strip()

        obj_block = _block(text, "objects") or ""
        objects = _split_typed(obj_block[len("(:objects") :])

        fix_block = _block(text, "fixtures") or ""
        fixtures = _split_typed(fix_block[len("(:fixtures") :])

        ioi_block = _block(text, "obj_of_interest") or ""
        obj_of_interest = re.findall(
            r"[A-Za-z0-9_]+", ioi_block[len("(:obj_of_interest") :]
        )

        goal_block = _block(text, "goal") or ""
        # On / In 都是“放置类”目标（In 只出现在 libero_object 等 suite，
        # 漏掉会导致 goal_target=None、放置目标退化成桌面）
        goals = [
            (a, b)
            for a, b in re.findall(
                r"\((?:On|In)\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)",
                goal_block,
            )
        ]

        init_block = _block(text, "init") or ""
        inits = [
            (a, b)
            for a, b in re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\)", init_block)
        ]

        regions: dict[str, tuple[float, float, float, float]] = {}
        reg_block = _block(text, "regions") or ""
        for m in re.finditer(
            r"\(([A-Za-z0-9_]+)\s*\(:(?:target|ranges)", reg_block
        ):
            name = m.group(1)
            sub = reg_block[m.start() :]
            rm = re.search(
                r"\(:ranges\s*\(\(\s*([-\d.eE]+)\s+([-\d.eE]+)\s+"
                r"([-\d.eE]+)\s+([-\d.eE]+)\s*\)\)", sub
            )
            if rm:
                regions[name] = tuple(float(v) for v in rm.groups())  # type: ignore[assignment]

        return cls(
            path=str(path),
            language=language,
            objects=objects,
            fixtures=fixtures,
            obj_of_interest=obj_of_interest,
            goals=goals,
            inits=inits,
            regions=regions,
        )
