"""通用视觉目标 grounding 数据结构与解析。

Hybrid 工具层不再按物体类别（碗/盘子）写死检测器，而是消费 grounding
输出：目标物体/目标容器的腕相机像素点或 bbox，以及空间关系。grounding
本身只允许读取图像、指令和对话上下文，不读仿真物体真值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GROUND_SYSTEM = """你是机械臂的视觉目标定位器（grounding）。你只能看到 front（全局俯视）和 wrist（腕部）两路图像和用户指令，不会收到物体坐标、夹爪状态或成功判定；所有位置判断必须来自图像。

请定位当前子任务需要的目标物体（要操作/抓取/推动的物体）和目标容器/区域（要放置到的地方）。只输出 JSON 对象：
{
  "subtask": "pick|place|push|open|close|press|verify|unknown",
  "target": {
    "label": "目标物体的简短英文/中文名称",
    "wrist_point": [x, y],
    "bbox": [x0, y0, x1, y1]
  } 或 null,
  "receptacle": {
    "label": "目标容器/区域的名称",
    "wrist_point": [x, y],
    "bbox": [x0, y0, x1, y1]
  } 或 null,
  "relation": "on|in|left_of|right_of|near|unknown",
  "reason": "简短依据"
}

坐标要求：
- wrist_point 是 256x256 wrist 图像内的像素坐标 [x, y]，原点左上；
- bbox 是 wrist 图像中的 [x0, y0, x1, y1]；
- 不确定或目标不在 wrist 画面内时，point/bbox 输出 null，不要编造；
- 如果当前夹爪已经夹着目标物体，target 指向腕相机里被夹住的物体；
- target.wrist_point 应指向适合夹爪抓取的部位（把手/边缘/可夹持点），不要机械地输出大物体几何中心；
- 只描述图像里能看到的物体，不要输出世界坐标/米制数值，不要输出动作序列。"""

_NEED_HINT = {
    "pick": "当前准备调用 pick：请定位要抓取的目标物体；若指令需要放到某处，也顺便定位 receptacle。",
    "place": "当前准备调用 place：请定位夹爪正在夹持的物体（若可见）以及要放置到的目标容器/区域。",
    "auto": "请按用户指令定位目标物体和（如果存在）目标容器/区域。",
    "verify": "请检查当前图像中目标物体是否已被夹住/是否位于目标区域，并给出目标位置。",
}


@dataclass
class GroundedTarget:
    label: str = ""
    point: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] | None = None
    confidence: float | None = None

    def resolved_point(
        self, width: int = 256, height: int = 256
    ) -> tuple[float, float] | None:
        if self.point is not None:
            x, y = self.point
            if -1e-6 <= x <= width + 1e-6 and -1e-6 <= y <= height + 1e-6:
                return (float(x), float(y))
        if self.bbox is not None:
            x0, y0, x1, y1 = self.bbox
            return ((float(x0) + float(x1)) / 2.0, (float(y0) + float(y1)) / 2.0)
        return None

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "point": list(self.point) if self.point is not None else None,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": self.confidence,
        }


@dataclass
class GroundingResult:
    subtask: str = "unknown"
    target: GroundedTarget | None = None
    receptacle: GroundedTarget | None = None
    relation: str = ""
    reason: str = ""
    raw: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "subtask": self.subtask,
            "target": self.target.as_dict() if self.target else None,
            "receptacle": self.receptacle.as_dict() if self.receptacle else None,
            "relation": self.relation,
            "reason": self.reason,
        }


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_xy(v: Any, width: int, height: int) -> tuple[float, float] | None:
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return None
    x, y = _num(v[0]), _num(v[1])
    if x is None or y is None:
        return None
    # 兼容模型输出归一化坐标 [0,1]；提示词要求像素坐标，但做一次容错。
    if 0.0 <= x <= 1.5 and 0.0 <= y <= 1.5:
        x, y = x * width, y * height
    if not (0.0 <= x <= width and 0.0 <= y <= height):
        return None
    return (float(x), float(y))


def _parse_bbox(
    v: Any, width: int, height: int
) -> tuple[float, float, float, float] | None:
    if not isinstance(v, (list, tuple)) or len(v) < 4:
        return None
    vals = [_num(z) for z in v[:4]]
    if any(z is None for z in vals):
        return None
    x0, y0, x1, y1 = vals  # type: ignore[misc]
    if all(0.0 <= z <= 1.5 for z in (x0, y0, x1, y1)):
        x0, y0, x1, y1 = x0 * width, y0 * height, x1 * width, y1 * height
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    if x1 < 0 or y1 < 0 or x0 > width or y0 > height:
        return None
    x0, x1 = max(0.0, x0), min(float(width), x1)
    y0, y1 = max(0.0, y0), min(float(height), y1)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return None
    return (x0, y0, x1, y1)


def _parse_target(v: Any, width: int, height: int) -> GroundedTarget | None:
    if not isinstance(v, dict):
        return None
    point = None
    for key in ("wrist_point", "wrist_px", "point", "px", "center"):
        if key in v:
            point = _parse_xy(v.get(key), width, height)
            if point is not None:
                break
    bbox = None
    for key in ("bbox", "box", "wrist_bbox"):
        if key in v:
            bbox = _parse_bbox(v.get(key), width, height)
            if bbox is not None:
                break
    if point is None and bbox is None:
        return None
    conf = _num(v.get("confidence"))
    return GroundedTarget(
        label=str(v.get("label") or v.get("name") or ""),
        point=point,
        bbox=bbox,
        confidence=conf,
    )


def parse_grounding(
    data: Any, *, width: int = 256, height: int = 256
) -> GroundingResult:
    if not isinstance(data, dict):
        return GroundingResult(reason="invalid_grounding")
    target = _parse_target(
        data.get("target") or data.get("object") or data.get("held"),
        width,
        height,
    )
    receptacle = _parse_target(
        data.get("receptacle")
        or data.get("goal")
        or data.get("region")
        or data.get("container"),
        width,
        height,
    )
    return GroundingResult(
        subtask=str(data.get("subtask") or "unknown").strip().lower(),
        target=target,
        receptacle=receptacle,
        relation=str(data.get("relation") or "").strip().lower(),
        reason=str(data.get("reason") or "")[:300],
        raw=dict(data),
    )


def grounding_prompt(
    instruction: str,
    *,
    need: str = "auto",
    feedback: str = "",
) -> str:
    hint = _NEED_HINT.get(need, _NEED_HINT["auto"])
    extra = f"\n最近工具/执行反馈: {feedback}" if feedback else ""
    return (
        f"用户指令: {instruction}\n"
        f"{hint}\n"
        "请只输出 grounding JSON。"
        f"{extra}"
    )
