"""场景规格（SceneSpec）：物体 / 容器 / 工作空间的后端无关描述。

原场景（M2 红绿蓝方块 + 两个箱子）与 LIBERO 等新后端都用它回答三个问题：
有哪些可抓物体、有哪些可放置目标、桌面高度与工作空间边界。消费方：

- ``planner/schema.validate_op()``  —— 名称解析与坐标限幅（安全护栏）
- ``skills/pick_place.PickPlaceSkill`` —— 计算抓取 / 抬升 / 释放高度
- L2 决策层 —— 生成场景简报（有哪些物体、可以放哪）

设计原则：**默认值即原场景**。不传 spec 时，所有行为与引入本模块之前完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field


def _norm(value: str) -> str:
    """归一化名称：小写并去掉空格 / 下划线 / 连字符。"""
    return (
        str(value).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    )


@dataclass(frozen=True)
class ObjectSpec:
    """一个可抓取物体。"""

    name: str  # 规范名（如 red_block / akita_black_bowl_1）
    body: str = ""  # 仿真中的 body 名（LIBERO 为 <name>_main）
    label: str = ""  # 中文/展示名
    grasp_dz: float = 0.02  # 抓取时 TCP 相对桌面的高度偏移
    grasp_offset: float = 0.0  # 捏取偏移：沿手指分离轴的水平偏移（宽物体用）
    size: float = 0.04  # 特征尺寸（用于"已夹持"等粗判）
    # 绝对抓取高度（地面等无桌面场景按物体实际高度设定）；
    # None = 走 table_top_z + grasp_dz（桌面路径不变）
    grasp_z: float | None = None


@dataclass(frozen=True)
class ReceptacleSpec:
    """一个可放置目标（箱子 / 盘子 / 抽屉 / 桌面…）。"""

    name: str
    body: str = ""
    label: str = ""
    center: tuple[float, float] = (0.0, 0.0)  # 水平中心（world 系）
    top_z: float = 0.0  # 上表面高度
    inner: float = 0.07  # 水平"在内"判定半宽
    z_lo: float = 0.0  # 成功判定 z 下界
    z_hi: float = 0.0  # 成功判定 z 上界
    place_dz: float = 0.04  # 释放时 TCP 相对 top_z 的高度偏移
    graspable: bool = False  # 该目标本身是否也是可抓物体（如盘子）


@dataclass(frozen=True)
class SceneSpec:
    """一个场景的完整描述。"""

    name: str
    table_top_z: float
    objects: dict[str, ObjectSpec] = field(default_factory=dict)
    receptacles: dict[str, ReceptacleSpec] = field(default_factory=dict)
    workspace: dict[str, tuple[float, float]] = field(default_factory=dict)
    default_object: str = ""
    default_receptacle: str = ""
    lift_dz: float = 0.20  # 搬运高度相对桌面
    approach_dz: float = 0.10  # 抓取前在物体上方的高度
    ground: bool = False  # 地面等无桌面场景（抓取/释放高度需额外补偿）
    object_aliases: dict[str, str] = field(default_factory=dict)
    receptacle_aliases: dict[str, str] = field(default_factory=dict)

    # ---- 名称解析 -------------------------------------------------
    @staticmethod
    def _resolve(
        value: str | None,
        default: str,
        items: dict[str, object],
        aliases: dict[str, str],
        kind: str,
    ) -> str:
        if value is None or str(value).strip() == "":
            if not default:
                raise ValueError(f"未指定{kind}，可选: {', '.join(items)}")
            return default
        key = _norm(value)
        if not key:
            return default
        if key in aliases:
            return aliases[key]
        for name in items:
            if _norm(name) == key:
                return name
        # 模糊：双向包含（"bowl" 命中 akita_black_bowl_1）
        hits = [n for n in items if key in _norm(n) or _norm(n) in key]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(
                f"{kind} {value!r} 有歧义: {', '.join(hits)}"
            )
        raise ValueError(f"未知{kind} {value!r}，可选: {', '.join(items)}")

    def resolve_object(self, value: str | None = None) -> str:
        return self._resolve(
            value, self.default_object, self.objects, self.object_aliases, "物体"
        )

    def resolve_receptacle(self, value: str | None = None) -> str:
        return self._resolve(
            value,
            self.default_receptacle,
            self.receptacles,
            self.receptacle_aliases,
            "目标",
        )

    # ---- 查询 -----------------------------------------------------
    def object_spec(self, value: str | None = None) -> ObjectSpec:
        return self.objects[self.resolve_object(value)]

    def receptacle_spec(self, value: str | None = None) -> ReceptacleSpec:
        return self.receptacles[self.resolve_receptacle(value)]

    def object_body(self, value: str | None = None) -> str:
        spec = self.object_spec(value)
        return spec.body or spec.name

    def receptacle_center(self, value: str | None = None) -> tuple[float, float]:
        return tuple(self.receptacle_spec(value).center)  # type: ignore[return-value]

    # ---- 高度（技能层用） ----------------------------------------
    def grasp_z(self, value: str | None = None) -> float:
        """抓取时 TCP 的目标高度。"""
        o = self.object_spec(value)
        if o.grasp_z is not None:
            return float(o.grasp_z)
        return self.table_top_z + o.grasp_dz

    def approach_z(self, value: str | None = None) -> float:
        """抓取前的悬停高度。"""
        return self.grasp_z(value) + self.approach_dz

    def lift_z(self) -> float:
        """搬运高度。"""
        return self.table_top_z + self.lift_dz

    def place_z(self, value: str | None = None) -> float:
        """释放时 TCP 的目标高度（相对目标上表面）。"""
        spec = self.receptacle_spec(value)
        return spec.top_z + spec.place_dz

    def object_in_receptacle(self, object_pos, value: str | None = None) -> bool:
        """判断物体当前位置是否落在该目标内/上（水平 + 高度区间）。"""
        spec = self.receptacle_spec(value)
        x, y, z = (float(v) for v in object_pos)
        cx, cy = spec.center
        return bool(
            abs(x - cx) < spec.inner
            and abs(y - cy) < spec.inner
            and spec.z_lo < z < spec.z_hi
        )
