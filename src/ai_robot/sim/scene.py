"""任务场景构建（M2）：桌面 + 方块 + 目标箱 + 两路相机。

在 mujoco_menagerie 的 Panda scene.xml 基础上用 MjSpec 追加内容，
避免复制 36MB 模型文件，也方便后续用参数重置物体位置。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from .gpu_render import enable_nvidia_egl

enable_nvidia_egl()

import mujoco
import numpy as np

from .env import DEFAULT_SCENE
from .spec import ObjectSpec, ReceptacleSpec, SceneSpec

# 桌面参数
TABLE_POS = (0.57, 0.0, 0.20)
TABLE_SIZE = (0.32, 0.45, 0.02)  # 半尺寸
TABLE_TOP_Z = TABLE_POS[2] + TABLE_SIZE[2]  # 0.22

# 方块
CUBE_HALF = 0.02
CUBE_START_XY = (0.50, 0.0)

# 目标箱（开口盒子）
BIN_CENTER_XY = (0.50, 0.22)
BIN_HALF = 0.08       # 外半宽
BIN_WALL = 0.008      # 壁厚
BIN_HEIGHT = 0.05     # 壁高

DEFAULT_BLOCK = "red_block"
DEFAULT_BIN = "blue_bin"

# 多物体场景配置：3 个彩色方块 + 2 个目标箱。
# red_block 继续使用旧 body 名 "cube"，保持兼容。
BLOCK_SPECS = {
    "red_block": {
        "body": "cube",
        "xy": CUBE_START_XY,
        "rgba": (0.85, 0.15, 0.15, 1.0),
        "label": "红方块",
    },
    "green_block": {
        "body": "cube_green",
        "xy": (0.36, 0.0),
        "rgba": (0.15, 0.68, 0.25, 1.0),
        "label": "绿方块",
    },
    "blue_block": {
        "body": "cube_blue",
        "xy": (0.64, 0.0),
        "rgba": (0.15, 0.35, 0.85, 1.0),
        "label": "蓝方块",
    },
}

BIN_SPECS = {
    "blue_bin": {
        "xy": BIN_CENTER_XY,
        "rgba": (0.15, 0.35, 0.75, 1.0),
        "label": "蓝箱",
    },
    "green_bin": {
        "xy": (0.50, -0.22),
        "rgba": (0.15, 0.62, 0.28, 1.0),
        "label": "绿箱",
    },
}

BLOCK_ALIASES = {
    "red_block": "red_block",
    "red": "red_block",
    "redblock": "red_block",
    "red cube": "red_block",
    "红方块": "red_block",
    "红色方块": "red_block",
    "红": "red_block",
    "红色": "red_block",
    "green_block": "green_block",
    "green": "green_block",
    "greenblock": "green_block",
    "green cube": "green_block",
    "绿方块": "green_block",
    "绿色方块": "green_block",
    "绿": "green_block",
    "绿色": "green_block",
    "blue_block": "blue_block",
    "blue": "blue_block",
    "blueblock": "blue_block",
    "blue cube": "blue_block",
    "蓝方块": "blue_block",
    "蓝色方块": "blue_block",
    "蓝": "blue_block",
    "蓝色": "blue_block",
}

BIN_ALIASES = {
    "blue_bin": "blue_bin",
    "blue": "blue_bin",
    "bluebin": "blue_bin",
    "蓝箱": "blue_bin",
    "蓝箱子": "blue_bin",
    "蓝色箱": "blue_bin",
    "蓝色箱子": "blue_bin",
    "蓝框": "blue_bin",
    "蓝方框": "blue_bin",
    "蓝色方框": "blue_bin",
    "蓝色框": "blue_bin",
    "蓝": "blue_bin",
    "蓝色": "blue_bin",
    "green_bin": "green_bin",
    "green": "green_bin",
    "greenbin": "green_bin",
    "绿箱": "green_bin",
    "绿箱子": "green_bin",
    "绿色箱": "green_bin",
    "绿色箱子": "green_bin",
    "绿框": "green_bin",
    "绿方框": "green_bin",
    "绿色方框": "green_bin",
    "绿色框": "green_bin",
    "绿": "green_bin",
    "绿色": "green_bin",
}


def resolve_block_name(value=None) -> str:
    if value is None or str(value).strip() == "":
        return DEFAULT_BLOCK
    key = str(value).strip().lower()
    if key in BLOCK_ALIASES:
        return BLOCK_ALIASES[key]
    raise ValueError(f"未知方块 {value!r}，可选: {', '.join(BLOCK_SPECS)}")


def resolve_bin_name(value=None) -> str:
    if value is None or str(value).strip() == "":
        return DEFAULT_BIN
    key = str(value).strip().lower()
    if key in BIN_ALIASES:
        return BIN_ALIASES[key]
    raise ValueError(f"未知箱子 {value!r}，可选: {', '.join(BIN_SPECS)}")


def block_body_name(value=None) -> str:
    return BLOCK_SPECS[resolve_block_name(value)]["body"]


def block_xy(value=None) -> tuple[float, float]:
    return BLOCK_SPECS[resolve_block_name(value)]["xy"]


def bin_center_xy(value=None) -> tuple[float, float]:
    return BIN_SPECS[resolve_bin_name(value)]["xy"]


# ---------------------------------------------------------------------------
# 场景规格：把上面的常量打包成后端无关的 SceneSpec，供 schema 校验与技能层使用。
# 默认值即原场景，不传 spec 时行为与引入 SceneSpec 之前完全一致。
# ---------------------------------------------------------------------------

# 工作空间安全范围（超出则限幅；原定义在 planner/schema.py，现归一到场景）
WORKSPACE = {
    "x": (0.28, 0.82),
    "y": (-0.42, 0.42),
    "z": (TABLE_TOP_Z + 0.008, 0.72),
}

# 释放高度相对箱沿的偏移（原 PLACE_Z = TABLE_TOP_Z + 0.09，箱沿 = +0.05）
PLACE_DZ = 0.04
# 抓取前悬停高度（与 pick_place.APPROACH_DZ 保持一致）
APPROACH_DZ_DEFAULT = 0.10


def _build_default_spec() -> SceneSpec:
    objects = {
        name: ObjectSpec(
            name=name,
            body=spec["body"],
            label=spec.get("label", ""),
            grasp_dz=CUBE_HALF,  # 抓取时 TCP 在方块中心高度
            size=CUBE_HALF * 2,
        )
        for name, spec in BLOCK_SPECS.items()
    }
    receptacles = {
        name: ReceptacleSpec(
            name=name,
            label=spec.get("label", ""),
            center=tuple(spec["xy"]),  # type: ignore[arg-type]
            top_z=TABLE_TOP_Z + BIN_HEIGHT,  # 箱沿
            inner=BIN_HALF - BIN_WALL,
            z_lo=TABLE_TOP_Z,
            z_hi=TABLE_TOP_Z + 0.12,
            place_dz=PLACE_DZ,
        )
        for name, spec in BIN_SPECS.items()
    }
    return SceneSpec(
        name="m2_tabletop",
        table_top_z=TABLE_TOP_Z,
        objects=objects,
        receptacles=receptacles,
        workspace=dict(WORKSPACE),
        default_object=DEFAULT_BLOCK,
        default_receptacle=DEFAULT_BIN,
        lift_dz=0.20,
        approach_dz=APPROACH_DZ_DEFAULT,
        object_aliases=dict(BLOCK_ALIASES),
        receptacle_aliases=dict(BIN_ALIASES),
    )


DEFAULT_SPEC: SceneSpec = _build_default_spec()



def look_at_quat(
    pos, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """计算让相机从 pos 看向 target 的四元数（wxyz）。

    MuJoCo 相机沿局部 -Z 看，+Y 为上，+X 为右。
    """
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    up = np.asarray(up, dtype=float)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up_cam = np.cross(right, forward)
    rot = np.column_stack([right, up_cam, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


def _add_table(spec: mujoco.MjSpec) -> None:
    g = spec.worldbody.add_geom()
    g.name = "table"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size[:] = TABLE_SIZE
    g.pos[:] = TABLE_POS
    g.rgba[:] = (0.55, 0.40, 0.28, 1.0)
    g.friction[:] = (1.0, 0.005, 0.0001)


def _add_cube(
    spec: mujoco.MjSpec,
    key: str,
    body_name: str,
    xy: tuple[float, float],
    rgba,
) -> None:
    body = spec.worldbody.add_body()
    body.name = body_name
    body.pos[:] = (xy[0], xy[1], TABLE_TOP_Z + CUBE_HALF)
    joint = body.add_freejoint()
    joint.name = f"{body_name}_free"

    g = body.add_geom()
    g.name = f"{body_name}_geom"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size[:] = (CUBE_HALF, CUBE_HALF, CUBE_HALF)
    g.rgba[:] = rgba
    g.mass = 0.05


def _add_bin(
    spec: mujoco.MjSpec,
    name: str,
    xy: tuple[float, float],
    rgba,
) -> None:
    cx, cy = xy
    bottom_z = TABLE_TOP_Z + 0.005
    wall_z = TABLE_TOP_Z + BIN_HEIGHT / 2.0
    outer = BIN_HALF
    wall_offset = outer - BIN_WALL / 2.0
    color = rgba

    def box(part: str, pos, size) -> None:
        g = spec.worldbody.add_geom()
        g.name = f"{name}_{part}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = size
        g.pos[:] = pos
        g.rgba[:] = color

    # 底板
    box("bottom", (cx, cy, bottom_z), (outer, outer, 0.005))
    # 四面墙（高度 BIN_HEIGHT）
    box(
        "wall_y+",
        (cx, cy + wall_offset, wall_z),
        (outer, BIN_WALL / 2.0, BIN_HEIGHT / 2.0),
    )
    box(
        "wall_y-",
        (cx, cy - wall_offset, wall_z),
        (outer, BIN_WALL / 2.0, BIN_HEIGHT / 2.0),
    )
    box(
        "wall_x+",
        (cx + wall_offset, cy, wall_z),
        (BIN_WALL / 2.0, outer, BIN_HEIGHT / 2.0),
    )
    box(
        "wall_x-",
        (cx - wall_offset, cy, wall_z),
        (BIN_WALL / 2.0, outer, BIN_HEIGHT / 2.0),
    )


def _add_cameras(spec: mujoco.MjSpec) -> None:
    # 固定全局相机：略俯视，覆盖 Panda、桌面、方块、箱子
    front = spec.worldbody.add_camera()
    front.name = "front"
    front.pos[:] = (1.38, -0.95, 1.15)
    front.quat[:] = look_at_quat(front.pos, (0.45, 0.0, 0.36))
    front.fovy = 48.0

    # 腕部相机：装在 hand 上，沿手指方向看夹爪与目标
    hand = spec.body("hand")
    wrist = hand.add_camera()
    wrist.name = "wrist"
    wrist.pos[:] = (0.09, 0.0, 0.01)
    wrist.quat[:] = look_at_quat(wrist.pos, (0.0, 0.0, 0.095), up=(1.0, 0.0, 0.0))
    wrist.fovy = 60.0


def _add_tcp_site(spec: mujoco.MjSpec) -> None:
    """在夹爪两指之间定义末端工具点 tcp（用于 IK）。"""
    hand = spec.body("hand")
    site = hand.add_site()
    site.name = "tcp"
    site.pos[:] = (0.0, 0.0, 0.103)
    site.size[:] = (0.01, 0.01, 0.01)


def build_task_model(
    cube_xy: tuple[float, float] | None = None,
    base_scene: str | Path | None = None,
) -> mujoco.MjModel:
    """构建并编译任务场景模型。"""
    spec = mujoco.MjSpec.from_file(str(base_scene or DEFAULT_SCENE))
    # 提高离屏渲染缓冲上限，支持高清 Web 推流/录像（默认 640x480）
    spec.visual.global_.offwidth = max(
        int(spec.visual.global_.offwidth), 1920
    )
    spec.visual.global_.offheight = max(
        int(spec.visual.global_.offheight), 1080
    )
    _add_table(spec)
    for key, block in BLOCK_SPECS.items():
        xy = (
            cube_xy
            if key == "red_block" and cube_xy is not None
            else block["xy"]
        )
        _add_cube(spec, key, block["body"], xy, block["rgba"])
    for key, bin_spec in BIN_SPECS.items():
        _add_bin(spec, key, bin_spec["xy"], bin_spec["rgba"])
    _add_cameras(spec)
    _add_tcp_site(spec)
    return spec.compile()
