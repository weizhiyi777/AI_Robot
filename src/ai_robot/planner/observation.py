"""M3 流式观测：线程安全的最新观测槽 + 观测打包 / JPEG 编码。"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field

import mujoco
import numpy as np
from PIL import Image

from ..sim.scene import (
    BIN_HALF,
    BIN_HEIGHT,
    BIN_SPECS,
    BIN_WALL,
    BLOCK_SPECS,
    DEFAULT_SPEC,
    TABLE_TOP_Z,
)
from ..sim.spec import SceneSpec
from ..skills.ik import mat_to_quat


@dataclass
class Observation:
    seq: int
    time: float
    data: dict
    image_jpeg: bytes | None = None
    image_time: float | None = None
    # 最近的视觉帧序列（旧→新），每项为 (仿真时间, JPEG bytes)
    image_frames: list[tuple[float, bytes]] = field(default_factory=list)


class ObservationStream:
    """最新观测缓冲：生产者持续 publish，消费者永远读最新值（非阻塞）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Observation | None = None
        self._count = 0

    def publish(self, obs: Observation) -> None:
        with self._lock:
            self._latest = obs
            self._count += 1

    def latest(self) -> Observation | None:
        with self._lock:
            return self._latest

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


def encode_jpeg(frame_rgb: np.ndarray, quality: int = 70) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_observation(
    sim,
    ctrl,
    *,
    image_jpeg: bytes | None = None,
    spec: SceneSpec | None = None,
    success: bool | None = None,
    mode: str = "gt",
) -> dict:
    """把当前仿真状态打包成给 LLM 的结构化观测（真值）。

    spec=None：原 M2 格式（红绿蓝方块 + 两箱，逐字不变）。
    spec 非 None：按场景规格生成通用格式（objects.items /
    objects.receptacles / success），供 LIBERO 等新后端使用。

    mode="image"（P4 image 档）：只暴露符号接口（合法物体/容器
    名字清单）；位置、姿态、成功判定等特权信息一律不进观测，
    物体在哪需模型从图像判断（OpenVLA 类口径）。
    """
    if mode == "image":
        s = spec if spec is not None else DEFAULT_SPEC
        return {
            "available_objects": list(s.objects.keys()),
            "available_receptacles": list(s.receptacles.keys()),
        }
    if spec is not None:
        return _build_obs_spec(sim, ctrl, spec, success)
    model, data = sim.model, sim.data
    ee_pos, R = ctrl.tcp_pose()
    ee_quat = mat_to_quat(R)
    q = data.qpos[ctrl.arm_qpos_adr]
    qd = data.qvel[ctrl.arm_dof_adr]

    fids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in ("finger_joint1", "finger_joint2")
    ]
    fq = [
        float(data.qpos[model.jnt_qposadr[i]]) for i in fids if i >= 0
    ]
    gripper_open = float(np.mean(fq) / 0.04) if fq else 0.0

    blocks = {}
    for key, spec in BLOCK_SPECS.items():
        pos = sim.get_body_pos(spec["body"])
        blocks[key] = {
            "pos": [round(float(v), 4) for v in pos],
            "size": 0.04,
        }
    bins = {}
    for key, spec in BIN_SPECS.items():
        bx, by = spec["xy"]
        bins[key] = {
            "center": [
                round(bx, 4),
                round(by, 4),
                round(TABLE_TOP_Z + BIN_HEIGHT / 2.0, 4),
            ],
            "rim_z": round(TABLE_TOP_Z + BIN_HEIGHT, 4),
            "inner_half": round(BIN_HALF - BIN_WALL, 4),
        }
    return {
        "time": round(float(data.time), 3),
        "robot": {
            "ee_pos": [round(float(v), 4) for v in ee_pos],
            "ee_quat": [round(float(v), 4) for v in ee_quat],
            "gripper_open": round(gripper_open, 3),
            "joint_pos": [round(float(v), 4) for v in q],
            "joint_vel": [round(float(v), 3) for v in qd],
        },
        "objects": {
            "blocks": blocks,
            "bins": bins,
            # 兼容旧版字段：默认红方块 / 蓝箱
            "red_block": blocks["red_block"],
            "blue_bin": bins["blue_bin"],
        },
        "table_z": TABLE_TOP_Z,
    }


def _build_obs_spec(
    sim, ctrl, spec: SceneSpec, success: bool | None
) -> dict:
    """按场景规格打包观测（LIBERO 等后端；字段由 spec 驱动）。"""
    ee_pos, R = ctrl.tcp_pose()
    ee_quat = mat_to_quat(R)
    # 两个控制器的 gripper.value 都是 0..255（255=全开）
    grip = float(getattr(ctrl.gripper, "value", 0.0)) / 255.0
    items: dict[str, dict] = {}
    for name, o in spec.objects.items():
        pos = sim.get_body_pos(o.body or name)
        items[name] = {
            "pos": [round(float(v), 4) for v in pos],
            "size": round(float(o.size), 4),
            "grasp_offset": round(float(o.grasp_offset), 4),
        }
    receptacles: dict[str, dict] = {}
    for name, r in spec.receptacles.items():
        cx, cy = r.center
        receptacles[name] = {
            "center": [round(float(cx), 4), round(float(cy), 4)],
            "top_z": round(float(r.top_z), 4),
            "place_z": round(float(r.top_z + r.place_dz), 4),
            "inner": round(float(r.inner), 4),
            "graspable": bool(r.graspable),
        }
    try:
        joint_pos = [round(float(v), 4) for v in ctrl.arm_q()]
    except Exception:  # noqa: BLE001
        joint_pos = []
    return {
        "time": round(float(sim.data.time), 3),
        "robot": {
            "ee_pos": [round(float(v), 4) for v in ee_pos],
            "ee_quat": [round(float(v), 4) for v in ee_quat],
            "gripper_open": round(min(max(grip, 0.0), 1.0), 3),
            "joint_pos": joint_pos,
        },
        "objects": {"items": items, "receptacles": receptacles},
        # 后端官方判定：True=任务已成功；不适用（None）时不写该字段
        **({"success": bool(success)} if success is not None else {}),
        "table_z": round(float(spec.table_top_z), 4),
        "workspace": {
            k: [round(float(v[0]), 4), round(float(v[1]), 4)]
            for k, v in spec.workspace.items()
        },
    }
