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
    TABLE_TOP_Z,
)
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
    sim, ctrl, *, image_jpeg: bytes | None = None
) -> dict:
    """把当前仿真状态打包成给 LLM 的结构化观测（真值）。"""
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
