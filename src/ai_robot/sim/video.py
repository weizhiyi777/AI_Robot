"""仿真过程录制：帧合成 + MP4 编码（OpenCV，无需 ffmpeg 可执行文件）。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def annotate(
    frame_rgb: np.ndarray,
    *,
    label: str | None = None,
    caption: str | None = None,
) -> np.ndarray:
    """在画面上角/下角叠加标签文字。"""
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    if label:
        box_w = 7 * len(label) + 12
        draw.rectangle([8, 8, 8 + box_w, 28], fill=(0, 0, 0))
        draw.text((14, 12), label, fill=(255, 255, 255))
    if caption:
        box_w = 7 * len(caption) + 16
        draw.rectangle([8, h - 28, 8 + box_w, h - 4], fill=(0, 0, 0))
        draw.text((14, h - 24), caption, fill=(255, 255, 255))
    return np.asarray(img)


def side_by_side(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    caption: str | None = None,
) -> np.ndarray:
    """左 front + 右 wrist 拼接，底部共享一行 caption。"""
    left = annotate(front_rgb, label="front")
    right = annotate(wrist_rgb, label="wrist")
    canvas = np.concatenate([left, right], axis=1)
    if caption:
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        h = img.size[1]
        box_w = 7 * len(caption) + 16
        draw.rectangle([8, h - 28, 8 + box_w, h - 4], fill=(0, 0, 0))
        draw.text((14, h - 24), caption, fill=(255, 255, 255))
        canvas = np.asarray(img)
    return canvas


class VideoRecorder:
    """按固定帧率把 RGB 帧写进 MP4（mp4v 编码，通用播放器可播）。"""

    def __init__(self, path: str | Path, *, fps: int = 30):
        self.path = Path(path)
        self.fps = int(fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: cv2.VideoWriter | None = None
        self.frames = 0

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._writer is None:
            h, w = frame_rgb.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.path), fourcc, self.fps, (w, h)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"无法打开视频编码器: {self.path}")
        self._writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
