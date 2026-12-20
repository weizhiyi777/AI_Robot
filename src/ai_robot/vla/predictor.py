"""P5-1：OpenVLA-OFT 推理封装（int8/int4 + L1 action head + proprio projector）。

对齐官方 ``experiments/robot/`` 管线（moojink/openvla-oft）：

- prompt 模板 ``In: What action should the robot take to {指令}?\\nOut:``
- 图像预处理：旋转 180°（对齐训练）→ JPEG roundtrip → Lanczos resize 224
  → 中心裁 0.9 → resize 224（训练带 random crop 增强，eval 必须 center crop）
- proprio 8 维 = eef_pos(3) + quat2axisangle(eef_quat)(3) + gripper_qpos(2)，
  按 ``BOUNDS_Q99`` 归一化
- 双图输入（agentview + wrist），pixel_values 在序列维拼接
- 输出 (8, 7) 动作 chunk：dpos(3) + drpy(3) + gripper(1)，已反归一化到数据集范围

模型目录默认 ``/hy-tmp/models/oft-object``（可用环境变量 ``OPENVLA_MODEL_DIR``
覆盖）；``action_head--*.pt`` / ``proprio_projector--*.pt`` 需与模型同目录。
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_MODEL_DIR = os.environ.get(
    "OPENVLA_MODEL_DIR", "/hy-tmp/models/oft-object"
)
PROMPT_TMPL = "In: What action should the robot take to {label}?\nOut:"
POLICY_IMAGE_SIZE = 224  # OPENVLA_IMAGE_SIZE


# ---------------------------------------------------------------------------
# 图像预处理（对齐官方 resize_image_for_policy + center_crop_image）
# ---------------------------------------------------------------------------


def prepare_policy_image(img: np.ndarray) -> Image.Image:
    """uint8 (H,W,3) -> 模型输入 PIL 图（224x224）。

    官方管线（RLDS builder / eval）：
    1. ``img[::-1, ::-1]`` 旋转 180°（对齐训练预处理）
    2. JPEG 编解码 roundtrip（训练数据经 tf.image.encode_jpeg，quality=95）
    3. Lanczos resize 到 224（官方 tf.image.resize lanczos3，PIL LANCZOS 等价）
    4. 中心裁 0.9 再 resize 回 224（训练带 random crop 增强）
    """
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"期望 (H,W,3) uint8 图像，得到 {img.shape}")
    img = img[::-1, ::-1]  # IMPORTANT: rotate 180 degrees（官方注释原文）

    pil = Image.fromarray(np.ascontiguousarray(img)).convert("RGB")

    # JPEG roundtrip（对齐 tf.image.encode_jpeg quality=95 默认值）
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    pil = Image.open(buf).convert("RGB")

    size = POLICY_IMAGE_SIZE
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.LANCZOS)

    # center crop 0.9 → resize 回原尺寸（tf crop_and_resize 等价）
    w, h = pil.size
    cw, ch = max(1, int(w * 0.9)), max(1, int(h * 0.9))
    left, top = (w - cw) // 2, (h - ch) // 2
    pil = pil.crop((left, top, left + cw, top + ch))
    pil = pil.resize((size, size), Image.LANCZOS)
    return pil


def build_state(obs: dict) -> np.ndarray:
    """proprio 8 维：eef_pos + axis-angle(eef_quat) + gripper_qpos（官方口径）。"""
    from robosuite.utils.transform_utils import quat2axisangle

    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    axis = np.asarray(
        quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)),
        dtype=np.float32,
    )
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)
    return np.concatenate([pos, axis, grip])


def normalize_proprio(proprio: np.ndarray, stats: dict) -> np.ndarray:
    """BOUNDS_Q99 归一化（prismatic constants 的默认口径）。"""
    mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
    hi, lo = np.asarray(stats["q99"]), np.asarray(stats["q01"])
    out = np.where(
        mask, 2 * (proprio - lo) / (hi - lo + 1e-8) - 1, proprio
    )
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 推理器
# ---------------------------------------------------------------------------


def _load_sd(path: Path) -> dict:
    """加载组件 checkpoint（剥 DDP ``module.`` 前缀）。

    ``weights_only=False``：官方 action_head/proprio_projector .pt 内含
    numpy 对象，numpy 1.x 的模块路径不在 torch 默认白名单（numpy 2.x 才在），
    checkpoint 来自 ModelScope 官方搬运，可信任。
    """
    import torch

    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return {
        k[7:] if k.startswith("module.") else k: v for k, v in sd.items()
    }


class OpenVLAOFT:
    """OpenVLA-OFT 动作预测器（懒加载，进程内共享一份）。"""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        quant: str = "8bit",
        device: str = "cuda",
        num_images: int = 2,
    ):
        import torch
        from transformers import (
            AutoModelForVision2Seq,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        self.quant = quant
        self.device = device
        self.num_images = num_images
        self._torch = torch

        if quant == "8bit":
            bnb = BitsAndBytesConfig(load_in_8bit=True)
        elif quant == "4bit":
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            raise ValueError(f"quant 必须是 8bit/4bit，得到 {quant!r}")

        t0 = time.perf_counter()
        self.model = AutoModelForVision2Seq.from_pretrained(
            str(self.model_dir),
            quantization_config=bnb,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if device.startswith("cuda") else None,
        )
        self.model.eval()
        # 动作反归一化统计（dataset_statistics.json，如 libero_object_no_noops）
        stats_path = self.model_dir / "dataset_statistics.json"
        self.model.norm_stats = json.loads(stats_path.read_text())
        self.unnorm_key = next(iter(self.model.norm_stats))
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir), trust_remote_code=True
        )

        # L1 回归 head + proprio projector（OFT 连续动作头，权重独立 .pt）
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector

        llm_dim = self.model.llm_dim
        head_path = self._find_ckpt("action_head")
        prop_path = self._find_ckpt("proprio_projector")

        self.action_head = L1RegressionActionHead(
            input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7
        )
        self.action_head.load_state_dict(_load_sd(head_path))
        self.action_head = (
            self.action_head.to(torch.bfloat16).to(device).eval()
        )

        self.proprio_projector = ProprioProjector(
            llm_dim=llm_dim, proprio_dim=8
        )
        self.proprio_projector.load_state_dict(_load_sd(prop_path))
        self.proprio_projector = (
            self.proprio_projector.to(torch.bfloat16).to(device).eval()
        )

        # 双图（agentview + wrist）：vision backbone 需知输入图数
        self.model.vision_backbone.set_num_images_in_input(num_images)

        self._load_s = round(time.perf_counter() - t0, 1)
        self._n_predict = 0

    def _find_ckpt(self, component: str) -> Path:
        hits = sorted(self.model_dir.glob(f"{component}--*.pt"))
        if not hits:
            raise FileNotFoundError(
                f"{self.model_dir} 下没有 {component}--*.checkpoint.pt"
            )
        return hits[0]

    # ---- 推理 -------------------------------------------------------
    def predict(
        self,
        instruction: str,
        images: list[np.ndarray],
        state: np.ndarray,
    ) -> np.ndarray:
        """指令 + 图像列表 + proprio -> (8, 7) 动作 chunk（数据集原始范围）。"""
        torch = self._torch
        prompt = PROMPT_TMPL.format(label=str(instruction).lower())

        pil_images = [prepare_policy_image(im) for im in images]
        inputs = self.processor(prompt, pil_images[0])
        # 后续图在序列维拼接（官方 torch.cat(..., dim=1)）
        for pil in pil_images[1:]:
            extra = self.processor(prompt, pil)
            inputs["pixel_values"] = self._torch.cat(
                [inputs["pixel_values"], extra["pixel_values"]], dim=1
            )

        inputs = {
            k: (
                v.to(self.device, dtype=torch.bfloat16)
                if k == "pixel_values" and torch.is_tensor(v)
                else v.to(self.device)
                if torch.is_tensor(v)
                else v
            )
            for k, v in inputs.items()
        }

        norm_stats = self.model.norm_stats[self.unnorm_key]["proprio"]
        proprio = normalize_proprio(np.asarray(state, dtype=np.float32), norm_stats)
        proprio_t = torch.from_numpy(proprio).unsqueeze(0).to(
            self.device, dtype=torch.bfloat16
        )

        with torch.inference_mode():
            action, _ = self.model.predict_action(
                **inputs,
                unnorm_key=self.unnorm_key,
                do_sample=False,
                proprio=proprio_t,
                proprio_projector=self.proprio_projector,
                action_head=self.action_head,
                use_film=False,
            )
        self._n_predict += 1
        return np.asarray(action, dtype=np.float32)


def process_action(action: np.ndarray) -> np.ndarray:
    """官方 gripper 后处理：[0,1] -> sign -> 翻转（环境 -1=开 / +1=闭）。"""
    a = np.asarray(action, dtype=np.float64).copy()
    a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)
    a[..., -1] *= -1.0
    return a.astype(np.float32)
