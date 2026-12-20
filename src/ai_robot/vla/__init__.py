"""P5-1：VLA 执行器（OpenVLA-OFT 端到端动作预测）。"""

from .predictor import OpenVLAOFT, prepare_policy_image

__all__ = ["OpenVLAOFT", "prepare_policy_image"]
