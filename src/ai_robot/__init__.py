"""AI_Robot: 具身智能仿真 + 大模型控制实验项目。"""

__version__ = "0.1.0"

# 在首次 import mujoco 之前引导 NVIDIA EGL（若 assets/nvidia-gl 存在）；
# 否则保持系统默认的 Mesa/CPU 渲染。
from .sim.gpu_render import enable_nvidia_egl as _enable_nvidia_egl

_enable_nvidia_egl()
