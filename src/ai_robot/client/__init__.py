"""本地渲染客户端（client/server 分离模式）。

云端运行仿真并推送 ``/ws/render`` 场景状态，本地用同一份 MuJoCo 模型
重建画面（只做运动学 forward，不做物理步进），再通过本机 HTTP 页面显示。
页面上的指令和停止请求另走云端 ``/ws`` 控制通道。
入口：``python -m ai_robot.client``。
"""

__all__ = ["CAMERAS"]

from .renderer import CAMERAS
