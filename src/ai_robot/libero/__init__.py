"""LIBERO 评测后端（P1）：把 LIBERO/robosuite 接到本项目的分层架构上。

- ``compat``   EGL 引导 / torch shim / suite 与 env 工厂
- ``bddl``     任务文件解析（语言指令、物体、目标、成功条件）
- ``backend``  ``LiberoBackend``：实现 SimBackend 约定（渲染/位姿/状态）
- ``controller`` ``LiberoController``：实现 L1 控制器约定（move_to_pose/夹爪…）
- ``scripted``  脚本化 runner：不接 LLM，验证 op -> 动作映射

用法::

    python -m ai_robot.libero.scripted --suite libero_spatial --task 0
"""

from .bddl import BddlTask
from .backend import LiberoBackend, build_spec
from .controller import LiberoController

__all__ = ["BddlTask", "LiberoBackend", "LiberoController", "build_spec"]
