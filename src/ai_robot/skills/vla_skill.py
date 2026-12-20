"""P5-1：VlaSkill —— OpenVLA-OFT 端到端执行（吃语言指令，直接 rollout）。

对齐官方 ``run_episode``（openvla-oft experiments/robot/libero）::

    1. num_steps_wait 步 dummy 动作让物体沉降
    2. 取 obs（agentview + wrist + proprio）-> 预测 8 步动作 chunk
    3. 逐个执行（gripper 二值化 + 符号翻转），队列空再查询
    4. 每步 check_success()，成功即停；到 max_steps 判失败

与手工技能（``PickPlaceSkill``）的关系：两者都只依赖 backend.step/obs/
check_success，可互换执行同一任务 —— 这是 ``--exec-mode {hand,vla,hybrid}``
三组对比的基础。
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable

import numpy as np

from ..vla.predictor import OpenVLAOFT, build_state, process_action

#: 官方 dummy 动作（gripper -1 = 张开，其余 0）
DUMMY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

#: 官方 TASK_MAX_STEPS（各 suite 最长 demo 步数）
MAX_STEPS_BY_SUITE = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


class VlaSkill:
    """端到端 VLA 执行器。"""

    def __init__(
        self,
        backend: Any,
        vla: OpenVLAOFT,
        *,
        num_steps_wait: int = 10,
        max_steps: int | None = None,
        cameras: tuple[str, ...] = ("front", "wrist"),
        log: Callable | None = None,
    ):
        self.backend = backend
        self.vla = vla
        self.num_steps_wait = int(num_steps_wait)
        self.max_steps = int(
            max_steps
            if max_steps is not None
            else MAX_STEPS_BY_SUITE.get(getattr(backend, "suite_name", ""), 280)
        )
        self.cameras = tuple(cameras)
        self.log = log or (lambda *a, **k: None)

    # ---- 图像 -------------------------------------------------------
    def _images(self) -> list[np.ndarray]:
        w = h = 256  # 训练数据原始分辨率（官方 LIBERO demo 256x256）
        return [self.backend.render(w, h, cam) for cam in self.cameras]

    # ---- 执行 -------------------------------------------------------
    def run(self, instruction: str) -> dict:
        """执行任务到成功/超步数，返回统计 dict。"""
        backend = self.backend
        t0 = time.perf_counter()

        # 1) 物体沉降（官方 num_steps_wait）
        for _ in range(self.num_steps_wait):
            backend.step(DUMMY_ACTION)

        queue: deque = deque()
        steps = 0
        requeries = 0
        success = False

        while steps < self.max_steps:
            if not queue:
                t_pred = time.perf_counter()
                images = self._images()
                state = build_state(backend.obs)
                actions = self.vla.predict(instruction, images, state)
                queue.extend(actions)
                requeries += 1
                if requeries == 1 or requeries % 10 == 0:
                    self.log(
                        f"[vla] query#{requeries} "
                        f"{time.perf_counter() - t_pred:.2f}s "
                        f"chunk={actions.shape}"
                    )

            action = process_action(queue.popleft())
            backend.step(action)
            steps += 1

            if backend.check_success():
                success = True
                break

        stats = {
            "success": success,
            "steps": steps,
            "requeries": requeries,
            "max_steps": self.max_steps,
            "sim_time": round(getattr(backend.data, "time", 0.0), 1),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        self.log(
            f"[vla] done success={success} steps={steps}/{self.max_steps} "
            f"requeries={requeries} wall={stats['wall_s']}s"
        )
        return stats
