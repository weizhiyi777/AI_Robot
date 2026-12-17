"""动作分块执行器：在仿真线程里顺序执行 chunk，支持抢占打断（平滑衔接）。"""

from __future__ import annotations

import threading

from ..skills.controller import Interrupted
from ..skills.ik import mat_to_quat, top_down_quat
from .schema import Plan


class PlanExecutor:
    def __init__(self, ctrl, skill, *, log=print):
        self.ctrl = ctrl
        self.skill = skill
        self.log = log
        self._lock = threading.Lock()
        self._pending: Plan | None = None
        self._version = 0
        self._busy = False
        self._cancel = threading.Event()
        self.ctrl.cancel_event = self._cancel

    # ---- 由 L2 线程调用 -------------------------------------------
    def submit(self, plan: Plan) -> Plan:
        with self._lock:
            self._version += 1
            plan.version = self._version
            self._pending = plan
            preempt = self._busy
            if preempt:
                self._cancel.set()
        if preempt:
            self.log(
                f"[L1] 新计划 v{plan.version} 抢占当前动作 → 平滑衔接"
            )
        return plan

    def request_cancel(self) -> None:
        self._cancel.set()

    @property
    def busy(self) -> bool:
        return self._busy

    def idle(self) -> bool:
        with self._lock:
            return not self._busy and self._pending is None

    # ---- 由仿真线程调用 -------------------------------------------
    def claim(self) -> Plan | None:
        with self._lock:
            if self._pending is None:
                return None
            plan = self._pending
            self._pending = None
            self._busy = True
            self._cancel.clear()
            return plan

    def finish(self, plan: Plan, status: str) -> None:
        with self._lock:
            self._busy = False

    def execute(self, plan: Plan) -> str:
        """顺序执行 chunk。被抢占时抛出 Interrupted。"""
        total = len(plan.ops)
        for i, op in enumerate(plan.ops):
            if self._cancel.is_set():
                raise Interrupted()
            name = op["op"]
            detail = {
                k: v for k, v in op.items() if k != "op"
            }
            self.log(
                f"[L1] ({i + 1}/{total}) {name}"
                + (f" {detail}" if detail else "")
            )

            if name == "move_to":
                quat = op.get("quat", "top_down")
                if quat == "top_down":
                    quat = top_down_quat()
                elif quat == "keep":
                    _, R = self.ctrl.tcp_pose()
                    quat = mat_to_quat(R)
                ok = self.ctrl.move_to_pose(
                    op["pos"], quat, gripper=op.get("gripper")
                )
                if not ok:
                    self.log(
                        f"[L1] 警告: move_to 未在超时内精确到达 {op['pos']}"
                        "（可能接触物体/限位），继续后续动作"
                    )
            elif name == "set_gripper":
                if not self.ctrl.set_gripper(op["open"]):
                    raise RuntimeError("set_gripper 超时")
            elif name == "wait":
                self.ctrl.wait(op["seconds"])
            elif name == "pick":
                if not self.skill.pick():
                    raise RuntimeError("pick 失败")
            elif name == "place":
                if not self.skill.place():
                    raise RuntimeError("place 失败")
            elif name == "pick_and_place":
                if not self.skill.pick_and_place():
                    raise RuntimeError("pick_and_place 失败")
            elif name == "home":
                if not self.ctrl.go_home():
                    raise RuntimeError("home 超时")
            elif name == "flip":
                if not self.skill.flip():
                    raise RuntimeError("flip 失败")
            else:
                raise RuntimeError(f"未知 op: {name}")
        return "done"
