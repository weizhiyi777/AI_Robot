"""动作分块执行器：在仿真线程里顺序执行 chunk，支持流式消费与抢占打断。

- 计划队列（deque）：允许预取的计划排队等待当前 chunk 执行完立即接续；
- 流式计划：模型还在生成时就可以消费已产出的 op；
- 抢占打断：新指令（preempt=True）会 cancel 当前动作并清空旧预取计划。
"""

from __future__ import annotations

import queue as _queue
import threading
from collections import deque

from ..skills.controller import Interrupted
from ..skills.ik import mat_to_quat, top_down_quat
from .schema import STREAM_END, Plan


class PlanExecutor:
    def __init__(
        self, ctrl, skill, *, log=print, on_op_start=None
    ):
        self.ctrl = ctrl
        self.skill = skill
        self.log = log
        self.on_op_start = on_op_start
        self._lock = threading.Lock()
        self._pending: deque[Plan] = deque()
        self._version = 0
        self._busy = False
        self._cancel = threading.Event()
        self.ctrl.cancel_event = self._cancel

    # ---- 由 L2 线程调用 -------------------------------------------
    def submit(
        self,
        plan: Plan,
        *,
        preempt: bool = True,
        clear_pending: bool = False,
    ) -> Plan:
        with self._lock:
            self._version += 1
            plan.version = self._version
            if clear_pending:
                self._pending.clear()
            self._pending.append(plan)
            should_preempt = bool(preempt and self._busy)
            if should_preempt:
                self._cancel.set()
        if should_preempt:
            self.log(
                f"[L1] 新计划 v{plan.version} 抢占当前动作 → 平滑衔接"
            )
        elif not clear_pending and len(self._pending) > 1:
            self.log(
                f"[L1] 计划 v{plan.version} 已入队预取"
                f"（队列 {len(self._pending)}）"
            )
        return plan

    def clear_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    def discard_pending(self, plan: Plan) -> None:
        with self._lock:
            try:
                self._pending.remove(plan)
            except ValueError:
                pass

    def request_cancel(self) -> None:
        self._cancel.set()

    @property
    def busy(self) -> bool:
        return self._busy

    def idle(self) -> bool:
        with self._lock:
            return not self._busy and not self._pending

    # ---- 由仿真线程调用 -------------------------------------------
    def claim(self) -> Plan | None:
        with self._lock:
            if not self._pending:
                return None
            plan = self._pending.popleft()
            self._busy = True
            self._cancel.clear()
            return plan

    def finish(self, plan: Plan, status: str) -> None:
        with self._lock:
            self._busy = False

    def _notify_op_start(
        self, plan: Plan, i: int, total: int, op: dict
    ) -> None:
        if self.on_op_start is None:
            return
        try:
            self.on_op_start(plan, i, total, op)
        except Exception:
            pass

    def _exec_op(self, i: int, total: int, op: dict) -> None:
        name = op["op"]
        detail = {k: v for k, v in op.items() if k != "op"}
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

    def execute(self, plan: Plan) -> str:
        """顺序执行 chunk（流式计划边生成边执行）。被抢占时抛 Interrupted。"""
        if plan.streaming:
            i = 0
            while True:
                if self._cancel.is_set():
                    raise Interrupted()
                try:
                    op = plan.next_op(timeout=0.02)
                except _queue.Empty:
                    # 等待模型生成下一个 op 时保持仿真运行（不改变控制目标）
                    self.ctrl.tick(1)
                    continue
                if op is STREAM_END:
                    if plan.error is not None:
                        raise plan.error
                    break
                total = max(len(plan.ops), i + 1)
                self._notify_op_start(plan, i, total, op)
                self._exec_op(i, total, op)
                i += 1
            return "done"

        total = len(plan.ops)
        for i, op in enumerate(plan.ops):
            if self._cancel.is_set():
                raise Interrupted()
            self._notify_op_start(plan, i, total, op)
            self._exec_op(i, total, op)
        return "done"
