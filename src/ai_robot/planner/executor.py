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

    def reset(self) -> None:
        """场景重置时清空队列、忙碌标志与取消信号。"""
        with self._lock:
            self._pending.clear()
            self._busy = False
            self._cancel.clear()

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

    def _exec_op(
        self,
        plan: Plan,
        i: int,
        total: int,
        op: dict,
        next_op: dict | None = None,
    ) -> None:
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
            blend = {}
            next_name = (next_op or {}).get("op")
            # 连续 move_to 路点（或紧接抓取类技能）时做拐角混合，
            # 不在中间路点完全停稳。
            if next_name in {
                "move_to",
                "pick",
                "place",
                "pick_and_place",
                "flip",
            }:
                blend = {"blend_tol": 0.018, "blend_rot_tol": 0.05}
            ok = self.ctrl.move_to_pose(
                op["pos"], quat, gripper=op.get("gripper"), **blend
            )
            if not ok:
                self.log(
                    f"[L1] 警告: move_to 未在超时内精确到达 {op['pos']}"
                    "（可能接触物体/限位），继续后续动作"
                )
        elif name == "set_gripper":
            openness = float(op["open"])
            next_name = (next_op or {}).get("op")
            if openness >= 0.8 and next_name == "wait":
                # 张开夹爪与后面的 wait 重叠：由 wait 提供释放时间，
                # 不再先等夹爪完全张开再额外等待。
                self.ctrl.set_gripper(openness, wait=False)
            elif openness >= 0.8 and next_name == "move_to":
                # 松开后马上要抬升/移动：先张开并短暂停留，随后边张开边移动。
                self.ctrl.set_gripper(openness, wait=False)
                self.ctrl.wait(0.20)
            elif not self.ctrl.set_gripper(openness):
                raise RuntimeError("set_gripper 超时")
        elif name == "wait":
            seconds = float(op["seconds"])
            prev_name = (
                plan.ops[i - 1].get("op") if i > 0 else None
            )
            prev_open = (
                float(plan.ops[i - 1].get("open", 0.0))
                if i > 0 and prev_name == "set_gripper"
                else 0.0
            )
            if prev_open >= 0.8:
                # 若上一 op 只是异步启动了夹爪张开，则这段 wait
                # 只需覆盖释放所需时间（夹爪继续后台张开）。
                seconds = min(seconds, 0.30)
            self.ctrl.wait(seconds)
        elif name == "pick":
            # object 缺省时传 None，由技能层按 spec.default_object 解析
            if not self.skill.pick(block=op.get("object")):
                raise RuntimeError(self._skill_fail("pick"))
        elif name == "place":
            if not self.skill.place(bin=op.get("bin")):
                raise RuntimeError(self._skill_fail("place"))
        elif name == "pick_and_place":
            if not self.skill.pick_and_place(
                block=op.get("object"),
                bin=op.get("bin"),
            ):
                raise RuntimeError(self._skill_fail("pick_and_place"))
        elif name == "home":
            if not self.ctrl.go_home():
                raise RuntimeError("home 超时")
        elif name == "flip":
            if not self.skill.flip(block=op.get("object")):
                raise RuntimeError("flip 失败")
        else:
            raise RuntimeError(f"未知 op: {name}")

    def _skill_fail(self, op: str) -> str:
        """技能失败信息：带最后阶段与原因，供模型定位（不再笼统）。"""
        s = self.skill
        stage = getattr(s, "last_stage", "") or ""
        err = getattr(s, "last_error", "") or ""
        msg = f"{op} 失败"
        if stage and stage != "idle":
            msg += f"（最后阶段={stage}）"
        if err:
            msg += f"：{err}"
        return msg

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
                next_op = (
                    plan.ops[i + 1] if i + 1 < len(plan.ops) else None
                )
                self._notify_op_start(plan, i, total, op)
                self._exec_op(plan, i, total, op, next_op)
                i += 1
            return "done"

        total = len(plan.ops)
        for i, op in enumerate(plan.ops):
            if self._cancel.is_set():
                raise Interrupted()
            next_op = (
                plan.ops[i + 1] if i + 1 < len(plan.ops) else None
            )
            self._notify_op_start(plan, i, total, op)
            self._exec_op(plan, i, total, op, next_op)
        return "done"
