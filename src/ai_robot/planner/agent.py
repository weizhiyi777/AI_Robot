"""M3 L2 决策 Agent：DeepSeek 多轮闭环规划 + 流式观测 + 可打断。

工作方式：
    L3 指令 -> L2 决策线程（每次输出一小段 chunk）-> L1/L0 执行
    若 chunk 的 status="in_progress"，执行完后自动带上新观测 + 历史继续规划下一轮；
    status="done" 时整个任务完成。新用户指令可随时抢占当前动作并重置任务上下文。

用法:
    # 单条自然语言指令（DeepSeek 多轮闭环规划）
    python -m ai_robot.planner.agent --cmd "把方块放进箱子"

    # 交互模式：运行中在 stdin 输入新指令即可打断重规划
    python -m ai_robot.planner.agent --cmd "把方块放进箱子" --interactive

    # 不调 API，规则 mock（离线测试）
    python -m ai_robot.planner.agent --cmd "抓方块" --mock

    # 录制视频 + 定时打断演示（t=1.5s 时用"回原点"打断）
    python -m ai_robot.planner.agent --cmd "把方块放进箱子" \
        --interrupt-cmd "回原点" --interrupt-after 1.5 \
        --video artifacts/m3_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque

import numpy as np

from ..sim.env import PandaSim
from ..sim.scene import (
    BIN_CENTER_XY,
    BIN_HALF,
    BIN_WALL,
    TABLE_TOP_Z,
    build_task_model,
)
from ..skills.controller import Interrupted, SkillController
from ..skills.pick_place import PickPlaceSkill, cube_in_bin
from .deepseek import (
    DeepSeekClient,
    DeepSeekError,
    DeepSeekPlanner,
    PlanningCancelled,
)
from .executor import PlanExecutor
from .mock import mock_plan
from .observation import (
    Observation,
    ObservationStream,
    build_observation,
    encode_jpeg,
)
from .schema import Plan


class PlannerAgent:
    def __init__(
        self,
        *,
        use_llm: bool = True,
        vision: bool = False,
        obs_hz: float = 10.0,
        vision_hz: float = 3.0,
        vision_frames: int = 2,
        max_rounds: int = 10,
        video_path=None,
        video_fps: int = 20,
        video_view: str = "both",
        reasoning_effort: str | None = None,
        log=print,
        event_cb=None,
        stream_cb=None,
        stream_hz: float = 4.0,
        stream_size: tuple[int, int] = (1280, 960),
        state_cb=None,
        state_hz: float = 30.0,
    ):
        self.log = log
        self.event_cb = event_cb
        self.stream_cb = stream_cb
        self.stream_hz = max(0.5, float(stream_hz))
        self.state_cb = state_cb
        self.state_hz = max(1.0, float(state_hz))
        self.stream_size = (
            int(stream_size[0]),
            int(stream_size[1]),
        )
        self.vision = vision
        self.obs_hz = max(1.0, float(obs_hz))
        self.vision_hz = max(0.1, float(vision_hz))
        self.vision_frames = max(1, int(vision_frames))
        self.max_rounds = max(1, int(max_rounds))

        self.model = build_task_model()
        self.sim = PandaSim(model=self.model)
        self.ctrl = SkillController(self.sim)
        self.skill = PickPlaceSkill(
            self.ctrl, on_event=self._on_skill_event
        )
        self.executor = PlanExecutor(
            self.ctrl,
            self.skill,
            log=log,
            on_op_start=self._on_op_start,
        )
        self.stream = ObservationStream()

        # 观测 / 图像 / 视频节流状态
        self._obs_seq = 0
        self._next_obs_t = 0.0
        self._next_img_t = 0.0
        self._last_jpeg: bytes | None = None
        self._last_img_time: float = 0.0
        self._vision_frames_buf: deque[tuple[float, bytes]] = deque(
            maxlen=self.vision_frames
        )
        self._phase = "start"
        self._current_instruction = ""
        self._current_round = 0
        self._next_stream_t = 0.0
        self._next_state_t = 0.0
        self._vision_captures = 0
        self._stream_frames = 0
        self.ctrl.on_tick = self._on_tick

        # 交互台指标
        self._metrics_lock = threading.Lock()
        self._metrics = {
            "decision_latency_ms": None,
            "first_action_latency_ms": None,
            "round_gap_ms": None,
            "interrupt_response_ms": None,
            "tokens_total": 0,
            "plans": 0,
        }
        self._submit_wall: dict[int, float] = {}
        self._interrupt_started_wall: float | None = None
        self._last_plan_end_wall: float | None = None
        self._last_plan_end_round = 0
        self._last_plan_end_instr = 0
        self._last_plan_summary: dict | None = None
        self._current_op: dict | None = None

        # 可选视频录制
        self._video = None
        self._video_fps = int(video_fps)
        self._video_view = video_view
        self._next_video_t = 0.0
        if video_path is not None:
            from ..sim.video import VideoRecorder

            self._video = VideoRecorder(video_path, fps=video_fps)
            self.sim.set_shadows(False)  # 软件渲染下关阴影提速

        # 决策层（LLM 或 mock）
        self.planner: DeepSeekPlanner | None = None
        if use_llm:
            try:
                client = DeepSeekClient(reasoning_effort=reasoning_effort)
                self.planner = DeepSeekPlanner(client=client)
                r = client.reasoning_effort or "default"
                self.log(
                    f"[L2] 决策层: DeepSeek ({self.planner.client.model})"
                    + (
                        f" + front 图像({self.vision_hz:g}Hz×"
                        f"{self.vision_frames}帧)"
                        if vision
                        else ""
                    )
                    + f" | 推理={r}"
                )
            except DeepSeekError as e:
                self.log(f"[L2] 无法初始化 DeepSeek ({e})，回退到规则 mock")
        if self.planner is None:
            self.log("[L2] 决策层: mock（规则）")

        # 线程与工作项
        self._instruction_queue: queue.Queue[dict | None] = queue.Queue()
        self._instruction_id = 0
        self._initial_id = 0
        self._latest_user_id = 0
        self._has_received_instruction = False
        self._errored = False
        self._planner_busy = False
        self._scheduled_interrupt: tuple[float, str] | None = None
        self._stop = threading.Event()
        self._planner_thread = threading.Thread(
            target=self._planner_loop, daemon=True
        )

        # 待处理工作计数（用户指令 / 续规划轮次）
        self._work_lock = threading.Lock()
        self._pending_work = 0

        # 当前任务上下文（原始指令、起点、执行历史）
        self._task_lock = threading.Lock()
        self._task_id = 0
        self._task_instruction = ""
        self._task_initial_cube: list[float] | None = None
        self._task_history: list[dict] = []
        self._task_complete = True
        # 多轮/预取状态：round -> planning/executing/prefetching/queued/pending
        self._round_state: dict[int, str] = {}
        self._retry_counts: dict[int, int] = {}
        # 当前进行中的 LLM 请求取消事件
        self._llm_lock = threading.Lock()
        self._active_llm_cancel: threading.Event | None = None

    # ---- 工作计数 --------------------------------------------------
    def _enqueue(self, item: dict) -> None:
        with self._work_lock:
            self._pending_work += 1
        self._instruction_queue.put(item)

    def _mark_work_done(self) -> None:
        with self._work_lock:
            self._pending_work = max(0, self._pending_work - 1)

    def _has_pending_work(self) -> bool:
        with self._work_lock:
            return self._pending_work > 0

    # ---- LLM 请求取消 ---------------------------------------------
    def _begin_llm_call(self) -> threading.Event:
        ev = threading.Event()
        with self._llm_lock:
            self._active_llm_cancel = ev
        return ev

    def _end_llm_call(self, ev: threading.Event) -> None:
        with self._llm_lock:
            if self._active_llm_cancel is ev:
                self._active_llm_cancel = None

    def _cancel_active_llm(self) -> None:
        with self._llm_lock:
            ev = self._active_llm_cancel
        if ev is not None:
            ev.set()
        if self.planner is not None:
            try:
                self.planner.cancel_active()
            except Exception:
                pass

    # ---- L1 回调（仿真线程） --------------------------------------
    def _emit(self, kind: str, **data) -> None:
        if self.event_cb is None:
            return
        try:
            ev = {
                "type": "event",
                "kind": kind,
                "sim_time": round(float(self.sim.data.time), 3),
            }
            ev.update(data)
            self.event_cb(ev)
        except Exception:
            pass

    def _on_op_start(
        self, plan: Plan, i: int, total: int, op: dict
    ) -> None:
        now = time.perf_counter()
        name = op.get("op", "")
        detail = {k: v for k, v in op.items() if k != "op"}
        if i == 0:
            with self._metrics_lock:
                submit_t = self._submit_wall.get(plan.instr_id)
                if submit_t is not None and plan.round_index <= 1:
                    self._metrics["first_action_latency_ms"] = round(
                        (now - submit_t) * 1000.0, 1
                    )
                if (
                    self._last_plan_end_wall is not None
                    and plan.round_index > 1
                    and plan.instr_id == self._last_plan_end_instr
                    and plan.round_index
                    == self._last_plan_end_round + 1
                ):
                    self._metrics["round_gap_ms"] = round(
                        (now - self._last_plan_end_wall) * 1000.0,
                        1,
                    )
        self._current_op = {
            "round": plan.round_index,
            "version": plan.version,
            "index": i + 1,
            "total": total,
            "op": name,
            "detail": detail,
        }
        self._emit(
            "op_start",
            round=plan.round_index,
            version=plan.version,
            instr_id=plan.instr_id,
            index=i + 1,
            total=total,
            op=name,
            detail=detail,
        )

    def _on_skill_event(self, phase: str) -> None:
        prefix = f"r{self._current_round} " if self._current_round else ""
        self._phase = f"{prefix}{phase}"
        self.log(
            f"[L1] 阶段: {phase} | t={self.sim.data.time:.2f}s"
            + (f" | 第{self._current_round}轮" if self._current_round else "")
        )
        self._emit(
            "phase",
            phase=phase,
            round=self._current_round,
        )

    def _capture_video(self, t: float) -> None:
        from ..sim.video import annotate, side_by_side

        caption = f"{self._phase} | t={t:.2f}s"
        w, h = 640, 480
        if self._video_view == "both":
            frame = side_by_side(
                self.sim.render(width=w, height=h, camera="front"),
                self.sim.render(width=w, height=h, camera="wrist"),
                caption,
            )
        elif self._video_view == "front":
            frame = annotate(
                self.sim.render(width=w, height=h, camera="front"),
                caption=caption,
            )
        else:
            frame = annotate(
                self.sim.render(width=w, height=h, camera="wrist"),
                caption=caption,
            )
        self._video.write(frame)

    def _emit_frame(self, camera: str, jpeg: bytes, t: float) -> None:
        if self.stream_cb is None:
            return
        try:
            self.stream_cb(camera, jpeg, t)
        except Exception:
            pass

    def _emit_state(self, t: float) -> None:
        """向本地渲染客户端输出紧凑场景状态（不含图像）。"""
        if self.state_cb is None:
            return
        try:
            data = self.sim.data
            self.state_cb(
                {
                    "type": "render_state",
                    "sim_time": float(t),
                    "qpos": data.qpos.tolist(),
                    "qvel": data.qvel.tolist(),
                    "cube_pos": self.sim.get_body_pos("cube").tolist(),
                    "hand_pos": self.sim.get_body_pos("hand").tolist(),
                    "phase": self._phase,
                    "round": int(self._current_round),
                }
            )
        except Exception:
            pass

    def _capture_stream(self, t: float) -> None:
        w, h = self.stream_size
        front = self.sim.render(width=w, height=h, camera="front")
        fj = encode_jpeg(front, quality=75)
        self._emit_frame("front", fj, t)
        # 若同时开启模型视觉，复用 stream 的 front 帧，避免重复渲染
        if self.vision and (
            self._last_jpeg is None or t + 1e-9 >= self._next_img_t
        ):
            self._last_jpeg = fj
            self._last_img_time = t
            self._vision_frames_buf.append((t, fj))
            self._next_img_t = t + 1.0 / self.vision_hz
            self._vision_captures += 1
        wrist = self.sim.render(width=w, height=h, camera="wrist")
        wj = encode_jpeg(wrist, quality=75)
        self._emit_frame("wrist", wj, t)
        self._stream_frames += 1

    def _on_tick(self, _ctrl) -> None:
        t = float(self.sim.data.time)

        # 本地渲染客户端的状态快照（无图像，几十字节到几百字节）
        if self.state_cb is not None and t + 1e-9 >= self._next_state_t:
            self._emit_state(t)
            self._next_state_t = t + 1.0 / self.state_hz

        # 视频采样
        if self._video is not None and t + 1e-9 >= self._next_video_t:
            self._capture_video(t)
            self._next_video_t = t + 1.0 / self._video_fps

        # Web 控制台双路推流采样
        if (
            self.stream_cb is not None
            and t + 1e-9 >= self._next_stream_t
        ):
            self._capture_stream(t)
            self._next_stream_t = t + 1.0 / self.stream_hz

        # 定时打断（按仿真时间）
        if (
            self._scheduled_interrupt is not None
            and t + 1e-9 >= self._scheduled_interrupt[0]
        ):
            _, text = self._scheduled_interrupt
            self._scheduled_interrupt = None
            self.log(f"[L3] 定时打断 (t={t:.2f}s): {text}")
            self.submit_instruction(text)

        if t + 1e-9 < self._next_obs_t:
            return

        jpeg = None
        frames: list[tuple[float, bytes]] = []
        if self.vision:
            if self._last_jpeg is None or t + 1e-9 >= self._next_img_t:
                # 与 stream 保持同一渲染尺寸，避免 MuJoCo Renderer 重建
                if self.stream_cb is not None:
                    vw, vh = self.stream_size
                else:
                    vw, vh = 640, 480
                frame = self.sim.render(
                    width=vw, height=vh, camera="front"
                )
                self._last_jpeg = encode_jpeg(frame, quality=70)
                self._last_img_time = t
                self._vision_frames_buf.append((t, self._last_jpeg))
                self._next_img_t = t + 1.0 / self.vision_hz
                self._vision_captures += 1
            jpeg = self._last_jpeg
            frames = list(self._vision_frames_buf)

        data = build_observation(self.sim, self.ctrl)
        self._obs_seq += 1
        self.stream.publish(
            Observation(
                seq=self._obs_seq,
                time=t,
                data=data,
                image_jpeg=jpeg,
                image_time=self._last_img_time if self.vision else None,
                image_frames=frames,
            )
        )
        self._next_obs_t = t + 1.0 / self.obs_hz

    # ---- L2 决策线程 ----------------------------------------------
    def _wait_obs(self, timeout: float = 5.0) -> Observation | None:
        t0 = time.perf_counter()
        obs = self.stream.latest()
        while (
            obs is None
            and not self._stop.is_set()
            and time.perf_counter() - t0 < timeout
        ):
            time.sleep(0.005)
            obs = self.stream.latest()
        return obs

    @staticmethod
    def _build_context(
        initial_cube: list[float] | None,
        history: list[dict],
        round_no: int,
        in_progress: dict | None = None,
    ) -> str:
        lines: list[str] = []
        if initial_cube is not None:
            lines.append(f"任务开始时的红方块位置: {initial_cube}")
        if history:
            lines.append("已执行轮次历史:")
            for h in history:
                ops_s = json.dumps(h.get("ops", []), ensure_ascii=False)
                lines.append(
                    f"- 第{h['round']}轮: {h.get('plan', '')} | "
                    f"ops={ops_s} | 本轮status={h.get('status')} | "
                    f"执行后红方块位置={h.get('cube_pos_after')}"
                )
        else:
            lines.append("已执行轮次历史: 无（这是第 1 轮）")
        if in_progress:
            ops_s = json.dumps(
                in_progress.get("ops", []), ensure_ascii=False
            )
            lines.append(
                f"- 第{in_progress.get('round')}轮（正在执行中，即将完成）: "
                f"{in_progress.get('plan', '')} | ops={ops_s} | "
                "本轮status=in_progress"
            )
            lines.append(
                "【重要】下方当前观测 JSON 可能采集自上一轮执行中途，"
                "是尚未完成全部 ops 的中间状态。上一轮会按上述 ops 全部"
                "执行完后再停下；请以“这些 ops 执行完后的预期终态”作为"
                "本轮规划起点（包括夹爪开合、方块是否被夹持及其位置），"
                "不要根据旧观测重复上一轮已包含的动作，"
                "也不要假设夹爪/方块仍处于旧观测的位置。"
            )
            lines.append(
                f"当前是第 {round_no} 轮规划；上一轮正在执行收尾，"
                "请基于上一轮执行完后的预期终态规划下一轮，"
                "不要重复上一轮 ops 中已包含的动作，直到任务全部完成。"
            )
        else:
            lines.append(
                f"当前是第 {round_no} 轮规划；请基于当前观测与历史继续，"
                "直到任务全部完成。"
            )
        return "\n".join(lines)

    def _planner_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._instruction_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            self._planner_busy = True
            try:
                self._handle_work_item(item)
            finally:
                self._planner_busy = False
                self._mark_work_done()

    def _log_plan_error(self, iid: int, round_no: int, e: Exception) -> None:
        self.log(
            f"[L2] 指令#{iid} 第{round_no}轮 规划失败: "
            f"{type(e).__name__}: {e}"
        )
        tail = getattr(e, "reasoning", None)
        if tail:
            t = str(tail).replace("\n", " ")
            self.log(f"[L2] 模型思考尾部: ...{t[-240:]}")

    def _log_plan_ready(
        self,
        plan: Plan,
        kind: str,
        round_no: int,
        latency: float,
        obs: Observation,
        source: str,
    ) -> None:
        plan.latency = latency
        if not plan.streaming:
            plan.done_event.set()
        if kind == "prefetch":
            with self._task_lock:
                if (
                    plan.instr_id == self._task_id
                    and self._round_state.get(round_no) == "prefetching"
                ):
                    self._round_state[round_no] = "queued"
        usage = plan.usage or {}
        utxt = ""
        total_tokens = usage.get("total_tokens")
        if total_tokens is not None:
            utxt = f" | tokens={total_tokens}"
        latency_ms = round(latency * 1000.0, 1)
        with self._metrics_lock:
            self._metrics["decision_latency_ms"] = latency_ms
            self._metrics["plans"] += 1
            if total_tokens is not None:
                self._metrics["tokens_total"] += int(total_tokens)
        self._last_plan_summary = {
            "round": round_no,
            "instr_id": plan.instr_id,
            "plan": plan.plan,
            "status": plan.status,
            "ops": [op["op"] for op in plan.ops],
            "latency_ms": latency_ms,
            "prefetched": kind == "prefetch",
            "source": source,
            "tokens": total_tokens,
        }
        self.log(
            f"[L2] 指令#{plan.instr_id} 第{round_no}轮 规划完成: "
            f"{plan.plan!r} | status={plan.status} | "
            f"ops={[op['op'] for op in plan.ops]} | "
            f"延迟={latency:.2f}s | 观测 seq={obs.seq} "
            f"t={obs.time:.2f}s "
            f"| 图像={'有' if obs.image_jpeg is not None else '无'} "
            f"| 来源={source}{utxt}"
            + (" | 预取" if kind == "prefetch" else "")
        )
        if plan.reasoning:
            r = plan.reasoning.replace("\n", " ")
            self.log(
                f"[L2] reasoning: {r[:160]}"
                + ("..." if len(r) > 160 else "")
            )
        self._emit("plan_ready", **self._last_plan_summary)

    def _prefetch_failed(self, iid: int, round_no: int) -> None:
        """预取失败：回退为常规续规划（带重试上限）。"""
        need = False
        with self._task_lock:
            if (
                iid != self._task_id
                or iid != self._latest_user_id
                or self._task_complete
            ):
                return
            state = self._round_state.get(round_no)
            if state not in ("prefetching", "queued", "executing"):
                return
            retry = self._retry_counts.get(round_no, 0) + 1
            self._retry_counts[round_no] = retry
            if retry > 2:
                self.log(
                    f"[L2] 指令#{iid} 第{round_no}轮 连续预取失败，"
                    "停止重试"
                )
                self._errored = True
                self._task_complete = True
                return
            self._round_state[round_no] = "pending"
            need = True
        if need:
            self.log(
                f"[L2] 指令#{iid} 回退常规续规划第{round_no}轮"
            )
            self._enqueue(
                {
                    "kind": "continue",
                    "instr_id": iid,
                    "round": round_no,
                }
            )

    def _maybe_request_prefetch(self, plan: Plan) -> None:
        """当前轮已定稿且正在执行时，后台预取下一轮规划。"""
        if not plan.done_event.is_set():
            return
        if not plan.executing:
            return
        if plan.status != "in_progress" or not plan.ops:
            return
        if not plan.instr_id or plan.instr_id != self._latest_user_id:
            return
        if plan.round_index <= 0 or plan.round_index >= self.max_rounds:
            return
        next_round = plan.round_index + 1
        with self._task_lock:
            if plan.instr_id != self._task_id or self._task_complete:
                return
            if next_round in self._round_state:
                return
            self._round_state[next_round] = "prefetching"
            initial = (
                list(self._task_initial_cube)
                if self._task_initial_cube is not None
                else None
            )
            history = [dict(h) for h in self._task_history]
            in_progress = {
                "round": plan.round_index,
                "plan": plan.plan,
                "ops": [dict(o) for o in plan.ops],
                "status": plan.status,
            }
            text = self._task_instruction
            iid = plan.instr_id
        self.log(
            f"[L2] 指令#{iid} 第{plan.round_index}轮 执行中，"
            f"后台预取第{next_round}轮规划"
        )
        self._enqueue(
            {
                "kind": "prefetch",
                "instr_id": iid,
                "round": next_round,
                "text": text,
                "initial": initial,
                "history": history,
                "in_progress": in_progress,
            }
        )

    def _handle_work_item(self, item: dict) -> None:
        kind = item["kind"]
        iid = int(item["instr_id"])
        in_progress = None

        if kind == "prefetch":
            text = str(item["text"])
            init0 = item.get("initial")
            initial = list(init0) if init0 is not None else None
            history = [dict(h) for h in item.get("history", [])]
            in_progress = item.get("in_progress")
            round_no = int(item["round"])
            with self._task_lock:
                if (
                    iid != self._task_id
                    or iid != self._latest_user_id
                    or self._task_complete
                    or self._round_state.get(round_no) != "prefetching"
                ):
                    self.log(
                        f"[L2] 忽略过期预取 "
                        f"(指令#{iid} 第{round_no}轮)"
                    )
                    return
        elif kind == "continue":
            with self._task_lock:
                if (
                    iid != self._task_id
                    or iid != self._latest_user_id
                    or self._task_complete
                ):
                    self.log(f"[L2] 忽略过期续规划 (指令#{iid})")
                    return
                text = self._task_instruction
                initial = (
                    list(self._task_initial_cube)
                    if self._task_initial_cube is not None
                    else None
                )
                history = [dict(h) for h in self._task_history]
            round_no = int(item.get("round") or (len(history) + 1))
        else:
            text = str(item["text"])
            obs_probe = self._wait_obs()
            if obs_probe is None:
                self.log(f"[L2] 指令#{iid} 无可用观测，跳过")
                self._errored = True
                with self._task_lock:
                    if iid == self._task_id:
                        self._task_complete = True
                return
            with self._task_lock:
                self._task_id = iid
                self._task_instruction = text
                self._task_initial_cube = list(
                    obs_probe.data["objects"]["red_block"]["pos"]
                )
                self._task_history = []
                self._task_complete = False
                self._round_state = {1: "planning"}
                self._retry_counts = {}
                initial = list(self._task_initial_cube)
                history = []
            round_no = 1

        # 若在排队/等待期间已有更新用户指令，放弃旧任务
        if iid != self._latest_user_id:
            self.log(f"[L2] 指令#{iid} 已过期（有更新指令），跳过")
            return

        obs = self._wait_obs()
        if obs is None:
            self.log(f"[L2] 指令#{iid} 第{round_no}轮 无可用观测")
            if kind == "prefetch":
                self._prefetch_failed(iid, round_no)
            else:
                self._errored = True
                with self._task_lock:
                    if iid == self._task_id:
                        self._task_complete = True
            return

        context = self._build_context(
            initial, history, round_no, in_progress
        )
        t0 = time.perf_counter()

        if self.planner is None:
            plan = mock_plan(text, obs.data)
            plan.instruction = text
            plan.instr_id = iid
            plan.round_index = round_no
            plan.prefetched = kind == "prefetch"
            if iid != self._latest_user_id:
                self.log(
                    f"[L2] 指令#{iid} 第{round_no}轮 计划已过期"
                    "（有更新指令），丢弃"
                )
                return
            self.executor.submit(
                plan,
                preempt=(kind == "user"),
                clear_pending=(kind == "user"),
            )
            self._log_plan_ready(
                plan, kind, round_no,
                time.perf_counter() - t0, obs, "mock",
            )
            self._maybe_request_prefetch(plan)
            return

        # 流式规划：先把 Plan 交给执行器，模型边生成执行器边消费 op
        plan = Plan(
            instruction=text,
            instr_id=iid,
            round_index=round_no,
            source="llm",
            prefetched=(kind == "prefetch"),
        )
        plan.init_stream()
        self.executor.submit(
            plan,
            preempt=(kind == "user"),
            clear_pending=(kind == "user"),
        )
        self.log(
            f"[L2] 指令#{iid} 第{round_no}轮 流式规划开始"
            + ("（预取）" if kind == "prefetch" else "")
        )
        ev = self._begin_llm_call()
        cancelled = False
        try:
            self.planner.plan_into(
                plan,
                text,
                obs.data,
                image_jpeg=(
                    obs.image_jpeg
                    if self.vision and not obs.image_frames
                    else None
                ),
                image_frames=(
                    obs.image_frames if self.vision else None
                ),
                context=context,
                cancel_event=ev,
            )
        except PlanningCancelled:
            cancelled = True
            self.log(
                f"[L2] 指令#{iid} 第{round_no}轮 规划已取消"
            )
        except Exception as e:
            self._log_plan_error(iid, round_no, e)
            if kind == "prefetch":
                self._prefetch_failed(iid, round_no)
            else:
                self._errored = True
                with self._task_lock:
                    if iid == self._task_id:
                        self._task_complete = True
            return
        finally:
            self._end_llm_call(ev)

        if cancelled:
            return

        # 若规划期间又来了更新的用户指令，丢弃这份过期计划
        if iid != self._latest_user_id:
            self.log(
                f"[L2] 指令#{iid} 第{round_no}轮 计划已过期"
                "（有更新指令），丢弃"
            )
            self.executor.discard_pending(plan)
            return

        source = "DeepSeek"
        self._log_plan_ready(
            plan, kind, round_no,
            time.perf_counter() - t0, obs, source,
        )
        self._maybe_request_prefetch(plan)

    # ---- 执行（仿真线程） ------------------------------------------
    def _execute_plan(self, plan: Plan) -> str:
        # 已被更新指令作废的计划：不执行，直接丢弃
        if plan.instr_id and plan.instr_id != self._latest_user_id:
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id}) 已过期，跳过执行"
            )
            self.executor.finish(plan, "dropped")
            return "dropped"

        self._current_round = plan.round_index or 1
        plan.executing = True
        with self._task_lock:
            if (
                plan.instr_id == self._task_id
                and plan.round_index > 0
            ):
                self._round_state[plan.round_index] = "executing"
        self._maybe_request_prefetch(plan)

        first = plan.ops[0]["op"] if plan.ops else "..."
        self._phase = (
            f"r{self._current_round} v{plan.version} {first}"
        )
        self._emit(
            "round_start",
            round=self._current_round,
            version=plan.version,
            instr_id=plan.instr_id,
            prefetched=plan.prefetched,
        )
        try:
            status = self.executor.execute(plan)
        except Interrupted:
            status = "interrupted"
            # 新指令抢占：平滑减速并原地保持，等待新计划
            try:
                self.ctrl.hold()
            except Exception:
                pass
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id} 第{self._current_round}轮) "
                "被新指令打断 → 已平滑停止并保持"
            )
        except Exception as e:
            status = "error"
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id} 第{self._current_round}轮) "
                f"执行出错: {type(e).__name__}: {e}"
            )
        finally:
            plan.executing = False
            self.executor.finish(plan, status)

        prefetch_retry = False
        if status == "error":
            if (
                plan.prefetched
                and plan.error is not None
                and plan.instr_id == self._latest_user_id
            ):
                # 流式预取失败（可能在执行期间才发现）：回退常规续规划
                prefetch_retry = True
                self._prefetch_failed(
                    plan.instr_id,
                    plan.round_index or self._current_round,
                )
            else:
                self._errored = True

        cube = self.sim.get_body_pos("cube")
        inside = cube_in_bin(self.sim)
        need_continue = False
        with self._task_lock:
            if (
                plan.instr_id == self._task_id
                and plan.instr_id == self._latest_user_id
                and not self._task_complete
            ):
                if status == "done":
                    self._task_history.append(
                        {
                            "round": self._current_round,
                            "plan": plan.plan,
                            "ops": plan.ops,
                            "status": plan.status,
                            "cube_pos_after": [
                                round(float(v), 4) for v in cube
                            ],
                            "time": round(
                                float(self.sim.data.time), 2
                            ),
                        }
                    )
                    if plan.status == "in_progress" and plan.ops:
                        if self._current_round >= self.max_rounds:
                            self.log(
                                f"[L1] 警告: 达到最大轮次 "
                                f"{self.max_rounds}，任务仍未完成，"
                                "停止续规划"
                            )
                            self._errored = True
                            self._task_complete = True
                        else:
                            next_round = self._current_round + 1
                            state = self._round_state.get(next_round)
                            if state is None:
                                self._round_state[next_round] = "pending"
                                need_continue = True
                            # state 为 prefetching/queued/pending：
                            # 已在预取或已排队，无需再发起续规划
                    else:
                        if (
                            plan.status == "in_progress"
                            and not plan.ops
                        ):
                            self.log(
                                "[L2] 模型返回空 chunk 且 "
                                "status=in_progress，视为任务结束"
                            )
                        self._task_complete = True
                elif status == "error" and not prefetch_retry:
                    self._task_complete = True

        self._phase = (
            f"r{self._current_round} v{plan.version} {status}"
        )
        end_wall = time.perf_counter()
        with self._metrics_lock:
            if (
                status == "interrupted"
                and self._interrupt_started_wall is not None
            ):
                self._metrics["interrupt_response_ms"] = round(
                    (end_wall - self._interrupt_started_wall) * 1000.0,
                    1,
                )
                self._interrupt_started_wall = None
            self._last_plan_end_wall = end_wall
            self._last_plan_end_round = self._current_round
            self._last_plan_end_instr = plan.instr_id
        self.log(
            f"[L1] 计划 v{plan.version} "
            f"(指令#{plan.instr_id} 第{self._current_round}轮) "
            f"结束: {status} | plan_status={plan.status} | "
            f"t={self.sim.data.time:.2f}s | cube_in_bin={inside} | "
            f"cube={np.round(cube, 4).tolist()}"
            + (" → 继续下一轮规划" if need_continue else "")
        )
        self._emit(
            "round_end",
            round=self._current_round,
            version=plan.version,
            instr_id=plan.instr_id,
            status=status,
            plan_status=plan.status,
            cube_in_bin=inside,
            cube=[round(float(v), 4) for v in cube],
            need_continue=need_continue,
        )
        if need_continue:
            self._enqueue(
                {
                    "kind": "continue",
                    "instr_id": plan.instr_id,
                    "round": self._current_round + 1,
                }
            )
        return status

    # ---- 外部接口 --------------------------------------------------
    def submit_instruction(self, text: str) -> int:
        self._instruction_id += 1
        iid = self._instruction_id
        if self._initial_id == 0:
            self._initial_id = iid
        self._latest_user_id = iid
        self._has_received_instruction = True
        self._current_instruction = text
        now = time.perf_counter()
        self._submit_wall[iid] = now
        # 只保留最近 20 条指令的墙钟记录
        if len(self._submit_wall) > 20:
            for k in sorted(self._submit_wall)[:-20]:
                self._submit_wall.pop(k, None)
        if self.executor.busy:
            self._interrupt_started_wall = now
        self._current_op = None
        self.log(f"[L3] 指令#{iid}: {text}")
        self._emit("instruction", instr_id=iid, text=text)
        # 立即抢占：取消在途 LLM 请求、清掉旧预取、打断当前动作
        self._cancel_active_llm()
        self.executor.clear_pending()
        self.executor.request_cancel()
        self._enqueue({"kind": "user", "instr_id": iid, "text": text})
        return iid

    def stop_current_task(self, reason: str = "手动停止") -> int:
        """取消当前动作/LLM/预取并进入待命（Web 控制台急停按钮）。"""
        self._instruction_id += 1
        iid = self._instruction_id
        self._latest_user_id = iid
        if self.executor.busy:
            self._interrupt_started_wall = time.perf_counter()
        self._cancel_active_llm()
        self.executor.clear_pending()
        self.executor.request_cancel()
        with self._task_lock:
            self._task_complete = True
            self._round_state.clear()
        self._current_op = None
        self.log(f"[L3] {reason} (指令#{iid}) → 已停止并保持待命")
        self._emit("stopped", instr_id=iid, reason=reason)
        return iid

    @staticmethod
    def _cube_in_bin_from_obs(data: dict) -> bool:
        cube = data["objects"]["red_block"]["pos"]
        bx, by = BIN_CENTER_XY
        inner = BIN_HALF - BIN_WALL
        return bool(
            abs(cube[0] - bx) < inner
            and abs(cube[1] - by) < inner
            and TABLE_TOP_Z < cube[2] < TABLE_TOP_Z + 0.12
        )

    def stats(self) -> dict:
        """供 Web 控制台轮询的线程安全快照。"""
        obs = self.stream.latest()
        with self._task_lock:
            task_complete = self._task_complete
            round_state = dict(self._round_state)
            history_len = len(self._task_history)
        with self._metrics_lock:
            metrics = dict(self._metrics)
        with self._work_lock:
            pending = self._pending_work
        out = {
            "sim_time": round(obs.time, 3) if obs is not None else 0.0,
            "phase": self._phase,
            "round": self._current_round,
            "instruction": self._current_instruction,
            "task_complete": task_complete,
            "planner_busy": bool(self._planner_busy),
            "executor_busy": bool(self.executor.busy),
            "pending_work": pending,
            "obs_seq": self._obs_seq,
            "vision_captures": self._vision_captures,
            "stream_frames": self._stream_frames,
            "control_ticks": int(self.ctrl.ticks),
            "round_state": {str(k): v for k, v in round_state.items()},
            "history_rounds": history_len,
            "metrics": metrics,
            "last_plan": self._last_plan_summary,
            "current_op": self._current_op,
        }
        if obs is not None:
            out.update(
                {
                    "robot": obs.data.get("robot"),
                    "objects": obs.data.get("objects"),
                    "cube_pos": obs.data["objects"]["red_block"]["pos"],
                    "cube_in_bin": self._cube_in_bin_from_obs(obs.data),
                }
            )
        return out

    def request_stop(self, *, interrupt: bool = False) -> None:
        self._stop.set()
        if interrupt:
            self.executor.request_cancel()

    def _stdin_loop(self) -> None:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                self.log("[L3] 退出")
                self.request_stop(interrupt=True)
                break
            self.submit_instruction(text)
        else:
            # EOF：不再有新指令；让当前计划执行完再退出
            self.request_stop(interrupt=False)

    def _is_idle(self) -> bool:
        return (
            self._scheduled_interrupt is None
            and not self._has_pending_work()
            and not self._planner_busy
            and self.executor.idle()
        )

    def _maybe_idle_step(self) -> None:
        """等待 LLM/计划期间的小幅待命动作，避免画面完全静止。"""
        waiting = self._planner_busy or self._has_pending_work()
        if not waiting:
            if self.ctrl.idle_active:
                self.ctrl.stop_idle()
            return
        obs = self.stream.latest()
        if obs is not None:
            robot = obs.data["robot"]
            # 仅在未夹持物体且末端高度安全时摆动
            if (
                robot["gripper_open"] < 0.8
                or robot["ee_pos"][2] < 0.34
            ):
                if self.ctrl.idle_active:
                    self.ctrl.stop_idle()
                return
        if not self.ctrl.idle_active:
            self.ctrl.start_idle()
        self.ctrl.idle_step()

    def run(
        self,
        *,
        interactive: bool = False,
        initial_cmd: str | None = None,
        use_stdin: bool = True,
        interrupt_cmd: str | None = None,
        interrupt_after: float = 2.0,
    ) -> bool:
        self._planner_thread.start()
        self.ctrl.tick(1)  # 生成首帧观测（同时录第一帧视频）
        if initial_cmd:
            self.submit_instruction(initial_cmd)
        if interrupt_cmd:
            self._scheduled_interrupt = (
                float(interrupt_after),
                interrupt_cmd,
            )
        if interactive and use_stdin:
            threading.Thread(
                target=self._stdin_loop, daemon=True
            ).start()

        while not self._stop.is_set():
            if (
                not interactive
                and self._has_received_instruction
                and self._is_idle()
            ):
                break
            plan = self.executor.claim()
            if plan is None:
                self._maybe_idle_step()
                if self.ctrl.realtime:
                    self.ctrl.tick(1)  # 保持仿真与观测流运行
                else:
                    time.sleep(0.005)
                continue
            self.ctrl.stop_idle()
            self._execute_plan(plan)

        # 结束：清掉残留计划
        self.executor.request_cancel()
        plan = self.executor.claim()
        if plan is not None:
            self.executor.finish(plan, "dropped")
        self._stop.set()
        self._instruction_queue.put(None)
        self._planner_thread.join(timeout=1.0)

        if self._video is not None:
            self._video.close()
            self.log(
                f"[L0] 视频: {self._video.path} | "
                f"frames={self._video.frames} | {self._video.fps}fps"
            )

        return not self._errored

    def summary(self) -> dict:
        state = self.sim.get_state()
        return {
            "sim_time": round(state["time"], 2),
            "cube_pos": [round(float(v), 4) for v in state["cube_pos"]],
            "cube_in_bin": cube_in_bin(self.sim),
            "obs_seq": self._obs_seq,
            "rounds": len(self._task_history),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI_Robot M3: DeepSeek decision agent"
    )
    parser.add_argument("--cmd", default=None, help="初始自然语言指令")
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="运行中从 stdin 输入新指令即可打断重规划",
    )
    parser.add_argument(
        "--mock", action="store_true", help="使用规则 mock，不调用 DeepSeek"
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="把 front 相机 JPEG 一并作为观测送给模型",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="不做实时节奏（跑得更快，适合单条测试）",
    )
    parser.add_argument("--obs-hz", type=float, default=10.0)
    parser.add_argument(
        "--vision-hz",
        type=float,
        default=3.0,
        help="视觉观测帧率（默认 3Hz，建议 3–5Hz）",
    )
    parser.add_argument(
        "--vision-frames",
        type=int,
        default=2,
        help="每次请求附带最近多少帧带时间戳的视觉观测（默认 2）",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=10,
        help="单个任务最多自动续规划轮数（默认 10）",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="录成 MP4 的路径，如 artifacts/m3_demo.mp4",
    )
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument(
        "--video-view",
        choices=["both", "front", "wrist"],
        default="both",
    )
    parser.add_argument(
        "--interrupt-cmd",
        default=None,
        help="定时打断用的第二条指令（按仿真时间触发）",
    )
    parser.add_argument(
        "--interrupt-after",
        type=float,
        default=1.5,
        help="仿真时间到达多少秒时提交 --interrupt-cmd",
    )
    parser.add_argument(
        "--reasoning",
        default=None,
        help=(
            "模型推理强度：none/off=关闭思考（默认，更快更省 token）；"
            "default/auto=模型默认（开启思考）；也可传 low/medium/high"
        ),
    )
    args = parser.parse_args()

    if not args.cmd and not args.interactive:
        parser.error("需要 --cmd 或 --interactive")

    agent = PlannerAgent(
        use_llm=not args.mock,
        vision=args.vision,
        obs_hz=args.obs_hz,
        vision_hz=args.vision_hz,
        vision_frames=args.vision_frames,
        max_rounds=args.max_rounds,
        video_path=args.video,
        video_fps=args.video_fps,
        video_view=args.video_view,
        reasoning_effort=args.reasoning,
    )
    agent.ctrl.set_realtime(not args.fast)

    ok = agent.run(
        interactive=args.interactive,
        initial_cmd=args.cmd,
        interrupt_cmd=args.interrupt_cmd,
        interrupt_after=args.interrupt_after,
    )
    print(f"总结: {agent.summary()}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
