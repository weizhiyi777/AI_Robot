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
import re
import sys
import threading
import time
from collections import deque

import numpy as np

from ..sim.env import PandaSim
from ..sim.scene import (
    BIN_HALF,
    BIN_SPECS,
    BIN_WALL,
    BLOCK_SPECS,
    DEFAULT_SPEC,
    TABLE_TOP_Z,
    build_task_model,
)
from ..skills.controller import Interrupted, SkillController
from ..skills.pick_place import PickPlaceSkill, cube_in_bin

DEFAULT_BLOCK = "red_block"
DEFAULT_BIN = "blue_bin"


def _obs_blocks(data: dict) -> dict:
    """从观测中取各方块信息；兼容旧版只有 red_block 的字段。"""
    objs = (data or {}).get("objects") or {}
    blocks = objs.get("blocks")
    if isinstance(blocks, dict):
        return blocks
    out = {}
    for key in BLOCK_SPECS:
        item = objs.get(key) or (objs.get("red_block") if key == "red_block" else None)
        if isinstance(item, dict):
            out[key] = item
    return out


def _obs_bins(data: dict) -> dict:
    objs = (data or {}).get("objects") or {}
    bins = objs.get("bins")
    if isinstance(bins, dict):
        return bins
    out = {}
    if isinstance(objs.get("blue_bin"), dict):
        out["blue_bin"] = objs["blue_bin"]
    return out


def _block_positions_from_sim(sim) -> dict[str, list[float]]:
    return {
        key: [round(float(v), 4) for v in sim.get_body_pos(spec["body"])]
        for key, spec in BLOCK_SPECS.items()
    }


def _block_positions_from_obs(data: dict) -> dict[str, list[float] | None]:
    blocks = _obs_blocks(data)
    out: dict[str, list[float] | None] = {}
    for key in BLOCK_SPECS:
        pos = (blocks.get(key) or {}).get("pos")
        out[key] = (
            [round(float(v), 4) for v in pos]
            if isinstance(pos, (list, tuple)) and len(pos) == 3
            else None
        )
    return out
from .deepseek import (
    DeepSeekClient,
    DeepSeekError,
    DeepSeekPlanner,
    PlanningCancelled,
)
from .executor import PlanExecutor
from .interaction import (
    INTENT_SYSTEM_PROMPT,
    classify_intent,
    normalize,
    parse_intent_output,
)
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
        max_retries: int = 2,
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
        # ---- 后端注入（LIBERO 等；缺省 = 自建 M2 场景，行为不变） ----
        backend=None,
        controller=None,
        spec=None,
        success_fn=None,
        system_prompt=None,
        # 可视化页面模式：官方 success 与任意用户指令不对齐，不参与
        # （观测不带该字段、不做成功短路）；评测/官方任务保持 True
        official_success: bool = True,
        obs_mode: str = "gt",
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
        self.vision = vision or (obs_mode == "image")
        self.obs_hz = max(1.0, float(obs_hz))
        self.vision_hz = max(0.1, float(vision_hz))
        self.vision_frames = max(1, int(vision_frames))
        self.max_rounds = max(1, int(max_rounds))
        self.max_retries = max(0, int(max_retries))

        if backend is None:
            # 原 M2 场景：自建仿真与控制器
            self.model = build_task_model()
            self.sim = PandaSim(model=self.model)
            self.ctrl = SkillController(self.sim)
            self.spec = spec or DEFAULT_SPEC
            self.success_fn = None
            self._spec_obs = False
        else:
            # 注入后端（LIBERO 等）：观测/简报/成功判定全走 spec
            self.model = None
            self.sim = backend
            self.ctrl = controller
            self.spec = (
                spec or getattr(backend, "spec", None) or DEFAULT_SPEC
            )
            self.success_fn = success_fn
            self._spec_obs = True
        self.official_success = official_success
        self.obs_mode = obs_mode
        self.skill = PickPlaceSkill(
            self.ctrl, spec=self.spec, on_event=self._on_skill_event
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
                self.planner = DeepSeekPlanner(
                    client=client,
                    spec=self.spec,
                    system=system_prompt,
                )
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
        self._fresh_task = False  # 新指令首轮动作未执行完：遮蔽旧官方成功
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
        self._task_initial_blocks: dict[str, list[float]] | None = None
        self._task_history: list[dict] = []
        self._task_complete = True
        self._task_status = "idle"  # idle/running/holding/done/failed/stopped/interrupted
        self._task_retries = 0
        self._task_failure: dict | None = None
        self._task_hold_required = False
        self._hold_last_check = 0.0
        self._chat_history: deque[dict] = deque(maxlen=80)
        self._chat_reply_lock = threading.Lock()
        # 多轮/预取状态：round -> planning/executing/prefetching/queued/pending
        self._round_state: dict[int, str] = {}
        self._retry_counts: dict[int, int] = {}
        # 当前进行中的 LLM 请求取消事件
        self._llm_lock = threading.Lock()
        self._active_llm_cancel: threading.Event | None = None
        # 场景重置请求（由仿真主循环在安全点执行）
        self._reset_requested = threading.Event()
        self._reset_ack = threading.Event()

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

    def _chat(self, role: str, text: str) -> None:
        """向控制台/本地页面广播一条对话消息，并记入对话历史。"""
        text = str(text)
        self._chat_history.append(
            {
                "role": role,
                "text": text,
                "sim_time": round(float(self.sim.data.time), 3),
                "wall_time": round(time.time(), 3),
            }
        )
        self._emit(
            "chat",
            role=role,
            text=text,
            wall_time=round(time.time(), 3),
        )
        if role == "agent":
            self.log(f"[L3] Agent: {text}")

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
                    "blocks": _block_positions_from_sim(self.sim),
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

        # 持续夹持/举起类任务：监控方块是否掉落
        if self._task_status == "holding" and t + 1e-9 >= self._hold_last_check:
            self._hold_last_check = t + 0.2
            self._check_hold(t)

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

        data = build_observation(
            self.sim,
            self.ctrl,
            spec=(self.spec if self._spec_obs else None),
            success=(self._success_now() if self._spec_obs else None),
            mode=self.obs_mode,
        )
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
    def _success_now(self) -> bool | None:
        """后端官方成功判定；未注入 success_fn 时返回 None。"""
        if self.success_fn is None or not self.official_success:
            return None
        if self._fresh_task:
            # 新指令首轮动作尚未执行：上一条指令留下的官方成功状态
            # 会误导模型直接回“已成功无需执行”，先按未完成处理
            return False
        try:
            return bool(self.success_fn())
        except Exception:  # noqa: BLE001
            return None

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
        initial_blocks: dict[str, list[float]] | None,
        history: list[dict],
        round_no: int,
        in_progress: dict | None = None,
        mode: str = "gt",
    ) -> str:
        lines: list[str] = []
        if initial_blocks is not None and mode != "image":
            lines.append(
                "任务开始时各方块位置: "
                + json.dumps(initial_blocks, ensure_ascii=False)
            )
        if history:
            lines.append("已执行轮次历史:")
            for h in history:
                ops_s = json.dumps(h.get("ops", []), ensure_ascii=False)
                after = h.get("blocks_after")
                if after is None and h.get("cube_pos_after") is not None:
                    after = {"red_block": h.get("cube_pos_after")}
                if mode == "image":
                    # image 档：位置是特权信息，只留动作与结果反馈
                    line = (
                        f"- 第{h['round']}轮: {h.get('plan', '')} | "
                        f"ops={ops_s} | 本轮status={h.get('status')}"
                    )
                else:
                    line = (
                        f"- 第{h['round']}轮: {h.get('plan', '')} | "
                        f"ops={ops_s} | 本轮status={h.get('status')} | "
                        f"执行后方块位置={after}"
                    )
                if h.get("error"):
                    line += f" | 失败原因={h['error']}"
                if h.get("gripper_open") is not None:
                    line += f" | 夹爪开合={h['gripper_open']}"
                lines.append(line)
            last = history[-1]
            if last.get("status") == "error":
                lines.append(
                    "【失败恢复】上一轮执行失败，当前观测是失败后的真实状态。"
                    f"失败原因: {last.get('error')}。请据此调整策略"
                    "（例如换一个可达位置、分步执行、先 home 再重试或改变夹爪操作），"
                    "不要原样重复上一轮导致失败的动作。"
                )
                if "IK 未收敛" in str(last.get("error") or ""):
                    lines.append(
                        "【IK 提示】目标接近或超出臂展：搬运高度 z=0.42 时"
                        "要求 hypot(x,y)≤0.71；远侧桌角请降到 z≈0.30–0.34 或选"
                        "可达桌角（如 (0.68,±0.36) / 近侧 (0.27,±0.40)），"
                        "不要只把坐标微调几厘米继续在高处尝试。"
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
        exhausted = False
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
                self._task_status = "failed"
                exhausted = True
            else:
                self._round_state[round_no] = "pending"
                need = True
        if exhausted:
            self._chat(
                "agent",
                "规划连续失败，已停止重试。你可以说「继续」让我重新规划，"
                "或换一种说法。",
            )
            return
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

    def _record_task_failure(
        self,
        iid: int,
        round_no: int,
        *,
        plan_text: str,
        ops: list[dict],
        error_text: str,
    ) -> dict:
        """把失败轮次写入任务历史，并决定自动重试还是通知用户。"""
        obs = self.stream.latest()
        blocks = None
        gripper = None
        if obs is not None:
            blocks = _block_positions_from_obs(obs.data)
            gripper = (obs.data.get("robot") or {}).get("gripper_open")
        with self._task_lock:
            if (
                iid != self._task_id
                or iid != self._latest_user_id
                or self._task_complete
            ):
                return {"action": "ignore"}
            entry = {
                "round": round_no,
                "plan": plan_text,
                "ops": [dict(o) for o in ops],
                "status": "error",
                "error": str(error_text)[:300],
                "blocks_after": blocks,
                "cube_pos_after": (blocks or {}).get("red_block"),
                "gripper_open": gripper,
                "time": round(float(self.sim.data.time), 2),
            }
            self._task_history.append(entry)
            self._task_failure = entry
            used = self._task_retries
            if used < self.max_retries:
                self._task_retries += 1
                next_round = round_no + 1
                self._round_state[next_round] = "pending"
                return {
                    "action": "retry",
                    "round": next_round,
                    "attempt": self._task_retries,
                    "max": self.max_retries,
                }
            self._task_complete = True
            self._task_status = "failed"
            self._errored = True
            return {
                "action": "failed",
                "attempts": used,
                "max": self.max_retries,
            }

    def _after_task_failure(
        self, iid: int, reason: str, result: dict
    ) -> None:
        action = result.get("action")
        short = reason.replace("\n", " ")[:160]
        if action in ("retry", "failed"):
            # 失败时丢弃可能已预取的下一轮计划，避免继续执行旧策略。
            self._cancel_active_llm()
            self.executor.clear_pending()
        if action == "retry":
            attempt = int(result.get("attempt", 1))
            total = int(result.get("max", 0))
            self.log(
                f"[L3] 指令#{iid} 执行失败，自动重试 "
                f"({attempt}/{total}): {short}"
            )
            self._chat(
                "agent",
                f"遇到问题：{short}。正在自动重试（{attempt}/{total}）…",
            )
            self._enqueue(
                {
                    "kind": "recover",
                    "instr_id": iid,
                    "round": int(result["round"]),
                }
            )
        elif action == "failed":
            attempts = int(result.get("attempts", 0))
            total = int(result.get("max", 0))
            self.log(
                f"[L3] 指令#{iid} 自动重试 {attempts}/{total} 次仍失败: {short}"
            )
            self._chat(
                "agent",
                f"执行失败：{short}。已自动重试 {attempts}/{total} 次仍未成功。"
                "你可以说「继续」让我再试一次，或换一种说法/目标。",
            )

    def _handle_plan_failure(
        self, iid: int, round_no: int, text: str, e: Exception
    ) -> None:
        reason = f"规划失败: {type(e).__name__}: {e}"
        res = self._record_task_failure(
            iid,
            round_no,
            plan_text="",
            ops=[],
            error_text=reason,
        )
        self._after_task_failure(iid, reason, res)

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
                {k: list(v) for k, v in self._task_initial_blocks.items()}
                if self._task_initial_blocks is not None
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
            initial = (
                {k: list(v) for k, v in init0.items()}
                if isinstance(init0, dict)
                else None
            )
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
        elif kind in ("continue", "recover"):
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
                    {k: list(v) for k, v in self._task_initial_blocks.items()}
                    if self._task_initial_blocks is not None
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
                        self._task_status = "failed"
                return
            with self._task_lock:
                self._task_id = iid
                self._task_instruction = text
                if self._spec_obs:
                    items = (
                        (obs_probe.data.get("objects") or {}).get("items")
                        or {}
                    )
                    self._task_initial_blocks = {
                        k: list(v["pos"])
                        for k, v in items.items()
                        if isinstance(v.get("pos"), (list, tuple))
                    }
                else:
                    self._task_initial_blocks = {
                        k: list(v)
                        for k, v in _block_positions_from_obs(
                            obs_probe.data
                        ).items()
                        if v is not None
                    }
                self._task_history = []
                self._task_complete = False
                self._task_status = "running"
                self._task_retries = 0
                self._task_failure = None
                self._task_hold_required = self._needs_hold(text)
                self._round_state = {1: "planning"}
                self._retry_counts = {}
                initial = {
                    k: list(v)
                    for k, v in self._task_initial_blocks.items()
                }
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
            initial, history, round_no, in_progress, mode=self.obs_mode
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
                self._handle_plan_failure(iid, round_no, text, e)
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
        exec_error: str | None = None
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
            exec_error = f"{type(e).__name__}: {e}"
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id} 第{self._current_round}轮) "
                f"执行出错: {exec_error}"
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

        if (
            self._fresh_task
            and plan.ops
            and status in ("done", "in_progress")
        ):
            # 新指令首轮动作已执行：恢复官方判定参与观测与续规划截断
            self._fresh_task = False
        if self._spec_obs:
            blocks = {
                name: [
                    round(float(v), 4)
                    for v in self.sim.get_body_pos(o.body or name)
                ]
                for name, o in self.spec.objects.items()
            }
            cube = blocks.get(self.spec.default_object) or [0.0, 0.0, 0.0]
            success = self._success_now()
            inside = bool(success)  # spec 路径下“在目标内”即官方判定
        else:
            blocks = _block_positions_from_sim(self.sim)
            cube = blocks.get(DEFAULT_BLOCK) or [0.0, 0.0, 0.0]
            inside = cube_in_bin(self.sim)
            success = None
        need_continue = False
        note_done = False
        note_holding = False
        note_max_rounds = False
        failure_payload: tuple[int, int, str, list[dict], str] | None = None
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
                            "blocks_after": blocks,
                            "cube_pos_after": blocks.get(DEFAULT_BLOCK),
                            "time": round(
                                float(self.sim.data.time), 2
                            ),
                        }
                    )
                    if (
                        success is True
                        and plan.status == "in_progress"
                    ):
                        self.log(
                            "[L1] 后端判定任务已成功 "
                            "(check_success=True) → 结束续规划"
                        )
                    elif (
                        success is False and plan.status == "done"
                    ):
                        if (
                            self.official_success
                            and self.success_fn is not None
                        ):
                            # 评测语义：官方判定为准——done 但未成功
                            # → 打回续规划（M2 success_fn=None / 页面
                            # official_success=False 均不触发）
                            self.log(
                                "[L1] 模型输出 status=done 但官方判定"
                                "未成功 (check_success=False) → 打回续规划"
                            )
                            plan.status = "in_progress"
                        else:
                            self.log(
                                "[L1] 模型输出 status=done 但后端判定未成功 "
                                "(check_success=False)，按结束处理"
                            )
                    if (
                        plan.status == "in_progress"
                        and plan.ops
                        and success is not True
                    ):
                        if self._current_round >= self.max_rounds:
                            self.log(
                                f"[L1] 警告: 达到最大轮次 "
                                f"{self.max_rounds}，任务仍未完成，"
                                "停止续规划"
                            )
                            self._errored = True
                            self._task_complete = True
                            self._task_status = "failed"
                            note_max_rounds = True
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
                        if self._task_hold_required and plan.ops:
                            self._task_status = "holding"
                            note_holding = True
                        elif plan.ops:
                            self._task_status = "done"
                            note_done = True
                        else:
                            self._task_status = "done"
                            self._chat(
                                "agent",
                                "本轮没有执行任何动作"
                                + (
                                    f"：{plan.plan}"
                                    if plan.plan
                                    else "。"
                                )
                                + self._scene_brief(),
                            )
                elif status == "error" and not prefetch_retry:
                    failure_payload = (
                        plan.instr_id,
                        plan.round_index or self._current_round,
                        plan.plan,
                        [dict(o) for o in plan.ops],
                        exec_error or "执行失败",
                    )

        if note_done:
            self._chat("agent", "动作已执行完成。" + self._scene_brief())
        if note_holding:
            self._chat(
                "agent",
                "已夹起方块并进入持续夹持监控，我会一直盯着它是否掉落。"
                + self._scene_brief(),
            )
        if note_max_rounds:
            self._chat(
                "agent",
                f"已达到最大轮次 {self.max_rounds}，任务仍未完成，"
                "已停止续规划。",
            )
        if failure_payload is not None:
            iid_f, round_f, plan_text_f, ops_f, err_f = failure_payload
            res_f = self._record_task_failure(
                iid_f,
                round_f,
                plan_text=plan_text_f,
                ops=ops_f,
                error_text=err_f,
            )
            self._after_task_failure(iid_f, err_f, res_f)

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
            f"t={self.sim.data.time:.2f}s | cube_in_bin={inside}"
            + (f" | success={success}" if success is not None else "")
            + f" | blocks={blocks}"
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
            success=success,
            cube=[round(float(v), 4) for v in cube],
            blocks=blocks,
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

    # ---- L3 轻量交互与任务恢复 ------------------------------------
    @staticmethod
    def _needs_hold(text: str) -> bool:
        return bool(
            re.search(
                r"(举起来|举着|拿着|夹住|握住|别让它掉|不要让它掉|"
                r"别掉|不要掉|保持.*(夹|举|拿|握)|"
                r"一直.*(举|拿|夹|握)|持续.*(举|拿|夹|握))",
                str(text or ""),
            )
        )

    def _scene_brief(self) -> str:
        if self._spec_obs:
            return self._scene_brief_spec()
        obs = self.stream.latest()
        if obs is None:
            return "当前暂无观测。"
        data = obs.data
        blocks = _obs_blocks(data)
        robot = data.get("robot") or {}
        hand = [round(float(v), 3) for v in (robot.get("ee_pos") or [])]
        gripper = robot.get("gripper_open")
        gtxt = (
            f"{float(gripper):.2f}" if gripper is not None else "未知"
        )
        parts: list[str] = []
        for key, spec in BLOCK_SPECS.items():
            pos = (blocks.get(key) or {}).get("pos")
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                continue
            pos = [round(float(v), 3) for v in pos]
            in_bin = None
            for bin_key, bin_spec in BIN_SPECS.items():
                if self._block_in_bin_from_obs(data, key, bin_key):
                    in_bin = bin_spec["label"]
                    break
            in_bin_txt = f"在{in_bin}内" if in_bin else "不在箱内"
            on_table = pos[2] <= TABLE_TOP_Z + 0.06
            held = (
                pos[2] > TABLE_TOP_Z + 0.06
                and (gripper is None or float(gripper) < 0.8)
            )
            state = (
                "在桌面上"
                if on_table
                else ("疑似被夹持/举起" if held else "离开桌面")
            )
            parts.append(
                f"{spec['label']}位置={pos}；{in_bin_txt}；{state}"
            )
        body = "；".join(parts) if parts else "没有方块观测"
        return (
            f"{body}；夹爪开合={gtxt}；末端位置={hand}；"
            f"阶段={self._phase}。"
        )

    def _scene_brief_spec(self) -> str:
        """按场景规格生成简报（LIBERO 等注入后端）。"""
        obs = self.stream.latest()
        if obs is None:
            return "当前暂无观测。"
        data = obs.data
        items = ((data.get("objects") or {}).get("items")) or {}
        robot = data.get("robot") or {}
        gripper = robot.get("gripper_open")
        gtxt = f"{float(gripper):.2f}" if gripper is not None else "未知"
        parts: list[str] = []
        for name, o in self.spec.objects.items():
            pos = (items.get(name) or {}).get("pos")
            if not isinstance(pos, (list, tuple)) or len(pos) != 3:
                continue
            p = [round(float(v), 3) for v in pos]
            where = None
            # 优先判定在某个放置目标上/内（按上表面从高到低）
            for rname in sorted(
                self.spec.receptacles,
                key=lambda n: self.spec.receptacles[n].top_z,
                reverse=True,
            ):
                if rname == "table":
                    continue
                if self.spec.object_in_receptacle(p, rname):
                    where = f"在{rname}上/内"
                    break
            if where is None:
                if p[2] > self.spec.table_top_z + 0.06:
                    where = (
                        "被夹持/举起"
                        if gripper is None or float(gripper) < 0.8
                        else "离开桌面"
                    )
                else:
                    where = "在桌面上"
            parts.append(f"{o.label or name}位置={p}；{where}")
        success = data.get("success")
        stxt = {True: "成功", False: "未成功"}.get(success, "未知")
        body = "；".join(parts) if parts else "没有物体观测"
        hand = [round(float(v), 3) for v in (robot.get("ee_pos") or [])]
        return (
            f"{body}；夹爪开合={gtxt}；末端位置={hand}；"
            f"阶段={self._phase}；任务判定={stxt}。"
        )

    def _state_brief(self) -> str:
        with self._task_lock:
            goal = self._task_instruction
            status = self._task_status
            round_no = self._current_round
            retries = self._task_retries
            failure = dict(self._task_failure) if self._task_failure else None
            hist = [
                {
                    "round": h.get("round"),
                    "plan": h.get("plan"),
                    "ops": [o.get("op") for o in h.get("ops", [])],
                    "status": h.get("status"),
                    "error": h.get("error"),
                }
                for h in self._task_history[-5:]
            ]
        lines = [
            f"当前/最近任务: {goal or '无'}",
            f"任务状态: {status}；当前轮次: {round_no}；"
            f"自动重试: {retries}/{self.max_retries}；"
            f"是否需要持续夹持: {'是' if self._task_hold_required else '否'}",
        ]
        if failure:
            lines.append(
                f"最后失败: 第{failure.get('round')}轮 {failure.get('error')}"
            )
        if hist:
            lines.append("最近历史: " + json.dumps(hist, ensure_ascii=False))
        lines.append("真实场景状态: " + self._scene_brief())
        return "\n".join(lines)

    def _answer_conversation(self, text: str) -> None:
        """用真实状态 + 最近对话回答用户提问（不触发动作）。"""
        with self._chat_reply_lock:
            try:
                with self._task_lock:
                    history = [
                        {
                            "role": m.get("role"),
                            "text": m.get("text"),
                        }
                        for m in list(self._chat_history)[-14:]
                    ]
                if self.planner is not None:
                    system = (
                        "你是 AI_Robot 机器人的交互 Agent。请严格依据下面提供的"
                        "真实机器人状态、任务记录和最近对话，用简洁、自然的中文"
                        "回答用户。不要编译或编造状态里没有的信息；不要输出动作"
                        " JSON，也不要假装执行动作。若用户问方块是否掉了/在哪/"
                        "任务是什么，要直接对比真实场景状态作答；若真实状态与"
                        "之前说的不一致，要明确指出并说明可能原因。\n\n"
                        + self._state_brief()
                    )
                    msgs: list[dict] = [
                        {"role": "system", "content": system}
                    ]
                    for m in history:
                        role = (
                            "user" if m.get("role") == "user" else "assistant"
                        )
                        content = str(m.get("text") or "")[:800]
                        if content:
                            msgs.append(
                                {"role": role, "content": content}
                            )
                    res = self.planner.client.chat_text(
                        msgs, max_tokens=400
                    )
                    reply = (res.content or "").strip()
                    if not reply:
                        reply = self._answer_status()
                else:
                    reply = self._answer_status()
            except Exception as e:
                self.log(
                    f"[L3] 对话回复失败: {type(e).__name__}: {e}"
                )
                reply = self._answer_status()
        self._chat("agent", reply)

    def _check_hold(self, t: float) -> None:
        """持续夹持任务监控：所有方块都落回低位时认为被夹持物掉落。"""
        blocks = _block_positions_from_sim(self.sim)
        elevated = [
            k
            for k, pos in blocks.items()
            if float(pos[2]) > TABLE_TOP_Z + 0.06
        ]
        if elevated:
            return
        obs = self.stream.latest()
        gripper = None
        if obs is not None:
            gripper = (obs.data.get("robot") or {}).get("gripper_open")
        with self._task_lock:
            if self._task_status != "holding":
                return
            self._task_status = "failed"
            self._task_complete = True
            self._errored = True
            err = "方块已掉落（当前没有方块被夹持/举起）"
            entry = {
                "round": self._current_round,
                "plan": "持续夹持监控",
                "ops": [],
                "status": "error",
                "error": err,
                "blocks_after": blocks,
                "cube_pos_after": blocks.get(DEFAULT_BLOCK),
                "gripper_open": gripper,
                "time": round(t, 2),
            }
            self._task_history.append(entry)
            self._task_failure = entry
        self.log(
            f"[L3] 检测到方块掉落: blocks={blocks} t={t:.2f}s"
        )
        self._chat(
            "agent",
            "检测到被夹持的方块已经掉落（当前各方块位置 "
            f"{ {k: [round(float(v), 3) for v in pos] for k, pos in blocks.items()} }）。"
            "持续夹持任务失败。你可以说「继续」让我重新抓起。",
        )
        self._emit(
            "hold_failed",
            cube=[round(float(v), 4) for v in blocks.get(DEFAULT_BLOCK, [])],
            blocks=blocks,
        )

    def _answer_status(self) -> str:
        with self._task_lock:
            goal = self._task_instruction
            status = self._task_status
            round_no = self._current_round
            retries = self._task_retries
            failure = dict(self._task_failure) if self._task_failure else None
        tail = " " + self._scene_brief()
        if not goal or status == "idle":
            return "当前还没有任务。" + tail
        if status == "running":
            text = (
                f"正在执行任务「{goal}」，当前第 {round_no} 轮，"
                f"阶段 {self._phase}。"
            )
            if retries:
                text += f" 已自动重试 {retries}/{self.max_retries} 次。"
        elif status == "holding":
            text = f"正在保持夹持：任务「{goal}」，我会持续监控方块是否掉落。"
        elif status == "done":
            text = f"任务「{goal}」已经结束。"
        elif status == "failed":
            err = (failure or {}).get("error") or "未知错误"
            text = (
                f"任务「{goal}」执行失败（{err}）。"
                f"已自动重试 {retries}/{self.max_retries} 次仍未成功。"
                "你可以说「继续」让我再试，或换一种说法/目标。"
            )
        elif status == "stopped":
            err = (failure or {}).get("error")
            text = f"任务「{goal}」已被停止。"
            if err:
                text += f" 停止前最后错误：{err}。"
            text += " 可以说「继续」恢复。"
        elif status == "interrupted":
            text = f"任务「{goal}」被新指令打断了。"
        else:
            text = f"任务「{goal}」状态：{status}。"
        return text + tail

    @staticmethod
    def _answer_help() -> str:
        return (
            "我可以执行自然语言机器人指令（如「把绿色方块放进绿色箱子」、"
            "「把红方块放进蓝箱」），支持红/绿/蓝三个方块和蓝/绿两个箱子；"
            "任务失败时会自动有限次重试；也可以说「继续」恢复失败/停止的任务，"
            "或问「现在到哪了」查看进度。随时输入「停」「停止」可立即中止当前动作。"
        )

    def _resume_current_task(self, user_text: str) -> int:
        with self._task_lock:
            goal = self._task_instruction
            status = self._task_status
            running = (not self._task_complete) and status == "running"
            history_len = len(self._task_history)
        if running:
            self._chat(
                "agent",
                f"任务正在执行中：{goal}。无需「继续」；"
                "如需改目标请直接发送新指令。",
            )
            return self._instruction_id
        if status == "holding":
            self._chat(
                "agent",
                f"当前正在持续夹持任务「{goal}」中，我会继续监控；"
                + self._scene_brief(),
            )
            return self._instruction_id
        if not goal or status == "idle":
            self._chat("agent", "当前没有可以继续的任务，请先告诉我要做什么。")
            return self._instruction_id
        if status == "done":
            self._chat(
                "agent",
                f"上一个任务已经完成：{goal}。如需重新执行，请直接发送任务指令。",
            )
            return self._instruction_id

        self._instruction_id += 1
        iid = self._instruction_id
        if self._initial_id == 0:
            self._initial_id = iid
        self._latest_user_id = iid
        self._has_received_instruction = True
        self._current_instruction = goal
        now = time.perf_counter()
        self._submit_wall[iid] = now
        if len(self._submit_wall) > 20:
            for k in sorted(self._submit_wall)[:-20]:
                self._submit_wall.pop(k, None)
        if self.executor.busy:
            self._interrupt_started_wall = now
        self._current_op = None
        round_no = history_len + 1
        with self._task_lock:
            self._task_id = iid
            self._task_complete = False
            self._task_status = "running"
            self._task_retries = 0
            self._task_hold_required = self._needs_hold(goal)
            self._errored = False
            self._round_state = {round_no: "pending"}
            self._retry_counts = {}
        self.log(
            f"[L3] 指令#{iid}: 继续任务「{goal}」（用户输入: {user_text}）"
        )
        self._emit("instruction", instr_id=iid, text=user_text)
        self._cancel_active_llm()
        self.executor.clear_pending()
        self.executor.request_cancel()
        self._chat(
            "agent",
            f"好的，继续执行未完成的任务：{goal}。"
            "我会结合失败记录和当前状态重新规划。",
        )
        self._enqueue(
            {"kind": "recover", "instr_id": iid, "round": round_no}
        )
        return iid

    # ---- 场景重置 --------------------------------------------------
    def reset_scene(self, timeout: float = 5.0) -> bool:
        """请求在仿真线程安全点重置场景；等待完成（供云端控制通道调用）。"""
        self._reset_ack.clear()
        self._reset_requested.set()
        # 打断正在执行的动作/LLM/预取，让仿真主循环尽快回到安全检查点
        self._cancel_active_llm()
        self.executor.clear_pending()
        self.executor.request_cancel()
        return bool(self._reset_ack.wait(max(0.1, float(timeout))))

    def _perform_scene_reset(self) -> None:
        """在仿真主线程把场景、任务状态和控制器恢复到初始状态。"""
        self._cancel_active_llm()
        self.executor.reset()

        # 清空排队的旧工作项（含过期预取/续规划）
        while True:
            try:
                self._instruction_queue.get_nowait()
            except queue.Empty:
                break
        with self._work_lock:
            self._pending_work = 0

        # 作废旧任务，回到 idle
        with self._task_lock:
            self._instruction_id += 1
            iid = self._instruction_id
            self._latest_user_id = iid
            self._task_id = iid
            self._task_instruction = ""
            self._task_initial_blocks = None
            self._task_history = []
            self._task_complete = True
            self._task_status = "idle"
            self._task_retries = 0
            self._task_failure = None
            self._task_hold_required = False
            self._hold_last_check = 0.0
            self._round_state.clear()
            self._retry_counts.clear()
            self._chat_history.clear()

        self._current_instruction = ""
        self._current_round = 0
        self._current_op = None
        self._last_plan_summary = None
        self._last_plan_end_wall = None
        self._last_plan_end_instr = 0
        self._last_plan_end_round = 0
        self._interrupt_started_wall = None
        self._submit_wall.clear()
        with self._metrics_lock:
            self._metrics = {
                "decision_latency_ms": None,
                "first_action_latency_ms": None,
                "round_gap_ms": None,
                "interrupt_response_ms": None,
                "tokens_total": 0,
                "plans": 0,
            }

        # 仿真与控制器回到 home
        self.sim.reset()
        self.ctrl.reset()
        if self._spec_obs:
            # 后端 reset 会重建 SceneSpec，同步到技能层与规划器
            new_spec = getattr(self.sim, "spec", None)
            if new_spec is not None and new_spec is not self.spec:
                self.spec = new_spec
                self.skill.spec = new_spec
                if self.planner is not None:
                    self.planner.spec = new_spec
        self._phase = "idle"
        self._errored = False
        self._next_obs_t = 0.0
        self._next_img_t = 0.0
        self._next_stream_t = 0.0
        self._next_state_t = 0.0
        self._next_video_t = 0.0
        self._last_jpeg = None
        self._last_img_time = 0.0
        self._vision_frames_buf.clear()

        # 推进一个控制周期，立即产生 home 观测和渲染状态
        self.ctrl.tick(1)
        blocks = _block_positions_from_sim(self.sim)
        cube = blocks.get(DEFAULT_BLOCK) or [0.0, 0.0, 0.0]
        self.log(
            "[L3] 场景已重置: 机器人回到初始位姿，任务状态=idle | "
            f"blocks={blocks} t={self.sim.data.time:.2f}s"
        )
        # 通知服务端/客户端清空对话记录，保持纯初始界面
        self._emit("chat_reset")
        self._emit(
            "scene_reset",
            cube=[round(float(v), 4) for v in cube],
            blocks=blocks,
        )

    def _classify_intent(self, text: str) -> str:
        """优先用大模型做意图分类；不可用或解析失败时回退规则。"""
        if self.planner is not None:
            try:
                res = self.planner.client.chat_text(
                    [
                        {
                            "role": "system",
                            "content": INTENT_SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": str(text)[:1500],
                        },
                    ],
                    max_tokens=80,
                    temperature=0.0,
                    json_mode=True,
                )
                intent = parse_intent_output(res.content)
                if intent is not None:
                    self.log(
                        f"[L3] 意图识别: {intent} | 来源=DeepSeek"
                        f" | 延迟={res.latency:.2f}s"
                    )
                    return intent
                self.log(
                    "[L3] 意图识别输出无法解析，回退规则: "
                    f"{res.content[:120]!r}"
                )
            except Exception as e:
                self.log(
                    "[L3] 意图识别失败，回退规则: "
                    f"{type(e).__name__}: {e}"
                )
        else:
            self.log("[L3] 意图识别: 使用规则兜底（未启用大模型）")
        return classify_intent(text)

    # ---- 外部接口 --------------------------------------------------
    def submit_instruction(
        self, text: str, *, intent: str | None = None
    ) -> int:
        text = str(text).strip()
        if not text:
            raise ValueError("指令不能为空")
        # 先显示用户消息，再做意图分类（大模型调用需要几百毫秒）
        self._chat("user", text)
        if intent is None:
            intent = self._classify_intent(text)
        if intent == "help":
            self._chat("agent", self._answer_help())
            return self._instruction_id
        if intent == "status":
            self._chat("agent", self._answer_status())
            return self._instruction_id
        if intent == "chat":
            # 自然语言提问/追问：不触发动作，结合真实状态异步回答。
            self.log(f"[L3] 对话: {text}")
            threading.Thread(
                target=self._answer_conversation,
                args=(text,),
                name="ai-robot-chat",
                daemon=True,
            ).start()
            return self._instruction_id
        if intent == "control":
            return self.stop_current_task(f"用户指令控制: {text}")
        if intent == "resume":
            return self._resume_current_task(text)

        self._instruction_id += 1
        iid = self._instruction_id
        if self._initial_id == 0:
            self._initial_id = iid
        self._latest_user_id = iid
        self._has_received_instruction = True
        self._current_instruction = text
        self._fresh_task = True  # 新指令开始：上一条的官方 success 不参与
        now = time.perf_counter()
        self._submit_wall[iid] = now
        # 只保留最近 20 条指令的墙钟记录
        if len(self._submit_wall) > 20:
            for k in sorted(self._submit_wall)[:-20]:
                self._submit_wall.pop(k, None)
        if self.executor.busy:
            self._interrupt_started_wall = now
        self._current_op = None
        with self._task_lock:
            if not self._task_complete and self._task_instruction:
                self._task_status = "interrupted"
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
            if self._task_instruction:
                self._task_status = "stopped"
            self._round_state.clear()
        self._current_op = None
        self.log(f"[L3] {reason} (指令#{iid}) → 已停止并保持待命")
        self._emit("stopped", instr_id=iid, reason=reason)
        self._chat(
            "agent",
            "已停止当前任务并保持待命。"
            + (
                f"原任务「{self._task_instruction}」可在需要时说「继续」恢复。"
                if getattr(self, "_task_instruction", "")
                else ""
            ),
        )
        return iid

    @staticmethod
    def _block_in_bin_from_obs(
        data: dict,
        block: str = DEFAULT_BLOCK,
        bin_name: str = DEFAULT_BIN,
    ) -> bool:
        blocks = _obs_blocks(data)
        bins = _obs_bins(data)
        pos = (blocks.get(block) or {}).get("pos")
        binfo = bins.get(bin_name) or {}
        center = binfo.get("center")
        if (
            not isinstance(pos, (list, tuple))
            or len(pos) != 3
            or not isinstance(center, (list, tuple))
            or len(center) < 2
        ):
            return False
        inner = float(binfo.get("inner_half", BIN_HALF - BIN_WALL))
        bx, by = float(center[0]), float(center[1])
        return bool(
            abs(float(pos[0]) - bx) < inner
            and abs(float(pos[1]) - by) < inner
            and TABLE_TOP_Z < float(pos[2]) < TABLE_TOP_Z + 0.12
        )

    @classmethod
    def _cube_in_bin_from_obs(cls, data: dict) -> bool:
        """兼容旧名：红方块是否在蓝箱内。"""
        return cls._block_in_bin_from_obs(data)

    def stats(self) -> dict:
        """供 Web 控制台轮询的线程安全快照。"""
        obs = self.stream.latest()
        with self._task_lock:
            task_complete = self._task_complete
            task_status = self._task_status
            task_retries = self._task_retries
            task_failure = (
                dict(self._task_failure) if self._task_failure else None
            )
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
            "task_status": task_status,
            "task_retries": task_retries,
            "max_retries": self.max_retries,
            "task_error": (
                task_failure.get("error") if task_failure else None
            ),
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
            blocks = _obs_blocks(obs.data)
            block_in_bins = {}
            for block_key in BLOCK_SPECS:
                block_in_bins[block_key] = next(
                    (
                        bin_key
                        for bin_key in BIN_SPECS
                        if self._block_in_bin_from_obs(
                            obs.data, block_key, bin_key
                        )
                    ),
                    None,
                )
            red_pos = (blocks.get(DEFAULT_BLOCK) or {}).get("pos")
            out.update(
                {
                    "robot": obs.data.get("robot"),
                    "objects": obs.data.get("objects"),
                    "blocks": {
                        key: (blocks.get(key) or {}).get("pos")
                        for key in BLOCK_SPECS
                    },
                    "block_in_bins": block_in_bins,
                    "cube_pos": red_pos,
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
            robot = obs.data.get("robot") or {}
            # 仅在未夹持物体且末端高度安全时摆动
            #（image 档无 proprio 状态：不摆动，保守停止）
            if (
                not robot
                or robot.get("gripper_open", 1.0) < 0.8
                or (robot.get("ee_pos") or [0.0, 0.0, 1.0])[2] < 0.34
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
        initial_intent: str | None = None,
        use_stdin: bool = True,
        interrupt_cmd: str | None = None,
        interrupt_after: float = 2.0,
    ) -> bool:
        self._planner_thread.start()
        self.ctrl.tick(1)  # 生成首帧观测（同时录第一帧视频）
        if initial_cmd:
            # initial_intent="command" 可跳过意图分类（评测场景确定性入口）
            self.submit_instruction(initial_cmd, intent=initial_intent)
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
            if self._reset_requested.is_set():
                try:
                    self._perform_scene_reset()
                finally:
                    self._reset_requested.clear()
                    self._reset_ack.set()
                continue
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
        if self._spec_obs:
            blocks = {
                name: [
                    round(float(v), 4)
                    for v in self.sim.get_body_pos(o.body or name)
                ]
                for name, o in self.spec.objects.items()
            }
            return {
                "sim_time": round(float(self.sim.data.time), 2),
                "success": self._success_now(),
                "blocks": blocks,
                "obs_seq": self._obs_seq,
                "rounds": len(self._task_history),
            }
        state = self.sim.get_state()
        blocks = _block_positions_from_sim(self.sim)
        return {
            "sim_time": round(state["time"], 2),
            "cube_pos": [round(float(v), 4) for v in state["cube_pos"]],
            "cube_in_bin": cube_in_bin(self.sim),
            "blocks": blocks,
            "block_in_bins": {
                key: next(
                    (
                        bin_key
                        for bin_key in BIN_SPECS
                        if cube_in_bin(self.sim, key, bin_key)
                    ),
                    None,
                )
                for key in BLOCK_SPECS
            },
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
        "--max-retries",
        type=int,
        default=2,
        help="执行/规划失败后自动重试次数（默认 2）",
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
        max_retries=args.max_retries,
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
