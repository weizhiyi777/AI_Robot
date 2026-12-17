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

import numpy as np

from ..sim.env import PandaSim
from ..sim.scene import build_task_model
from ..skills.controller import Interrupted, SkillController
from ..skills.pick_place import PickPlaceSkill, cube_in_bin
from .deepseek import DeepSeekClient, DeepSeekError, DeepSeekPlanner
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
        vision_hz: float = 1.0,
        max_rounds: int = 10,
        video_path=None,
        video_fps: int = 20,
        video_view: str = "both",
        reasoning_effort: str | None = None,
        log=print,
    ):
        self.log = log
        self.vision = vision
        self.obs_hz = max(1.0, float(obs_hz))
        self.vision_hz = max(0.1, float(vision_hz))
        self.max_rounds = max(1, int(max_rounds))

        self.model = build_task_model()
        self.sim = PandaSim(model=self.model)
        self.ctrl = SkillController(self.sim)
        self.skill = PickPlaceSkill(
            self.ctrl, on_event=self._on_skill_event
        )
        self.executor = PlanExecutor(self.ctrl, self.skill, log=log)
        self.stream = ObservationStream()

        # 观测 / 图像 / 视频节流状态
        self._obs_seq = 0
        self._next_obs_t = 0.0
        self._next_img_t = 0.0
        self._last_jpeg: bytes | None = None
        self._phase = "start"
        self._current_instruction = ""
        self._current_round = 0
        self.ctrl.on_tick = self._on_tick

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
                    + (" + front 图像" if vision else "")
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

    # ---- L1 回调（仿真线程） --------------------------------------
    def _on_skill_event(self, phase: str) -> None:
        prefix = f"r{self._current_round} " if self._current_round else ""
        self._phase = f"{prefix}{phase}"
        self.log(
            f"[L1] 阶段: {phase} | t={self.sim.data.time:.2f}s"
            + (f" | 第{self._current_round}轮" if self._current_round else "")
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

    def _on_tick(self, _ctrl) -> None:
        t = float(self.sim.data.time)

        # 视频采样
        if self._video is not None and t + 1e-9 >= self._next_video_t:
            self._capture_video(t)
            self._next_video_t = t + 1.0 / self._video_fps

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
        if self.vision:
            if self._last_jpeg is None or t + 1e-9 >= self._next_img_t:
                frame = self.sim.render(
                    width=640, height=480, camera="front"
                )
                self._last_jpeg = encode_jpeg(frame, quality=70)
                self._next_img_t = t + 1.0 / self.vision_hz
            jpeg = self._last_jpeg

        data = build_observation(self.sim, self.ctrl)
        self._obs_seq += 1
        self.stream.publish(
            Observation(
                seq=self._obs_seq, time=t, data=data, image_jpeg=jpeg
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

    def _handle_work_item(self, item: dict) -> None:
        kind = item["kind"]
        iid = int(item["instr_id"])

        if kind == "continue":
            with self._task_lock:
                if iid != self._task_id or self._task_complete:
                    self.log(f"[L2] 忽略过期续规划 (指令#{iid})")
                    return
                text = self._task_instruction
                initial = (
                    list(self._task_initial_cube)
                    if self._task_initial_cube is not None
                    else None
                )
                history = [dict(h) for h in self._task_history]
            round_no = len(history) + 1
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
            self._errored = True
            with self._task_lock:
                if iid == self._task_id:
                    self._task_complete = True
            return

        context = self._build_context(initial, history, round_no)
        t0 = time.perf_counter()
        try:
            if self.planner is not None:
                plan = self.planner.plan(
                    text,
                    obs.data,
                    image_jpeg=(
                        obs.image_jpeg if self.vision else None
                    ),
                    context=context,
                )
            else:
                plan = mock_plan(text, obs.data)
        except Exception as e:
            self.log(
                f"[L2] 指令#{iid} 第{round_no}轮 规划失败: "
                f"{type(e).__name__}: {e}"
            )
            tail = getattr(e, "reasoning", None)
            if tail:
                t = str(tail).replace("\n", " ")
                self.log(
                    f"[L2] 模型思考尾部: ...{t[-240:]}"
                )
            self._errored = True
            with self._task_lock:
                if iid == self._task_id:
                    self._task_complete = True
            return

        latency = time.perf_counter() - t0
        plan.instruction = text
        plan.latency = latency
        plan.instr_id = iid
        plan.round_index = round_no

        # 若规划期间又来了更新的用户指令，丢弃这份过期计划
        if iid != self._latest_user_id:
            self.log(
                f"[L2] 指令#{iid} 第{round_no}轮 计划已过期"
                "（有更新指令），丢弃"
            )
            return

        source = "DeepSeek" if self.planner is not None else "mock"
        usage = plan.usage or {}
        utxt = ""
        if usage.get("total_tokens") is not None:
            utxt = f" | tokens={usage.get('total_tokens')}"
        self.log(
            f"[L2] 指令#{iid} 第{round_no}轮 规划完成: {plan.plan!r} | "
            f"status={plan.status} | "
            f"ops={[op['op'] for op in plan.ops]} | "
            f"延迟={latency:.2f}s | 观测 seq={obs.seq} "
            f"t={obs.time:.2f}s "
            f"| 图像={'有' if obs.image_jpeg is not None else '无'} "
            f"| 来源={source}{utxt}"
        )
        if self.planner is not None and plan.reasoning:
            r = plan.reasoning.replace("\n", " ")
            self.log(
                f"[L2] reasoning: {r[:160]}"
                + ("..." if len(r) > 160 else "")
            )
        self.executor.submit(plan)

    # ---- 执行（仿真线程） ------------------------------------------
    def _execute_plan(self, plan: Plan) -> str:
        self._current_round = plan.round_index or 1
        first = plan.ops[0]["op"] if plan.ops else "empty"
        self._phase = (
            f"r{self._current_round} v{plan.version} {first}"
        )
        try:
            status = self.executor.execute(plan)
        except Interrupted:
            status = "interrupted"
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id} 第{self._current_round}轮) "
                "被新指令打断 → 已平滑切换"
            )
        except Exception as e:
            status = "error"
            self.log(
                f"[L1] 计划 v{plan.version} "
                f"(指令#{plan.instr_id} 第{self._current_round}轮) "
                f"执行出错: {type(e).__name__}: {e}"
            )
        finally:
            self.executor.finish(plan, status)

        if status == "error":
            self._errored = True

        cube = self.sim.get_body_pos("cube")
        inside = cube_in_bin(self.sim)
        need_continue = False
        with self._task_lock:
            if (
                plan.instr_id == self._task_id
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
                            need_continue = True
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
                elif status == "error":
                    self._task_complete = True

        self._phase = (
            f"r{self._current_round} v{plan.version} {status}"
        )
        self.log(
            f"[L1] 计划 v{plan.version} "
            f"(指令#{plan.instr_id} 第{self._current_round}轮) "
            f"结束: {status} | plan_status={plan.status} | "
            f"t={self.sim.data.time:.2f}s | cube_in_bin={inside} | "
            f"cube={np.round(cube, 4).tolist()}"
            + (" → 继续下一轮规划" if need_continue else "")
        )
        if need_continue:
            self._enqueue(
                {"kind": "continue", "instr_id": plan.instr_id}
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
        self.log(f"[L3] 指令#{iid}: {text}")
        self._enqueue({"kind": "user", "instr_id": iid, "text": text})
        return iid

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
                if self.ctrl.realtime:
                    self.ctrl.tick(1)  # 保持仿真与观测流运行
                else:
                    time.sleep(0.005)
                continue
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
    parser.add_argument("--vision-hz", type=float, default=1.0)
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
