"""控制台后端核心：事件总线、视频帧缓存、仿真会话与指标采样。"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

from ..planner.agent import PlannerAgent
from ..sim.gpu_render import gpu_render_enabled, render_backend


class EventBus:
    """线程安全事件总线：向所有 WebSocket 订阅者广播，并保留最近日志。"""

    def __init__(self, max_logs: int = 300):
        self._lock = threading.Lock()
        self._subs: set[queue.Queue] = set()
        self._logs: deque[str] = deque(maxlen=max_logs)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=1000)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subs.discard(q)

    def publish(self, event: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    def add_log(self, text: str) -> None:
        with self._lock:
            self._logs.append(text)
        self.publish({"type": "log", "text": text})

    def logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)


class VideoHub:
    """保存 front / wrist 最新一帧 JPEG，供多个 MJPEG 客户端读取。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: dict[str, bytes | None] = {
            "front": None,
            "wrist": None,
        }
        self._seq: dict[str, int] = {"front": 0, "wrist": 0}
        self._sim_t: dict[str, float] = {"front": 0.0, "wrist": 0.0}

    def publish(self, camera: str, jpeg: bytes, sim_t: float) -> None:
        if camera not in self._frames:
            return
        with self._lock:
            # 仿真画面静止时逐帧内容完全相同：去重后不递增序号，
            # 让 MJPEG / 按帧拉取都不必重复传输同一张图。
            if self._frames[camera] == jpeg:
                return
            self._frames[camera] = jpeg
            self._seq[camera] += 1
            self._sim_t[camera] = float(sim_t)

    def latest(self, camera: str) -> tuple[int, bytes | None, float]:
        with self._lock:
            return (
                self._seq.get(camera, 0),
                self._frames.get(camera),
                self._sim_t.get(camera, 0.0),
            )


@dataclass
class ServerConfig:
    initial_cmd: str | None = None
    mock: bool = False
    vision: bool = False
    vision_hz: float = 3.0
    vision_frames: int = 2
    max_rounds: int = 10
    # LIBERO 场景注入（None = 原 M2 场景）
    suite: str | None = None
    task: int = 0
    init_state: int = 0
    max_retries: int = 2
    reasoning_effort: str | None = None
    # None = 自动：GPU 渲染默认 15 FPS，CPU 渲染默认 4 FPS
    stream_fps: float | None = None
    stream_width: int = 1280
    stream_height: int = 960
    # 是否在服务端渲染并推流 JPEG；本地渲染客户端模式下可关掉
    stream_enabled: bool = True
    # 面向本地渲染客户端的场景状态推送频率（Hz）
    state_hz: float = 30.0
    realtime: bool = True
    asr_model: str = "medium"


class AgentSession:
    """一个仿真会话：后台线程跑 PlannerAgent，同时对外提供事件/视频/指标。"""

    _RATE_KEYS = (
        "obs_seq",
        "control_ticks",
        "vision_captures",
        "stream_frames",
        "sim_time",
    )

    def __init__(self, config: ServerConfig):
        self.config = config
        self.bus = EventBus()
        self.hub = VideoHub()
        self.agent: PlannerAgent | None = None
        self._thread: threading.Thread | None = None
        self._done = False
        self._chat: deque[dict] = deque(maxlen=200)
        self._render_lock = threading.Lock()
        self._render_seq = 0
        self._render_state: dict | None = None
        self._rate_lock = threading.Lock()
        self._rate_last: float | None = None
        self._rate_prev: dict[str, float] = {}
        self._rates: dict[str, float] = {
            "obs_hz": 0.0,
            "control_hz": 0.0,
            "vision_hz": 0.0,
            "stream_fps": 0.0,
            "sim_rate": 0.0,
        }
        if config.stream_fps is not None:
            self.stream_fps = float(config.stream_fps)
        else:
            self.stream_fps = 15.0 if gpu_render_enabled() else 4.0

    # ---- 生命周期 -------------------------------------------------
    def start(self) -> None:
        if self.agent is not None:
            return
        cfg = self.config
        # LIBERO 场景：注入 backend/controller/spec（P2 注入点）
        suite_kwargs: dict = {}
        if cfg.suite:
            from ..libero.backend import LiberoBackend
            from ..libero.controller import LiberoController
            from ..planner.deepseek import build_system_prompt

            backend = LiberoBackend(cfg.suite, cfg.task, cfg.init_state)
            controller = LiberoController(backend)
            suite_kwargs = {
                "backend": backend,
                "controller": controller,
                "spec": backend.spec,
                "success_fn": backend.check_success,
                "system_prompt": build_system_prompt(backend.spec),
                # 页面可发任意指令：官方判定与指令不对齐，不参与
                "official_success": False,
            }
            self._log(
                f"[server] LIBERO 场景: {cfg.suite} task={cfg.task} "
                f"episode={cfg.init_state} | {backend.instruction}"
            )
        self.agent = PlannerAgent(
            use_llm=not cfg.mock,
            vision=cfg.vision,
            obs_hz=10.0,
            vision_hz=cfg.vision_hz,
            vision_frames=cfg.vision_frames,
            max_rounds=cfg.max_rounds,
            max_retries=cfg.max_retries,
            reasoning_effort=cfg.reasoning_effort,
            log=self._log,
            event_cb=self._on_event,
            stream_cb=self._on_frame if cfg.stream_enabled else None,
            stream_hz=self.stream_fps,
            stream_size=(cfg.stream_width, cfg.stream_height),
            state_cb=self._on_render_state,
            state_hz=cfg.state_hz,
            **suite_kwargs,
        )
        self.agent.ctrl.set_realtime(cfg.realtime)
        # 软件渲染下关闭阴影给推流留预算；GPU 渲染保留阴影提升画面质量
        if render_backend() != "nvidia-egl":
            self.agent.sim.set_shadows(False)
        self._thread = threading.Thread(
            target=self._run,
            name="ai-robot-sim",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        assert self.agent is not None
        try:
            self.agent.run(
                interactive=True,
                initial_cmd=self.config.initial_cmd,
                use_stdin=False,
            )
        except Exception as e:
            self._log(
                f"[server] 仿真线程异常退出: {type(e).__name__}: {e}\n"
                + traceback.format_exc()
            )
        finally:
            self._done = True
            self.bus.publish(
                {
                    "type": "event",
                    "kind": "session_end",
                    "ok": not bool(getattr(self.agent, "_errored", False)),
                }
            )

    def shutdown(self) -> None:
        if self.agent is not None:
            try:
                self.agent.request_stop(interrupt=True)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.agent is not None:
            try:
                self.agent.sim.close()
            except Exception:
                pass

    # ---- 回调 -----------------------------------------------------
    def _log(self, text: str) -> None:
        print(text, flush=True)
        self.bus.add_log(text)

    def _on_event(self, event: dict) -> None:
        kind = event.get("kind")
        if kind == "chat_reset":
            self._chat.clear()
        elif kind == "chat":
            self._chat.append(
                {
                    "role": str(event.get("role", "agent")),
                    "text": str(event.get("text", "")),
                    "sim_time": event.get("sim_time"),
                    "wall_time": event.get("wall_time"),
                }
            )
        self.bus.publish(event)

    def _on_frame(self, camera: str, jpeg: bytes, sim_t: float) -> None:
        self.hub.publish(camera, jpeg, sim_t)

    def _on_render_state(self, state: dict) -> None:
        with self._render_lock:
            self._render_seq += 1
            snap = dict(state)
            snap["seq"] = self._render_seq
            snap["wall_time"] = round(time.time(), 3)
            self._render_state = snap

    def latest_render_state(self) -> tuple[int, dict | None]:
        with self._render_lock:
            return self._render_seq, self._render_state

    # ---- 外部操作 -------------------------------------------------
    def submit_instruction(self, text: str) -> int:
        if self.agent is None or self._done:
            raise RuntimeError("仿真会话未运行")
        text = str(text).strip()
        if not text:
            raise ValueError("指令不能为空")
        return self.agent.submit_instruction(text)

    def stop_current(self) -> None:
        if self.agent is None or self._done:
            return
        self.agent.stop_current_task("手动停止")

    def reset_scene(self, timeout: float = 5.0) -> None:
        """将仿真场景重置到初始状态（不重启进程、不中断状态流）。"""
        if self.agent is None or self._done:
            raise RuntimeError("仿真会话未运行")
        if not self.agent.reset_scene(timeout=timeout):
            raise RuntimeError("重置场景超时") 
        # 清掉旧缓存画面，避免控制台短暂显示重置前最后一帧
        with self.hub._lock:
            for cam in self.hub._frames:
                self.hub._frames[cam] = None

    # ---- 状态与指标 -----------------------------------------------
    def raw_stats(self) -> dict:
        if self.agent is None:
            return {"sim_time": 0.0, "metrics": {}}
        return self.agent.stats()

    def sample_and_broadcast(self) -> dict:
        """采样一次指标并广播 state（由后台定时任务每 ~0.5s 调用）。"""
        st = self.raw_stats()
        now = time.perf_counter()
        with self._rate_lock:
            if self._rate_last is not None:
                dt = now - self._rate_last
                if dt > 1e-6:
                    prev = self._rate_prev
                    self._rates = {
                        "obs_hz": round(
                            (st.get("obs_seq", 0) - prev.get("obs_seq", 0))
                            / dt,
                            1,
                        ),
                        "control_hz": round(
                            (
                                st.get("control_ticks", 0)
                                - prev.get("control_ticks", 0)
                            )
                            / dt,
                            1,
                        ),
                        "vision_hz": round(
                            (
                                st.get("vision_captures", 0)
                                - prev.get("vision_captures", 0)
                            )
                            / dt,
                            1,
                        ),
                        "stream_fps": round(
                            (
                                st.get("stream_frames", 0)
                                - prev.get("stream_frames", 0)
                            )
                            / dt,
                            1,
                        ),
                        "sim_rate": round(
                            (
                                st.get("sim_time", 0.0)
                                - prev.get("sim_time", 0.0)
                            )
                            / dt,
                            2,
                        ),
                    }
            self._rate_last = now
            self._rate_prev = {
                k: st.get(k, 0.0) for k in self._RATE_KEYS
            }
            rates = dict(self._rates)
        payload = {
            "type": "state",
            "state": st,
            "rates": rates,
            "wall_time": round(time.time(), 3),
        }
        self.bus.publish(payload)
        return payload

    def snapshot(self) -> dict:
        st = self.raw_stats()
        with self._rate_lock:
            rates = dict(self._rates)
        cfg = self.config
        return {
            "type": "snapshot",
            "state": st,
            "rates": rates,
            "logs": self.bus.logs(),
            "chat": list(self._chat),
            "session_done": self._done,
            "config": {
                "mock": cfg.mock,
                "vision": cfg.vision,
                "vision_hz": cfg.vision_hz,
                "vision_frames": cfg.vision_frames,
                "max_rounds": cfg.max_rounds,
                "max_retries": cfg.max_retries,
                "stream_fps": self.stream_fps,
                "stream_enabled": cfg.stream_enabled,
                "state_hz": cfg.state_hz,
                "stream_width": cfg.stream_width,
                "stream_height": cfg.stream_height,
                "render_backend": render_backend(),
                "asr_model": cfg.asr_model,
                "video": {
                    "front": "/video/front",
                    "wrist": "/video/wrist",
                },
                "render_ws": "/ws/render",
            },
        }
