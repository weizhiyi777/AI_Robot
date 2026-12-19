"""本地客户端的云端控制通道。

渲染状态走 ``/ws/render``，指令走云端原有的 ``/ws`` 控制台通道：
本地页面 POST 到本机 HTTP 服务，由这里把 ``instruction`` / ``stop``
发给云端并等待 ack。云端不需要知道请求来自本机页面。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

LogFn = Callable[[str], None]
MAX_INSTRUCTION_CHARS = 4000


class ControlError(RuntimeError):
    """控制通道错误基类。"""


class ControlUnavailable(ControlError):
    """控制通道未连接，或云端当前无法接收指令。"""


class ControlRejected(ControlError):
    """云端明确拒绝了本次请求（ack.ok=false）。"""


class ControlTimeout(ControlError):
    """在超时时间内没有收到云端的 ack。"""


@dataclass(eq=False)
class _Request:
    kind: str
    message: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    ack: dict[str, Any] | None = None
    error: str | None = None
    cancelled: bool = False


class ControlChannel:
    """后台线程维护云端 ``/ws`` 连接，按顺序匹配每条请求的 ack。

    与渲染状态流分开连接，互不阻塞：状态流断线时已有指令仍能执行，
    控制通道重连后也会从云端 snapshot 同步最新日志和会话状态。
    """

    def __init__(
        self,
        url: str,
        *,
        reconnect_delay: float = 2.0,
        open_timeout: float = 5.0,
        log: LogFn | None = None,
        history: int = 120,
    ):
        self.url = url
        self.reconnect_delay = max(0.05, float(reconnect_delay))
        self.open_timeout = float(open_timeout)
        self.log: LogFn = log or (lambda _msg: None)
        self.history = max(10, int(history))

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="ai-robot-control",
            daemon=True,
        )

        self._connected = False
        self._status = "starting"
        self._last_error: str | None = None
        self._connects = 0
        self._session_done = False
        self._last_instr_id: int | None = None
        self._logs: deque[str] = deque(maxlen=self.history)
        self._chat: deque[dict[str, Any]] = deque(maxlen=200)
        self._outbox: deque[_Request] = deque()
        self._inflight: deque[_Request] = deque()

    # ---- 公开状态 ---------------------------------------------------
    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    # ---- 生命周期 ---------------------------------------------------
    def start(self) -> None:
        if self._thread.is_alive():
            return
        self._stop.clear()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._fail_pending("控制通道已停止")
        with self._lock:
            self._connected = False
            self._status = "stopped"

    # ---- 供本地 HTTP API 调用 ---------------------------------------
    def send_instruction(self, text: str, timeout: float = 10.0) -> int:
        """发送一条自然语言指令，等待云端 ack 并返回其 ``instr_id``。"""
        if not isinstance(text, str):
            raise ValueError("指令必须是文本")
        text = text.strip()
        if not text:
            raise ValueError("指令不能为空")
        if len(text) > MAX_INSTRUCTION_CHARS:
            raise ValueError(f"指令过长（上限 {MAX_INSTRUCTION_CHARS} 字）")
        ack = self._submit(
            "instruction",
            {"type": "instruction", "text": text},
            timeout=timeout,
        )
        try:
            return int(ack["instr_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ControlRejected("云端 ack 缺少合法的 instr_id") from exc

    def stop_task(self, timeout: float = 10.0) -> None:
        """请求云端立即停止当前动作并回到待命。"""
        self._submit("stop", {"type": "stop"}, timeout=timeout)

    def reset_scene(self, timeout: float = 10.0) -> None:
        """请求云端把方块和机械臂重置回场景初始位置。"""
        self._submit("reset", {"type": "reset"}, timeout=timeout)

    def _submit(
        self, kind: str, message: dict[str, Any], *, timeout: float
    ) -> dict[str, Any]:
        req = _Request(kind=kind, message=message)
        with self._lock:
            if self._stop.is_set():
                raise ControlUnavailable("控制通道已停止")
            if not self._connected:
                raise ControlUnavailable(
                    "云端控制通道尚未连接，请确认 SSH 隧道与云端 server 已启动"
                )
            if self._session_done:
                raise ControlUnavailable(
                    "云端仿真会话已结束，请重启云端 server 后再发送指令"
                )
            self._outbox.append(req)

        if not req.event.wait(max(0.1, float(timeout))):
            # 还没发出去就从队列撤回；已经发出的请求只能等它的 ack 归位，
            # 保持 _inflight 的 FIFO，避免后续请求错配 ack。
            with self._lock:
                req.cancelled = True
                try:
                    self._outbox.remove(req)
                except ValueError:
                    pass
            if not req.event.is_set():
                raise ControlTimeout("等待云端确认超时，请查看云端日志确认是否已送达")
        return self._finish(req)

    @staticmethod
    def _finish(req: _Request) -> dict[str, Any]:
        if req.error:
            raise ControlUnavailable(req.error)
        ack = req.ack or {}
        if not ack.get("ok"):
            raise ControlRejected(str(ack.get("error") or "云端拒绝了请求"))
        return ack

    # ---- 后台连接与收发 ---------------------------------------------
    def _run(self) -> None:
        last_logged_error = ""
        last_logged_at = 0.0
        while not self._stop.is_set():
            with self._lock:
                if self._status == "starting":
                    self._status = "connecting"
            try:
                self._connect_once()
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._status = "reconnecting"
                    self._last_error = err
                now = time.monotonic()
                if err != last_logged_error or now - last_logged_at > 15.0:
                    self.log(
                        f"控制通道中断: {err}；{self.reconnect_delay:g}s 后重连"
                    )
                    last_logged_error = err
                    last_logged_at = now
            finally:
                with self._lock:
                    self._connected = False
                self._fail_pending("与云端的控制连接已断开")
            if self._stop.is_set():
                break
            self._stop.wait(self.reconnect_delay)
        with self._lock:
            self._connected = False
            self._status = "stopped"

    def _connect_once(self) -> None:
        from websockets.sync.client import connect

        with connect(
            self.url,
            open_timeout=self.open_timeout,
            close_timeout=1.0,
            ping_interval=10.0,
            ping_timeout=10.0,
            max_size=4 << 20,
        ) as ws:
            with self._lock:
                self._connected = True
                self._status = "connected"
                self._last_error = None
                self._connects += 1
            self.log(f"控制通道已连接: {self.url}")

            while not self._stop.is_set():
                self._flush_outbox(ws)
                try:
                    raw = ws.recv(timeout=0.05)
                except TimeoutError:
                    continue
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue  # 控制协议非强类型，坏消息忽略即可
                if isinstance(msg, dict):
                    self._handle_message(msg)

    def _flush_outbox(self, ws) -> None:
        while True:
            req: _Request | None = None
            with self._lock:
                if not self._outbox:
                    return
                req = self._outbox.popleft()
                if req.cancelled:
                    continue
                # 先登记再发送；ack 按该连接的发送顺序返回。
                self._inflight.append(req)
            try:
                ws.send(json.dumps(req.message, ensure_ascii=False))
            except Exception:
                with self._lock:
                    req.error = "发送失败：与云端的控制连接已断开"
                raise

    def _handle_message(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type", ""))
        if mtype == "ack":
            self._handle_ack(msg)
        elif mtype == "snapshot":
            self._handle_snapshot(msg)
        elif mtype == "log":
            text = msg.get("text")
            if text is not None:
                with self._lock:
                    self._logs.append(str(text))
        elif mtype == "event":
            kind = msg.get("kind")
            if kind == "session_end":
                with self._lock:
                    self._session_done = True
            elif kind == "chat_reset":
                with self._lock:
                    self._chat.clear()
            elif kind == "chat":
                item = {
                    "role": str(msg.get("role", "agent")),
                    "text": str(msg.get("text", "")),
                    "sim_time": msg.get("sim_time"),
                    "wall_time": msg.get("wall_time"),
                }
                with self._lock:
                    self._chat.append(item)

    def _handle_snapshot(self, msg: dict[str, Any]) -> None:
        with self._lock:
            self._session_done = bool(msg.get("session_done"))
            logs = msg.get("logs")
            if isinstance(logs, list):
                self._logs.clear()
                for line in logs[-self.history :]:
                    self._logs.append(str(line))
            chat = msg.get("chat")
            if isinstance(chat, list):
                self._chat.clear()
                for item in chat[-200:]:
                    if isinstance(item, dict):
                        self._chat.append(dict(item))

    def _handle_ack(self, msg: dict[str, Any]) -> None:
        req: _Request | None = None
        with self._lock:
            if self._inflight:
                req = self._inflight.popleft()
                req.ack = msg
                if req.kind == "instruction" and msg.get("ok"):
                    try:
                        self._last_instr_id = int(msg["instr_id"])
                    except (KeyError, TypeError, ValueError):
                        pass
        if req is not None:
            req.event.set()

    def _fail_pending(self, error: str) -> None:
        pending: list[_Request]
        with self._lock:
            pending = list(self._outbox) + list(self._inflight)
            self._outbox.clear()
            self._inflight.clear()
        for req in pending:
            req.error = error
            req.event.set()

    # ---- 给 /api/status 用 ------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "url": self.url,
                "connected": self._connected,
                "status": self._status,
                "error": self._last_error,
                "connects": self._connects,
                "session_done": self._session_done,
                "last_instr_id": self._last_instr_id,
                "logs": list(self._logs),
                "chat": [dict(m) for m in self._chat],
            }
