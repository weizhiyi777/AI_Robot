"""本地渲染客户端：订阅云端 ``/ws/render`` 状态流并做帧间插值。"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

PROTOCOL = "ai-robot-render/1"
LogFn = Callable[[str], None]


@dataclass(frozen=True)
class RenderState:
    """云端的一帧场景状态（已解析为 numpy）。"""

    seq: int
    sim_time: float
    qpos: np.ndarray
    qvel: np.ndarray
    phase: str
    round: int
    recv_time: float


@dataclass(frozen=True)
class SampledState:
    """某一渲染时刻的状态：可能是前后两帧 ``qpos`` 插值后的结果。"""

    seq: int
    sim_time: float
    qpos: np.ndarray
    qvel: np.ndarray
    phase: str
    round: int
    alpha: float


class StreamProtocolError(RuntimeError):
    """协议或模型不匹配：重连无法解决，应停止客户端。"""


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """四元数球面插值；兼容 q 与 -q 表示同一旋转。"""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 < 1e-12 or n1 < 1e-12:
        return q1 / n1 if n1 > 1e-12 else q0.copy()
    q0 = q0 / n0
    q1 = q1 / n1
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        n = float(np.linalg.norm(out))
        return out / n if n > 1e-12 else q0
    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_theta
    w1 = math.sin(alpha * theta) / sin_theta
    return w0 * q0 + w1 * q1


def interpolate_qpos(model, a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """线性插值关节角，但对自由关节四元数做 slerp。

    直接把四元数按分量线性插值会使其不再归一化（方块姿态也会不自然），
    所以这里按 ``model.jnt_type`` 找到 free joint 做球面插值。
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if alpha <= 0.0:
        return a.copy()
    if alpha >= 1.0:
        return b.copy()
    q = a + (b - a) * alpha
    for i in range(int(model.njnt)):
        if int(model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_FREE):
            adr = int(model.jnt_qposadr[i]) + 3
            q[adr : adr + 4] = _slerp(
                a[adr : adr + 4], b[adr : adr + 4], alpha
            )
    return q


class StateStream:
    """后台线程订阅 ``/ws/render``，保留最近两帧供渲染线程平滑取样。

    - 断线后按固定间隔自动重连；协议/模型不匹配则置 ``fatal_error``。
    - 只保留最新状态（服务端也是 latest-only），无需消息队列。
    """

    def __init__(
        self,
        url: str,
        *,
        model,
        interpolate: bool = True,
        interp_delay: float = 0.04,
        reconnect_delay: float = 2.0,
        open_timeout: float = 5.0,
        log: LogFn | None = None,
    ):
        self.url = url
        self.model = model
        self.nq = int(model.nq)
        self.nv = int(model.nv)
        self.nbody = int(model.nbody)
        self.ngeom = int(model.ngeom)
        self.interpolate = bool(interpolate)
        self.interp_delay = max(0.0, float(interp_delay))
        self.reconnect_delay = max(0.05, float(reconnect_delay))
        self.open_timeout = float(open_timeout)
        self.log: LogFn = log or (lambda _msg: None)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="ai-robot-render-stream",
            daemon=True,
        )

        self._hello: dict[str, Any] | None = None
        self._state_hz = 0.0
        self._connected = False
        self._status = "starting"
        self._last_error: str | None = None
        self._fatal_error: str | None = None
        self._prev: RenderState | None = None
        self._curr: RenderState | None = None
        self._last_seq: int | None = None
        self._received = 0
        self._dropped = 0
        self._connects = 0
        self._recv_times: deque[float] = deque(maxlen=120)

    # ---- 公开属性 ---------------------------------------------------
    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def fatal_error(self) -> str | None:
        with self._lock:
            return self._fatal_error

    @property
    def hello(self) -> dict[str, Any] | None:
        with self._lock:
            return self._hello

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
        with self._lock:
            self._connected = False
            self._status = "stopped"

    # ---- 后台线程 ---------------------------------------------------
    def _run(self) -> None:
        last_logged_error = ""
        last_logged_at = 0.0
        while not self._stop.is_set():
            with self._lock:
                self._status = "connecting"
            try:
                self._connect_once()
            except StreamProtocolError as exc:
                with self._lock:
                    self._status = "error"
                    self._fatal_error = str(exc)
                    self._last_error = str(exc)
                    self._connected = False
                self.log(f"协议/模型错误，停止重连: {exc}")
                return
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._status = "reconnecting"
                    self._connected = False
                    self._last_error = err
                now = time.monotonic()
                if err != last_logged_error or now - last_logged_at > 15.0:
                    self.log(
                        f"状态流中断: {err}；{self.reconnect_delay:g}s 后重连"
                    )
                    last_logged_error = err
                    last_logged_at = now
            if self._stop.is_set():
                break
            self._stop.wait(self.reconnect_delay)

    def _connect_once(self) -> None:
        from websockets.sync.client import connect

        try:
            with connect(
                self.url,
                open_timeout=self.open_timeout,
                close_timeout=1.0,
                ping_interval=10.0,
                ping_timeout=10.0,
                max_size=1 << 20,
            ) as ws:
                raw = ws.recv(timeout=self.open_timeout)
                try:
                    hello = json.loads(raw)
                except (TypeError, ValueError) as exc:
                    raise StreamProtocolError(
                        f"render_hello 不是合法 JSON: {exc}"
                    ) from exc
                self._handle_hello(hello)

                while not self._stop.is_set():
                    try:
                        raw = ws.recv(timeout=0.5)
                    except TimeoutError:
                        continue
                    try:
                        msg = json.loads(raw)
                    except (TypeError, ValueError) as exc:
                        raise StreamProtocolError(
                            f"render_state 不是合法 JSON: {exc}"
                        ) from exc
                    if not isinstance(msg, dict):
                        continue
                    mtype = msg.get("type")
                    if mtype == "render_state":
                        self._handle_state(msg)
                    # pong / 其它未知消息忽略，留作协议向前兼容
        finally:
            with self._lock:
                self._connected = False

    def _handle_hello(self, msg: Any) -> None:
        if not isinstance(msg, dict) or msg.get("type") != "render_hello":
            raise StreamProtocolError("首条消息不是 render_hello")
        proto = str(msg.get("protocol", ""))
        if proto != PROTOCOL:
            raise StreamProtocolError(
                f"协议不匹配: server={proto!r}, client={PROTOCOL!r}"
            )
        info = msg.get("model")
        if not isinstance(info, dict) or not info:
            # 服务端刚启动、模型尚未就绪时可能为空：当作暂时错误重试。
            raise ConnectionError("云端暂未提供模型信息，稍后重试")
        try:
            nq = int(info["nq"])
            nv = int(info["nv"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConnectionError("render_hello.model 缺少 nq/nv，稍后重试") from exc
        if nq != self.nq or nv != self.nv:
            raise StreamProtocolError(
                f"模型不一致: 云端 nq/nv={nq}/{nv}，本地={self.nq}/{self.nv}"
            )
        for key in ("nbody", "ngeom"):
            got = info.get(key)
            if got is not None and int(got) != getattr(self, key):
                raise StreamProtocolError(
                    f"模型不一致: 云端 {key}={got}，本地={getattr(self, key)}"
                )
        cameras = info.get("cameras")
        if cameras is not None:
            missing = {"front", "wrist"} - set(cameras)
            if missing:
                raise StreamProtocolError(f"云端模型缺少相机: {sorted(missing)}")

        try:
            state_hz = float(msg.get("state_hz") or 0.0)
        except (TypeError, ValueError):
            state_hz = 0.0
        with self._lock:
            self._hello = msg
            self._state_hz = state_hz
            self._connected = True
            self._status = "connected"
            self._last_error = None
            # 重连后的新序号段不跨段插值
            self._prev = None
            self._curr = None
            self._last_seq = None
            self._recv_times.clear()
            self._connects += 1
        self.log(
            f"已连接云端状态流: {self.url} | {proto} | "
            f"nq={nq} nv={nv} | 配置 {state_hz:g} Hz"
        )

    def _handle_state(self, msg: dict[str, Any]) -> None:
        try:
            seq = int(msg["seq"])
            sim_time = float(msg.get("sim_time", 0.0))
            qpos = np.asarray(msg["qpos"], dtype=np.float64)
            qvel = np.asarray(msg["qvel"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise StreamProtocolError(f"render_state 字段非法: {exc}") from exc
        if qpos.shape != (self.nq,):
            raise StreamProtocolError(
                f"render_state qpos 长度 {qpos.shape} != {self.nq}"
            )
        if qvel.shape != (self.nv,):
            raise StreamProtocolError(
                f"render_state qvel 长度 {qvel.shape} != {self.nv}"
            )
        try:
            round_no = int(msg.get("round", 0) or 0)
        except (TypeError, ValueError):
            round_no = 0
        state = RenderState(
            seq=seq,
            sim_time=sim_time,
            qpos=qpos,
            qvel=qvel,
            phase=str(msg.get("phase", "")),
            round=round_no,
            recv_time=time.monotonic(),
        )
        with self._lock:
            if self._last_seq is not None and seq <= self._last_seq:
                return  # 重复/乱序帧直接丢弃
            if self._last_seq is not None and seq > self._last_seq + 1:
                self._dropped += seq - self._last_seq - 1
            self._prev = self._curr
            self._curr = state
            self._last_seq = seq
            self._received += 1
            self._recv_times.append(state.recv_time)

    # ---- 渲染线程取样 -----------------------------------------------
    def sample(self, now: float | None = None) -> SampledState | None:
        """取当前应该渲染的状态；开启插值时是一个滞后 interp_delay 的时点。"""
        if now is None:
            now = time.monotonic()
        with self._lock:
            prev = self._prev
            cur = self._curr
        if cur is None:
            return None
        if not self.interpolate or prev is None:
            return SampledState(
                seq=cur.seq,
                sim_time=cur.sim_time,
                qpos=cur.qpos,
                qvel=cur.qvel,
                phase=cur.phase,
                round=cur.round,
                alpha=1.0,
            )
        span = cur.recv_time - prev.recv_time
        if span <= 1e-6:
            alpha = 1.0
        else:
            target = now - self.interp_delay
            alpha = (target - prev.recv_time) / span
            alpha = max(0.0, min(1.0, alpha))
        if alpha <= 1e-6:
            qpos, qvel, sim_time = prev.qpos, prev.qvel, prev.sim_time
        elif alpha >= 1.0 - 1e-6:
            qpos, qvel, sim_time = cur.qpos, cur.qvel, cur.sim_time
        else:
            qpos = interpolate_qpos(self.model, prev.qpos, cur.qpos, alpha)
            qvel = prev.qvel + (cur.qvel - prev.qvel) * alpha
            sim_time = prev.sim_time + (cur.sim_time - prev.sim_time) * alpha
        return SampledState(
            seq=cur.seq,
            sim_time=float(sim_time),
            qpos=qpos,
            qvel=qvel,
            phase=cur.phase,
            round=cur.round,
            alpha=float(alpha),
        )

    # ---- 给 /api/status 用的统计 ------------------------------------
    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            rate = 0.0
            if len(self._recv_times) >= 2:
                span = self._recv_times[-1] - self._recv_times[0]
                if span > 0:
                    rate = (len(self._recv_times) - 1) / span
            cur = self._curr
            return {
                "url": self.url,
                "connected": self._connected,
                "status": self._status,
                "error": self._last_error,
                "hello": self._hello,
                "state_hz": self._state_hz,
                "seq": self._last_seq,
                "sim_time": cur.sim_time if cur is not None else None,
                "phase": cur.phase if cur is not None else "",
                "round": cur.round if cur is not None else None,
                "state_age_ms": (
                    (now - cur.recv_time) * 1000.0 if cur is not None else None
                ),
                "recv_rate": rate,
                "received": self._received,
                "dropped": self._dropped,
                "connects": self._connects,
                "interpolate": self.interpolate,
                "interp_delay_ms": self.interp_delay * 1000.0,
            }
