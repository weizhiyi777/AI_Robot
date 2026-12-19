"""本地 HTTP 页面服务：把本地渲染的最新帧提供给浏览器。"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from .control import (
    ControlRejected,
    ControlTimeout,
    ControlUnavailable,
)

CAMERAS = ("front", "wrist")
_PAGE = Path(__file__).with_name("page.html").read_bytes()
_MAX_BODY_BYTES = 64 * 1024
_MAX_ASR_BODY_BYTES = 25 * 1024 * 1024


class AsrProxyError(RuntimeError):
    """云端 ASR 不可用或返回异常。"""


class AsrProxy:
    """把本地页面的语音请求转发到云端 /api/asr（复用云端 faster-whisper）。"""

    def __init__(self, base_url: str, *, timeout: float = 30.0):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self._lock = threading.Lock()

    def _url(self, path: str) -> str:
        return self.base_url + path

    @staticmethod
    def _decode(raw: bytes) -> dict[str, Any]:
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise AsrProxyError("云端 ASR 返回了非 JSON 响应") from exc
        if not isinstance(data, dict):
            raise AsrProxyError("云端 ASR 响应格式异常")
        return data

    def status(self) -> dict[str, Any]:
        req = urllib.request.Request(self._url("/api/asr/status"), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout)) as resp:
                return self._decode(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise AsrProxyError(f"HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise AsrProxyError(
                f"无法连接云端 ASR: {type(exc).__name__}: {exc}"
            ) from exc

    def transcribe(
        self, data: bytes, content_type: str = "audio/webm"
    ) -> dict[str, Any]:
        if len(data) < 200:
            return {"ok": False, "error": "录音太短"}
        if len(data) > _MAX_ASR_BODY_BYTES:
            return {"ok": False, "error": "录音文件过大（上限 25MB）"}
        req = urllib.request.Request(
            self._url("/api/asr"),
            data=data,
            headers={"Content-Type": content_type or "audio/webm"},
            method="POST",
        )
        try:
            # 同一时刻只让一条转写占用连接；连续语音时后续句子排队。
            with self._lock:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return self._decode(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise AsrProxyError(f"HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise AsrProxyError(
                f"云端语音识别失败: {type(exc).__name__}: {exc}"
            ) from exc


class _HTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)


class FrameHub:
    """每个相机只保存最新一帧 JPEG，浏览器按帧序号拉取（无积压）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: dict[str, dict[str, Any] | None] = {
            cam: None for cam in CAMERAS
        }
        self._published = 0

    def publish(
        self,
        camera: str,
        jpeg: bytes,
        *,
        state_seq: int,
        sim_time: float,
        alpha: float,
    ) -> int:
        with self._lock:
            old = self._frames.get(camera)
            seq = 1 if old is None else int(old["seq"]) + 1
            self._frames[camera] = {
                "seq": seq,
                "jpeg": jpeg,
                "state_seq": int(state_seq),
                "sim_time": float(sim_time),
                "alpha": float(alpha),
                "wall_time": time.time(),
            }
            self._published += 1
            return seq

    def latest(self, camera: str) -> dict[str, Any] | None:
        with self._lock:
            frame = self._frames.get(camera)
            return dict(frame) if frame is not None else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "published": self._published,
                "frames": {
                    cam: (
                        int(f["seq"]) if f is not None else 0
                    )
                    for cam, f in self._frames.items()
                },
            }


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def handle_error(self, request, client_address) -> None:
        # 浏览器刷新/关闭连接时很常见，不打印 traceback。
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _make_handler(
    hub: FrameHub,
    status_provider: Callable[[], dict[str, Any]],
    controller: Any = None,
    asr_proxy: AsrProxy | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args) -> None:  # 不刷访问日志
            return

        def _send(
            self,
            code: int,
            content_type: str | None,
            body: bytes = b"",
            headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(code)
                if content_type:
                    self.send_header("Content-Type", content_type)
                # 204 不能带 Content-Length / body（RFC 7230）。
                if code not in (204, 304):
                    self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                if headers:
                    for key, value in headers.items():
                        self.send_header(key, value)
                self.end_headers()
                if body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(code, "application/json; charset=utf-8", body)

        def do_GET(self) -> None:
            try:
                self._route()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self._send(500, "text/plain; charset=utf-8", b"internal error")

        def _route(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", _PAGE)
            elif path == "/api/status":
                try:
                    payload = status_provider()
                except Exception as exc:
                    payload = {"error": f"status unavailable: {exc}"}
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", body)
            elif path.startswith("/frame/"):
                camera = path[len("/frame/") :]
                if camera not in CAMERAS:
                    self._send(404, "text/plain; charset=utf-8", b"unknown camera")
                    return
                qs = parse_qs(parsed.query)
                try:
                    since = int(qs.get("since", ["-1"])[0])
                except (TypeError, ValueError):
                    since = -1
                frame = hub.latest(camera)
                if frame is None:
                    self._send(
                        503,
                        "application/json; charset=utf-8",
                        b'{"error":"no frame yet"}',
                    )
                    return
                headers = {
                    "X-Frame-Seq": str(frame["seq"]),
                    "X-State-Seq": str(frame["state_seq"]),
                }
                if since == frame["seq"]:
                    self._send(204, None, b"", headers)
                else:
                    self._send(200, "image/jpeg", frame["jpeg"], headers)
            elif path == "/api/asr/status":
                if asr_proxy is None:
                    self._send_json(503, {"ok": False, "error": "语音代理未配置"})
                    return
                try:
                    self._send_json(200, asr_proxy.status())
                except AsrProxyError as exc:
                    self._send_json(502, {"ok": False, "error": str(exc)})
            elif path == "/favicon.ico":
                self._send(204, None)
            else:
                self._send(404, "text/plain; charset=utf-8", b"not found")

        def do_POST(self) -> None:
            try:
                if urlparse(self.path).path == "/api/asr":
                    self._handle_asr()
                else:
                    self._handle_post()
            except _HTTPError as exc:
                # 出错时请求体可能未消费，避免把残留字节当成下一个请求。
                self.close_connection = True
                self._send_json(exc.status, {"ok": False, "error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.close_connection = True
                self._send_json(
                    500,
                    {
                        "ok": False,
                        "error": f"internal error: {type(exc).__name__}: {exc}",
                    },
                )

        def _read_json(self, *, allow_empty: bool = False) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError as exc:
                raise _HTTPError(400, "Content-Length 非法") from exc
            if length < 0:
                raise _HTTPError(400, "Content-Length 非法")
            if length > _MAX_BODY_BYTES:
                raise _HTTPError(413, "请求体过大")
            if length == 0:
                if allow_empty:
                    return {}
                raise _HTTPError(400, "请求体不能为空")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise _HTTPError(400, "请求体不是合法的 JSON") from exc
            if not isinstance(data, dict):
                raise _HTTPError(400, "请求体必须是 JSON 对象")
            return data

        def _call_control(self, action: Callable[[], Any]) -> Any:
            try:
                return action()
            except ValueError as exc:
                raise _HTTPError(400, str(exc)) from exc
            except ControlTimeout as exc:
                raise _HTTPError(504, str(exc)) from exc
            except ControlUnavailable as exc:
                raise _HTTPError(503, str(exc)) from exc
            except ControlRejected as exc:
                raise _HTTPError(409, str(exc)) from exc

        def _handle_asr(self) -> None:
            if asr_proxy is None:
                raise _HTTPError(503, "语音代理未配置")
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError as exc:
                raise _HTTPError(400, "Content-Length 非法") from exc
            if length <= 0:
                raise _HTTPError(400, "录音为空")
            if length > _MAX_ASR_BODY_BYTES:
                self.close_connection = True
                raise _HTTPError(413, "录音文件过大（上限 25MB）")
            data = self.rfile.read(length)
            ctype = (self.headers.get("Content-Type") or "audio/webm").strip()
            try:
                result = asr_proxy.transcribe(data, ctype)
            except AsrProxyError as exc:
                self._send_json(502, {"ok": False, "error": str(exc)})
                return
            self._send_json(200, result)

        def _handle_post(self) -> None:
            path = urlparse(self.path).path
            if path not in ("/api/instruction", "/api/stop", "/api/reset"):
                raise _HTTPError(404, "not found")
            if controller is None:
                raise _HTTPError(503, "本地 Client 未启用云端控制通道")
            if path == "/api/instruction":
                data = self._read_json()
                text = data.get("text")
                if not isinstance(text, str):
                    raise _HTTPError(400, "text 必须是字符串")
                instr_id = self._call_control(
                    lambda: controller.send_instruction(text)
                )
                self._send_json(200, {"ok": True, "instr_id": instr_id})
            elif path == "/api/reset":
                self._read_json(allow_empty=True)
                self._call_control(controller.reset_scene)
                self._send_json(200, {"ok": True, "action": "reset"})
            else:
                self._read_json(allow_empty=True)
                self._call_control(controller.stop_task)
                self._send_json(200, {"ok": True, "action": "stop"})

    return Handler


class LocalWebServer:
    """本地页面服务（默认只监听 127.0.0.1，不需要公网端口）。"""

    def __init__(
        self,
        hub: FrameHub,
        status_provider: Callable[[], dict[str, Any]],
        host: str = "127.0.0.1",
        port: int = 8090,
        controller: Any = None,
        asr_proxy: AsrProxy | None = None,
    ):
        self.hub = hub
        self.status_provider = status_provider
        self.host = host
        self.port = int(port)
        self.controller = controller
        self.asr_proxy = asr_proxy
        self.bound_port: int | None = None
        self._httpd: _HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = self.host
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        return f"http://{host}:{self.bound_port or self.port}/"

    def start(self) -> None:
        handler = _make_handler(
            self.hub,
            self.status_provider,
            self.controller,
            self.asr_proxy,
        )
        self._httpd = _HTTPServer((self.host, self.port), handler)
        self.bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="ai-robot-render-web",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
