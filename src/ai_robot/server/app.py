"""FastAPI 应用：Web 控制台、WebSocket 双向通道、双路 MJPEG 推流。"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse

from .asr import ASRError, WhisperASR
from .core import AgentSession, ServerConfig

CONSOLE_HTML = Path(__file__).with_name("console.html")


async def _metrics_loop(session: AgentSession) -> None:
    while True:
        await asyncio.sleep(0.5)
        try:
            session.sample_and_broadcast()
        except Exception:
            pass


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or ServerConfig()
    session = AgentSession(cfg)
    asr = WhisperASR(model_name=cfg.asr_model)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        session.start()
        # 若语音模型已就绪，后台预热（首句语音不必等模型加载）
        if asr.available():
            threading.Thread(
                target=asr.warmup, name="ai-robot-asr-warmup", daemon=True
            ).start()
        task = asyncio.create_task(_metrics_loop(session))
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            session.shutdown()

    app = FastAPI(
        title="AI Robot Live Console",
        version="0.4.0",
        lifespan=lifespan,
    )
    app.state.session = session
    app.state.asr = asr

    @app.get("/")
    async def index():
        return FileResponse(str(CONSOLE_HTML))

    @app.get("/api/health")
    async def health():
        return {
            "ok": True,
            "session_done": session._done,
            "asr": asr.status(),
        }

    @app.get("/api/asr/status")
    async def api_asr_status():
        return asr.status()

    @app.post("/api/asr")
    async def api_asr(request: Request):
        """接收浏览器录音字节流（webm/ogg/mp4/wav），返回本地转写文本。"""
        data = await request.body()
        if len(data) < 200:
            return {"ok": False, "error": "录音太短"}
        if len(data) > 25 * 1024 * 1024:
            return {"ok": False, "error": "录音文件过大（上限 25MB）"}
        ctype = request.headers.get("content-type", "").lower()
        if "ogg" in ctype:
            suffix = ".ogg"
        elif "mp4" in ctype or "m4a" in ctype or "aac" in ctype:
            suffix = ".mp4"
        elif "wav" in ctype:
            suffix = ".wav"
        else:
            suffix = ".webm"
        try:
            res = await asyncio.to_thread(
                asr.transcribe_bytes, data, suffix
            )
        except ASRError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {
                "ok": False,
                "error": f"语音识别异常: {type(e).__name__}: {e}",
            }
        text = str(res.get("text", "")).strip()
        if not text:
            return {"ok": False, "error": "没有识别到有效语音，请重试"}
        res["ok"] = True
        session.bus.add_log(
            f"[voice] 语音识别: {text} "
            f"({res.get('elapsed_ms', 0):.0f}ms, "
            f"{res.get('device') or '?'}/{res.get('model', '')})"
        )
        return res

    @app.get("/api/state")
    async def api_state():
        snap = session.snapshot()
        return {"state": snap["state"], "rates": snap["rates"]}

    @app.get("/video/{camera}")
    async def video(camera: str):
        if camera not in ("front", "wrist"):
            raise HTTPException(status_code=404, detail="unknown camera")

        async def gen():
            last_seq = -1
            while True:
                seq, jpeg, _ = session.hub.latest(camera)
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    )
                    yield header + jpeg + b"\r\n"
                else:
                    await asyncio.sleep(0.01)

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        send_lock = asyncio.Lock()

        async def send_json(obj: dict) -> None:
            async with send_lock:
                await ws.send_json(obj)

        q = session.bus.subscribe()

        async def sender() -> None:
            while True:
                try:
                    ev = await asyncio.to_thread(q.get, True, 0.25)
                except queue.Empty:
                    continue
                try:
                    await send_json(ev)
                except Exception:
                    break

        send_task = asyncio.create_task(sender())
        try:
            snap = session.snapshot()
            snap["asr"] = asr.status()
            await send_json(snap)
            while True:
                msg = await ws.receive_json()
                if not isinstance(msg, dict):
                    await send_json(
                        {"type": "ack", "ok": False, "error": "消息必须是对象"}
                    )
                    continue
                mtype = str(msg.get("type", ""))
                if mtype == "instruction":
                    text = str(msg.get("text", "")).strip()
                    try:
                        iid = session.submit_instruction(text)
                    except Exception as e:
                        await send_json(
                            {"type": "ack", "ok": False, "error": str(e)}
                        )
                        continue
                    await send_json(
                        {"type": "ack", "ok": True, "instr_id": iid}
                    )
                elif mtype == "stop":
                    session.stop_current()
                    await send_json(
                        {"type": "ack", "ok": True, "action": "stop"}
                    )
                elif mtype == "snapshot":
                    await send_json(session.snapshot())
                elif mtype == "ping":
                    await send_json({"type": "pong"})
                else:
                    await send_json(
                        {
                            "type": "ack",
                            "ok": False,
                            "error": f"未知消息类型: {mtype}",
                        }
                    )
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            send_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await send_task
            session.bus.unsubscribe(q)

    return app


app = create_app()
