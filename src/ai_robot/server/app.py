"""FastAPI 应用：Web 控制台、WebSocket 双向通道、双路 MJPEG 推流。"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse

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

    @app.get("/api/render/state")
    async def api_render_state():
        """最新一份本地渲染状态（无图像，供调试/简单客户端轮询）。"""
        seq, state = session.latest_render_state()
        if state is None:
            raise HTTPException(status_code=503, detail="no render state yet")
        return {"seq": seq, **{k: v for k, v in state.items() if k != "seq"}}

    def _render_model_info() -> dict:
        agent = session.agent
        if agent is None:
            return {}
        try:
            model = agent.sim.model
            return {
                "builder": "ai_robot.sim.scene.build_task_model",
                "scene_path": str(agent.sim.scene_path)
                if agent.sim.scene_path
                else None,
                "nq": int(model.nq),
                "nv": int(model.nv),
                "nbody": int(model.nbody),
                "ngeom": int(model.ngeom),
                "cameras": ["front", "wrist"],
            }
        except Exception:
            return {}

    @app.websocket("/ws/render")
    async def ws_render(ws: WebSocket):
        """向本地渲染客户端推送场景状态（不含图像，只保留最新一份）。"""
        await ws.accept()
        send_lock = asyncio.Lock()

        async def send_json(obj: dict) -> None:
            async with send_lock:
                await ws.send_json(obj)

        await send_json(
            {
                "type": "render_hello",
                "protocol": "ai-robot-render/1",
                "model": _render_model_info(),
                "state_hz": float(cfg.state_hz),
                "render_hint": {
                    "width": int(cfg.stream_width),
                    "height": int(cfg.stream_height),
                    "fps": 30,
                    "shadows": True,
                    "jpeg_quality": 75,
                },
            }
        )

        hz = max(1.0, min(120.0, float(cfg.state_hz)))

        async def sender() -> None:
            last_seq = -1
            last_sent = 0.0
            loop = asyncio.get_running_loop()
            while True:
                seq, st = session.latest_render_state()
                now = loop.time()
                interval = 1.0 / hz
                if (
                    st is not None
                    and seq != last_seq
                    and now - last_sent >= interval
                ):
                    await send_json(st)
                    last_seq = seq
                    last_sent = now
                else:
                    await asyncio.sleep(0.004)

        try:
            sender_task = asyncio.create_task(sender())
            try:
                while True:
                    msg = await ws.receive_json()
                    if not isinstance(msg, dict):
                        continue
                    mtype = str(msg.get("type", ""))
                    if mtype == "ping":
                        await send_json({"type": "pong"})
                    elif mtype == "set_hz":
                        try:
                            hz = max(
                                1.0,
                                min(120.0, float(msg.get("hz", hz))),
                            )
                        except (TypeError, ValueError):
                            pass
                        await send_json(
                            {"type": "ack", "ok": True, "state_hz": hz}
                        )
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
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender_task
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    @app.get("/frame/{camera}")
    async def frame(camera: str, since: int | None = None):
        """返回最新一帧 JPEG（无队列、无长连接）。

        带 ?since=<上次序号>：画面未变化时返回 204 空响应，不重复传输图片；
        仿真场景大量时间画面静止，这能省掉绝大部分带宽。
        """
        if camera not in ("front", "wrist"):
            raise HTTPException(status_code=404, detail="unknown camera")
        seq, jpeg, _ = session.hub.latest(camera)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="no frame yet")
        headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Frame-Seq": str(seq),
        }
        if since is not None and since == seq:
            return Response(status_code=204, headers=headers)
        return Response(content=jpeg, media_type="image/jpeg", headers=headers)

    @app.get("/video/{camera}")
    async def video(camera: str, fps: float | None = None):
        if camera not in ("front", "wrist"):
            raise HTTPException(status_code=404, detail="unknown camera")
        # 可选每连接帧率上限（如隧道下 ?fps=3）：服务端仍按 stream_fps 渲染，
        # 仅本连接按间隔跳帧发送，降低隧道带宽、避免内核发送缓冲区积压。
        min_interval = 1.0 / fps if fps and fps > 0 else 0.0

        async def gen():
            last_seq = -1
            last_sent = 0.0
            loop = asyncio.get_running_loop()
            while True:
                seq, jpeg, _ = session.hub.latest(camera)
                now = loop.time()
                if (
                    jpeg is not None
                    and seq != last_seq
                    and (min_interval <= 0 or now - last_sent >= min_interval)
                ):
                    last_seq = seq
                    last_sent = now
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    )
                    yield header + jpeg + b"\r\n"
                elif min_interval > 0:
                    remain = min_interval - (now - last_sent)
                    await asyncio.sleep(min(0.05, max(0.005, remain)))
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
                elif mtype == "reset":
                    try:
                        await asyncio.to_thread(session.reset_scene)
                    except Exception as e:
                        await send_json(
                            {"type": "ack", "ok": False, "error": str(e)}
                        )
                        continue
                    await send_json(
                        {"type": "ack", "ok": True, "action": "reset"}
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
