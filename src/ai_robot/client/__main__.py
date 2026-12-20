"""AI_Robot 本地渲染客户端入口。

云端仿真 -> ``/ws/render`` 场景状态 -> 本地 MuJoCo 渲染 -> 本机浏览器页面。
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import webbrowser
from collections import deque
from urllib.parse import urlparse, urlunparse

from .control import ControlChannel
from .renderer import CAMERAS, LocalRenderer, encode_jpeg
from .state_stream import StateStream
from .web import AsrProxy, FrameHub, LocalWebServer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ai_robot.client",
        description=(
            "AI_Robot 本地渲染客户端：连云端 /ws/render 本地渲染，"
            "并在本地页面发送指令 / 停止（云端 /ws）。"
        ),
    )
    parser.add_argument(
        "--ws-url",
        default="ws://127.0.0.1:8080/ws/render",
        help="云端渲染状态 WS 地址（默认走 SSH 隧道的 127.0.0.1:8080）",
    )
    parser.add_argument(
        "--control-ws-url",
        default=None,
        help=(
            "云端指令/事件 WS 地址（默认由 --ws-url 的 /ws/render 推导为 /ws，"
            "走同一个 SSH 隧道）"
        ),
    )
    parser.add_argument(
        "--asr-base-url", default=None,
        help=(
            "云端 ASR HTTP 基础地址（默认由控制通道地址推导，"
            "如 http://127.0.0.1:8080；走同一个 SSH 隧道）"
        ),
    )
    parser.add_argument(
        "--web-host", default="127.0.0.1",
        help="本地页面监听地址（默认只监听本机回环）",
    )
    parser.add_argument(
        "--web-port", type=int, default=8090,
        help="本地页面端口（默认 8090；0 = 自动分配）",
    )
    parser.add_argument("--width", type=int, default=None, help="覆盖渲染宽度（默认取云端 render_hint）")
    parser.add_argument("--height", type=int, default=None, help="覆盖渲染高度（默认取云端 render_hint）")
    parser.add_argument("--fps", type=float, default=None, help="覆盖渲染帧率（默认取云端 render_hint，通常 30）")
    parser.add_argument("--jpeg-quality", type=int, default=None, help="JPEG 质量（默认取 render_hint，75）")
    parser.add_argument(
        "--shadows", action=argparse.BooleanOptionalAction, default=None,
        help="实时阴影开/关（默认取 render_hint）",
    )
    parser.add_argument(
        "--interpolate", action=argparse.BooleanOptionalAction, default=True,
        help="是否用最近两帧 qpos 做帧间插值（默认开）",
    )
    parser.add_argument(
        "--interp-delay-ms", type=float, default=40.0,
        help="插值引入的固定显示延迟，毫秒（默认 40，约一帧状态）",
    )
    parser.add_argument(
        "--reconnect-delay", type=float, default=2.0,
        help="状态流断开后的重连间隔（秒，默认 2）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="本地渲染用的 MJCF 路径（如导出的 LIBERO 场景 scene.xml）；默认用内置 M2 场景",
    )
    parser.add_argument(
        "--cameras",
        default=None,
        help=(
            "相机名映射，逗号分隔：front=agentview,wrist=robot0_eye_in_hand"
            "（模型内相机名与协议路名不同时用；默认同名）"
        ),
    )
    parser.add_argument(
        "--open", action="store_true", dest="open_browser",
        help="启动后自动用默认浏览器打开本地页面",
    )
    return parser


def _valid_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("ws", "wss") and bool(parsed.netloc)


def _http_base_from_ws(ws_url: str) -> str:
    """把 ``ws://host/ws`` 推导为同一个 server 的 ``http://host``。"""
    parsed = urlparse(ws_url)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, "http")
    return urlunparse((scheme, parsed.netloc, "", "", "", ""))


def _control_url_from_render(render_url: str) -> str:
    """把 ``ws://host/ws/render`` 推导为同一个 server 的 ``ws://host/ws``。"""
    parsed = urlparse(render_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/render"):
        path = path[: -len("/render")]
    else:
        path = "/ws"
    if not path:
        path = "/ws"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not _valid_url(args.ws_url):
        print(f"[client] --ws-url 需要 ws:// 或 wss:// 地址: {args.ws_url}", flush=True)
        return 2
    control_url = args.control_ws_url or _control_url_from_render(args.ws_url)
    if not _valid_url(control_url):
        print(
            f"[client] --control-ws-url 需要 ws:// 或 wss:// 地址: {control_url}",
            flush=True,
        )
        return 2
    asr_base_url = args.asr_base_url or _http_base_from_ws(control_url)
    parsed_asr = urlparse(asr_base_url)
    if parsed_asr.scheme not in ("http", "https") or not parsed_asr.netloc:
        print(
            f"[client] --asr-base-url 需要 http:// 或 https:// 地址: {asr_base_url}",
            flush=True,
        )
        return 2
    if args.width is not None and args.width < 64:
        print("[client] --width 至少 64", flush=True)
        return 2
    if args.height is not None and args.height < 64:
        print("[client] --height 至少 64", flush=True)
        return 2
    if args.fps is not None and args.fps <= 0:
        print("[client] --fps 必须 > 0", flush=True)
        return 2
    if args.jpeg_quality is not None and not 1 <= args.jpeg_quality <= 100:
        print("[client] --jpeg-quality 需在 1–100", flush=True)
        return 2
    if args.interp_delay_ms < 0:
        print("[client] --interp-delay-ms 不能为负", flush=True)
        return 2

    def log(message: str) -> None:
        print(f"[client] {message}", flush=True)

    try:
        if args.model:
            import mujoco

            model = mujoco.MjModel.from_xml_path(args.model)
            log(f"本地模型: 从 {args.model} 加载")
        else:
            from ..sim.scene import build_task_model

            model = build_task_model()
    except Exception as exc:
        log(f"构建本地场景模型失败: {type(exc).__name__}: {exc}")
        if args.model:
            log("请确认 --model 路径的 MJCF 及其 mesh/纹理资产完整")
        else:
            log("如果缺少 Franka Panda 模型，请先运行 ./scripts/fetch_assets.sh")
        return 2

    camera_map: dict[str, str] = {}
    if args.cameras:
        for pair in args.cameras.split(","):
            if "=" in pair:
                src, dst = pair.split("=", 1)
                camera_map[src.strip()] = dst.strip()

    log(
        f"本地模型: nq={int(model.nq)} nv={int(model.nv)} "
        f"cameras={'/'.join(CAMERAS)}"
        + (f" map={camera_map}" if camera_map else "")
    )
    renderer = LocalRenderer(model=model, shadows=True, camera_map=camera_map)

    render_stats = {
        "fps": 0.0,
        "ms": 0.0,
        "cycles": 0,
        "width": 1280,
        "height": 960,
        "quality": 75,
        "shadows": True,
        "alpha": 1.0,
    }
    stream = StateStream(
        args.ws_url,
        model=model,
        interpolate=args.interpolate,
        interp_delay=args.interp_delay_ms / 1000.0,
        reconnect_delay=args.reconnect_delay,
        log=log,
    )
    control = ControlChannel(
        control_url,
        reconnect_delay=args.reconnect_delay,
        log=log,
    )
    hub = FrameHub()

    def status_provider() -> dict:
        payload = stream.stats()
        payload["render"] = dict(render_stats)
        payload["control"] = control.stats()
        return payload

    web = LocalWebServer(
        hub,
        status_provider,
        host=args.web_host,
        port=args.web_port,
        controller=control,
        asr_proxy=AsrProxy(asr_base_url),
    )
    try:
        web.start()
    except OSError as exc:
        log(f"本地页面服务启动失败 ({args.web_host}:{args.web_port}): {exc}")
        renderer.close()
        return 2

    log(f"云端状态流: {args.ws_url}")
    log(f"云端控制通道: {control_url}")
    log(f"云端语音 ASR: {asr_base_url.rstrip('/')}/api/asr")
    log(f"本地页面:   {web.url}")
    log("提示: 先开 SSH 隧道把云端 8080 映射到本地；在本地页面输入指令，云端 server 可保持后台运行。")
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(web.url)).start()

    stop = threading.Event()

    def on_signal(signum, _frame) -> None:
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    # 设置先取 CLI 覆盖值；没有覆盖时等 render_hello 的 render_hint 到了再采用。
    settings = {"width": 1280, "height": 960, "fps": 30.0,
                "quality": 75, "shadows": True}
    applied_hint: dict | None = None
    first_state_logged = False
    cycle_marks: deque[float] = deque(maxlen=90)
    durations: deque[float] = deque(maxlen=30)
    cycles = 0
    next_t = time.monotonic()
    exit_code = 0
    stream.start()
    control.start()

    try:
        while not stop.is_set():
            fatal = stream.fatal_error
            if fatal:
                log(f"停止: {fatal}")
                exit_code = 2
                break

            hello = stream.hello
            hint = (hello or {}).get("render_hint") or {}
            desired = {
                "width": int(args.width if args.width is not None else hint.get("width", 1280)),
                "height": int(args.height if args.height is not None else hint.get("height", 960)),
                "fps": float(args.fps if args.fps is not None else hint.get("fps", 30.0)),
                "quality": int(args.jpeg_quality if args.jpeg_quality is not None else hint.get("jpeg_quality", 75)),
                "shadows": bool(args.shadows if args.shadows is not None else hint.get("shadows", True)),
            }
            # 云端 hint 字段异常时退回安全默认值，避免渲染线程崩溃。
            desired["width"] = max(64, desired["width"])
            desired["height"] = max(64, desired["height"])
            desired["fps"] = min(120.0, max(1.0, desired["fps"]))
            desired["quality"] = min(100, max(1, desired["quality"]))
            if desired != settings:
                settings = desired
                render_stats.update(settings)
                renderer.set_shadows(settings["shadows"])
                cycle_marks.clear()
                durations.clear()
                next_t = time.monotonic()
                if hello is not None and hint and applied_hint is not hello:
                    applied_hint = hello
                    log(
                        "应用云端 render_hint: "
                        f"{settings['width']}×{settings['height']} @ {settings['fps']:g} FPS, "
                        f"jpeg={settings['quality']}, shadows={settings['shadows']}"
                    )

            if stream.connected:
                now = time.monotonic()
                sample = stream.sample(now)
                if sample is not None:
                    if not first_state_logged:
                        log(
                            f"收到首帧状态 seq={sample.seq} sim_time={sample.sim_time:.2f}s，"
                            "开始本地渲染"
                        )
                        first_state_logged = True
                    t0 = time.perf_counter()
                    renderer.apply(sample)
                    for camera in CAMERAS:
                        image = renderer.render(
                            camera, settings["width"], settings["height"]
                        )
                        jpeg = encode_jpeg(image, settings["quality"])
                        hub.publish(
                            camera,
                            jpeg,
                            state_seq=sample.seq,
                            sim_time=sample.sim_time,
                            alpha=sample.alpha,
                        )
                    duration_ms = (time.perf_counter() - t0) * 1000.0
                    durations.append(duration_ms)
                    cycles += 1
                    cycle_marks.append(time.monotonic())
                    cutoff = time.monotonic() - 1.0
                    while cycle_marks and cycle_marks[0] < cutoff:
                        cycle_marks.popleft()
                    render_stats["cycles"] = cycles
                    render_stats["ms"] = sum(durations) / len(durations)
                    render_stats["fps"] = float(len(cycle_marks))
                    render_stats["alpha"] = sample.alpha

            next_t += 1.0 / settings["fps"]
            delay = next_t - time.monotonic()
            if delay > 0:
                stop.wait(delay)
            else:
                next_t = time.monotonic()
    finally:
        stop.set()
        stream.stop()
        control.stop()
        web.stop()
        renderer.close()
        log("已退出")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
