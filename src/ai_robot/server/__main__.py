"""启动 M4 Web 控制台。

用法:
    python -m ai_robot.server --cmd "把方块放进箱子"
    python -m ai_robot.server --mock --port 8080
"""

from __future__ import annotations

import argparse
import os

import uvicorn

from .app import create_app
from .core import ServerConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI_Robot M4: Web 控制台 + 实时指标面板"
    )
    parser.add_argument("--cmd", default=None, help="启动后自动下发的初始指令")
    parser.add_argument("--mock", action="store_true", help="使用规则 mock")
    parser.add_argument(
        "--vision", action="store_true", help="模型视觉观测（front 序列）"
    )
    parser.add_argument("--vision-hz", type=float, default=3.0)
    parser.add_argument("--vision-frames", type=int, default=2)
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="单任务最多自动续规划轮数（默认 M2=10 / LIBERO=20）")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="执行/规划失败后自动重试次数（默认 2）",
    )
    parser.add_argument("--reasoning", default=None)
    parser.add_argument(
        "--suite",
        default=None,
        help="LIBERO 场景（如 libero_spatial）；不给则为原 M2 场景",
    )
    parser.add_argument("--task", type=int, default=0, help="LIBERO 任务号")
    parser.add_argument(
        "--init-state", type=int, default=0, help="LIBERO 初始状态号（0-49）"
    )
    parser.add_argument(
        "--stream-fps",
        type=float,
        default=None,
        help="双路视频采样帧率（每路；默认 GPU 渲染 15 / CPU 渲染 4）",
    )
    parser.add_argument("--stream-width", type=int, default=1280)
    parser.add_argument("--stream-height", type=int, default=960)
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="关闭服务端 JPEG 渲染推流（配合 /ws/render 本地渲染客户端使用）",
    )
    parser.add_argument(
        "--state-hz",
        type=float,
        default=30.0,
        help="向本地渲染客户端推送场景状态的频率（默认 30 Hz）",
    )
    parser.add_argument(
        "--asr-model",
        default="medium",
        help="本地语音识别模型（small/medium/large-v3，默认 medium）",
    )
    parser.add_argument(
        "--ssl-certfile",
        default=None,
        help="HTTPS 证书路径（浏览器麦克风需要 HTTPS 或 localhost）",
    )
    parser.add_argument("--ssl-keyfile", default=None, help="HTTPS 私钥路径")
    parser.add_argument(
        "--host",
        default=os.environ.get("AI_ROBOT_HOST", "0.0.0.0"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("AI_ROBOT_PORT", "8080")),
    )
    args = parser.parse_args()
    if args.max_rounds is None:
        args.max_rounds = 20 if args.suite else 10

    cfg = ServerConfig(
        initial_cmd=args.cmd,
        mock=args.mock,
        vision=args.vision,
        vision_hz=args.vision_hz,
        vision_frames=args.vision_frames,
        max_rounds=args.max_rounds,
        suite=args.suite,
        task=args.task,
        init_state=args.init_state,
        max_retries=args.max_retries,
        reasoning_effort=args.reasoning,
        stream_fps=args.stream_fps,
        stream_width=args.stream_width,
        stream_height=args.stream_height,
        stream_enabled=not args.no_stream,
        state_hz=args.state_hz,
        asr_model=args.asr_model,
    )
    app = create_app(cfg)
    session = app.state.session
    print(
        f"[server] 渲染后端: {session.snapshot()['config']['render_backend']} | "
        + (
            "云推流: 关闭（使用 /ws/render 本地渲染）"
            if args.no_stream
            else f"推流 {args.stream_width}x{args.stream_height} @ {session.stream_fps:g} FPS"
        )
        + f" | 状态流 {args.state_hz:g} Hz",
        flush=True,
    )
    print(
        f"[server] Web 控制台: http://{args.host}:{args.port}/ "
        "（浏览器打开即可实时查看/下发指令）",
        flush=True,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
