# M4 Web 控制台 + 实时指标面板

目标：把 M3 的实时决策 Agent 包装成**浏览器可访问的实时控制台**，提供双路视频推流、随时打断的自然语言输入、HUD、量化指标面板，以及每个 op 执行前的安全校验。

## 启动

```bash
# 首次安装含 Web + 语音依赖
pip install -e ".[server,voice]"
# 下载本地语音模型（默认 medium，也可 small / large-v3）
./scripts/setup_asr.sh medium

# 启动控制台（默认监听 0.0.0.0:8080，浏览器打开 http://<host>:8080/）
python -m ai_robot.server --cmd "把方块放进箱子"

# 离线 mock / 开启模型视觉 / 改端口
python -m ai_robot.server --mock
python -m ai_robot.server --vision --vision-hz 3 --vision-frames 2
python -m ai_robot.server --port 8080 --stream-fps 20

# 有 NVIDIA 设备但容器缺 OpenGL/EGL 用户态库时，启用 GPU 离屏渲染
# （只下载同版本用户态库到项目 assets/nvidia-gl/，不改系统/容器配置）
./scripts/setup_gpu_render.sh
```

环境变量 `AI_ROBOT_HOST` / `AI_ROBOT_PORT` 可覆盖监听地址。

## 控制台功能

- **双路视频**：`front` / `wrist` 两路 MJPEG 实时推流（默认 1280×960、JPEG 质量 75），直接显示在页面 `<img>` 中。
- **语音输入**：底部 🎤 语音按钮，点击开始录音、再次点击结束；浏览器录音（webm/ogg/mp4）POST 到服务端 `/api/asr`，由本地 GPU/CPU 上的 faster-whisper 转写为简体中文后自动发送（可取消“自动发送”先填入输入框修改）。
- **随时打断**：底部指令输入框，运行中发送新指令即走 P1 抢占链路（取消在途 LLM、清空预取、平滑停止当前动作、开始新计划）；`停止` 按钮执行急停并原地保持；`回原点` 快捷下发 home 指令。
- **HUD**：叠加在视频下方，显示当前阶段、轮次、当前 op（`i/total` + 参数）、最近一轮 plan 文本与 status。
- **俯视示意图**：Canvas 绘制工作空间、蓝/绿两个箱子、红/绿/蓝三个方块、TCP 末端与当前 `move_to` 目标点。
- **事件日志**：实时广播 L1/L2/L3 日志并按层级着色，保留最近 300 条。
- **指标面板**：实时显示决策延迟、首动作延迟、轮间空档、打断响应、观测/控制频率、双路推流/视觉帧率、仿真时间与实时倍率、轮次/token、三个方块位置与各自是否在箱内。

## 语音输入（ASR）

DeepSeek 只接受文本，因此语音链路为：

```
浏览器 MediaRecorder 录音
  -> POST /api/asr（音频字节流，webm/ogg/mp4/wav）
  -> 服务端 faster-whisper（默认 medium，GPU float16 / CPU int8 回退）
  -> 繁转简 + 机器人领域同音词纠错
  -> 返回文本 -> 自动作为 instruction 下发（或填入输入框）
```

- 模型目录：`assets/models/faster-whisper-medium/`（约 1.5GB，`scripts/setup_asr.sh` 从 hf-mirror 下载；`small` 约 464MB）。
- 模型在服务启动后后台预热，首次说话无需等待加载；单句 1–3 秒录音在 RTX 3060 上约 0.2–0.6 秒完成转写。
- 接口：`POST /api/asr`（请求体为原始音频字节，`Content-Type: audio/webm|audio/ogg|audio/mp4|audio/wav`）；`GET /api/asr/status` 查看模型/设备状态。
- **浏览器限制**：`getUserMedia`/麦克风只在安全上下文可用——需要通过 `http://localhost:8080`（例如 SSH 端口转发）或 HTTPS 访问。公网 IP 直接 HTTP 访问时页面会提示，无法录音（推流/文字指令仍正常）。可用自签证书：

```bash
openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes -subj "/CN=localhost"
python -m ai_robot.server --ssl-certfile cert.pem --ssl-keyfile key.pem
```

> 如果云平台是通过“HTTP 代理端口 → 容器 8080”暴露服务（例如 `http://xxx:29720/`），通常无法直接换成 HTTPS；这种环境优先用 SSH 隧道方式。

## 远程访问与 SSH 隧道

云容器环境常见两种入口：

1. **平台直接提供 HTTPS 地址**：直接用 `https://...` 打开即可使用麦克风。
2. **平台只映射了 HTTP 公网端口**（如 `http://<host>:<port>/`）：页面、推流、文字指令均正常，但浏览器因非安全上下文禁用麦克风。此时在**本地电脑**执行端口转发：

```bash
ssh -L 8080:127.0.0.1:8080 -p <SSH端口> <用户名>@<服务器地址>
```

登录后本地浏览器打开 `http://localhost:8080/`——流量经 SSH 隧道转发到容器 8080，浏览器视作安全上下文，语音按钮可用。隧道期间保持 SSH 会话不要退出。

> **隧道带宽 / 画面积压**：默认双路 1280×960@15FPS 约 2.3 MB/s，隧道带宽不足时 MJPEG 长连接会在内核发送缓冲区逐渐积压，表现为“开始流畅、越跑越卡”。现在控制台已改用**按帧拉取模式**（`GET /frame/{front|wrist}`，每路最多 3 个在途请求，响应带 `X-Frame-Seq`，旧帧丢弃），从根上消除积压：隧道慢时只会自然降帧，延迟恒定；高 RTT 下多个在途请求可隐藏往返延迟；页面隐藏时自动暂停拉帧。同时保留：
> - `/frame/{camera}` 返回最新一帧 JPEG（无队列、无长连接），支持 `?since=<seq>`：画面未变化时返回 `204` 空响应；`VideoHub.publish` 对内容相同的 JPEG 去重、不递增序号，因此 `/video/*` 和 `/frame/*` 在仿真画面静止时都不会重复传图；
> - 控制台自动降帧：监测 WS `state` 消息到达间隔，若持续 >1s（隧道拥塞）自动先降到 3 FPS，仍拥塞则只保留 front@3FPS；顶部“省流”按钮可手动循环 关 / 开(双路3FPS) / 仅前向3FPS / 仅腕部3FPS；
> - 地址栏 `?fps=N` 可限制前端拉帧目标帧率；右侧指标卡「画面 / 积压」显示每路实际显示 FPS、积压帧数（在途请求 + 服务端最新序号与已显示序号之差）和丢弃/204 计数；浏览器控制台可用 `videoStats()` 查看详细 JSON。也可在服务端降推流：`--stream-fps 5 --stream-width 960 --stream-height 720`。

> 另一种本机浏览器方案（仅 Chrome/Edge）：在 `chrome://flags/#unsafely-treat-insecure-origin-as-secure` 中添加该 HTTP 源并启用，重启浏览器后也可调用麦克风。

## 后端结构

```
src/ai_robot/server/
├── core.py        # EventBus（日志/事件广播）、VideoHub（最新帧缓存）、
│                  # ServerConfig、AgentSession（后台仿真线程 + 指标采样）
├── asr.py         # 本地语音转文字（faster-whisper + 简体/领域纠错）
├── app.py         # FastAPI：HTML、/video/{front|wrist}、/ws、/api/asr、/api/state、/api/health
├── console.html   # 单页控制台（HTML/CSS/JS，无构建依赖）
└── __main__.py    # CLI 入口，uvicorn 启动
```

### 接口

| 路径 | 说明 |
|------|------|
| `GET /` | 控制台页面 |
| `GET /video/front` / `GET /video/wrist` | MJPEG 视频流（`multipart/x-mixed-replace`，兼容保留；控制台默认改用 `/frame/*`） |
| `GET /frame/front` / `GET /frame/wrist` | 返回最新一帧 JPEG（无队列，控制台串行轮询） |
| `GET /api/state` | 当前状态快照 + 采样频率 |
| `GET /api/health` | 服务、仿真会话与 ASR 状态 |
| `GET /api/asr/status` | 本地语音模型状态（模型路径/是否加载/设备） |
| `POST /api/asr` | 语音转文字：请求体为原始音频字节（`audio/webm/ogg/mp4/wav`），返回 `{ok,text,raw,elapsed_ms,device,model,...}` |
| `WS /ws` | 双向 JSON：服务端推送 `snapshot/state/log/event/ack`，客户端发送 `instruction/stop/snapshot/ping` |

WebSocket 客户端消息示例：

```json
{"type": "instruction", "text": "把方块放进箱子"}
{"type": "stop"}
{"type": "ping"}
```

`AgentSession` 在后台线程运行 `PlannerAgent.run(interactive=True, use_stdin=False)`。Agent 新增的低侵入钩子：

- `event_cb(event)`：`instruction` / `plan_ready` / `round_start` / `op_start` / `phase` / `round_end` / `stopped` 等结构化事件
- `stream_cb(camera, jpeg, sim_time)`：在仿真线程里按 `stream_hz` 渲染 front/wrist 帧（MuJoCo 渲染与物理步进同线程，避免数据竞争）
- `PlannerAgent.stats()`：线程安全状态/指标快照

### 指标定义

- **决策延迟**：最近一轮 LLM 规划从请求到完整返回的墙钟耗时
- **首动作延迟**：用户指令提交 → 该指令第一轮首个 op 开始执行的耗时
- **轮间空档**：上一轮 `_execute_plan` 结束 → 下一轮首个 op 开始执行的耗时（预取命中时接近 0）
- **打断响应**：新指令提交/急停 → 当前动作抛出 `Interrupted` 并平滑停止的耗时
- **观测/控制频率**：`obs_seq` / `ctrl.ticks` 的每墙钟秒增量
- **推流/视觉帧率**：双路采样对数（每路 FPS）/ 模型视觉帧计数增量
- **仿真倍率**：仿真时间推进速度相对墙钟的倍率（1.0 = 实时）

## GPU 离屏渲染（推荐）

很多云容器已经挂载了 NVIDIA 设备和 CUDA 库（`nvidia-smi` 可用），但缺少 OpenGL/EGL 用户态图形库（`libEGL_nvidia` 等），导致 MuJoCo 只能回退到 Mesa/llvmpipe CPU 软件渲染。

本项目提供**不改容器/系统配置**的绕过方案：

1. 运行 `./scripts/setup_gpu_render.sh`：自动读取内核驱动版本（如 `535.154.05`），从 NVIDIA apt 源下载完全同版本的 `libnvidia-gl-<series>`，只提取 EGL 所需 4 个用户态库（约 44MB）到 `assets/nvidia-gl/`；
2. `ai_robot` 启动时（`sim/gpu_render.py`）用 `RTLD_GLOBAL` 预加载依赖，并生成指向该目录的 glvnd vendor JSON、设置 `__EGL_VENDOR_LIBRARY_DIRS`；
3. EGL 自动选择 NVIDIA GPU；若目录不存在或 `AI_ROBOT_GPU_RENDER=0`，则自动回退 Mesa/CPU。

实测本机 RTX 3060：

| 渲染后端 | 1280×960 front+jpeg | wrist+jpeg | 默认推流 |
|----------|---------------------|------------|----------|
| NVIDIA EGL (GPU) | ~10ms | ~9ms | **15 FPS**（可 `--stream-fps 20/25`） |
| Mesa llvmpipe (CPU) | ~106ms | ~79ms | 4 FPS |

GPU 模式下控制台还会保留渲染阴影提升画面观感；CPU 模式下才关闭阴影。`AgentSession` 根据渲染后端自动选择默认 `stream_fps`（GPU 15 / CPU 4），`/api/state` 与启动日志会显示 `render_backend`。

## 渲染性能说明

`build_task_model()` 将离屏渲染缓冲上限提高到 1920×1080（原默认 640×480），默认推流分辨率 **1280×960**，JPEG 质量 75。可通过 `--stream-width / --stream-height` 自定义（不超过 1920×1080）。

开启 `--vision` 时控制台会复用推流的 front 帧作为模型视觉输入，并强制与推流同渲染尺寸，避免 MuJoCo Renderer 因尺寸切换反复重建。

## 安全护栏

- 所有 op 在流式解析时即经 `validate_op()` 校验（白名单 op、工作空间限幅、类型/范围约束），服务端不绕过。
- 抢占时 `SkillController.hold()` 基于限速/限加速度平滑器保持当前姿态，不瞬移。
- `停止` 按钮只取消当前任务并保持待命，不关闭服务，可继续下发新指令。

## 实测（本机）

- GPU 渲染 `--mock`（1280×960，默认自动 15 FPS）：`obs_hz=10.0`、`control_hz≈100`、`stream_fps≈14–16`、`sim_rate=1.0`；2 秒 MJPEG 实测约 29 帧（≈14.5 FPS）。
- CPU 回退 `--mock --stream-fps 4`（1280×960）：`obs_hz=10.0`、`control_hz=100`、`stream_fps=4.0`、`sim_rate≈1.0`；WS 下发“把方块放进箱子”后正常完成抓放，`first_action_latency_ms≈0.9ms`。
- 真 DeepSeek 实跑两段定位任务：2 轮完成，`decision_latency≈590–677ms`、`first_action_latency≈481ms`、`round_gap_ms≈0.4ms`（预取命中）、tokens≈4002。
- WebSocket `stop` 中断当前任务后服务保持在线，再发“回原点”可继续执行，`interrupt_response_ms≈0.8ms`。
- 语音 ASR（RTX 3060，medium/float16）：webm/opus 录音 2.09s → `把方块放进箱子`（643ms）；3.41s → `先放到蓝箱前面,再放到后面`（341ms）；`/api/health` 显示 `loaded=true, device=cuda`。

## 常见问题排查

| 现象 | 原因/处理 |
|------|-----------|
| 点击语音提示“浏览器禁止麦克风” | 页面不是 HTTPS/localhost；用 SSH 隧道打开 `http://localhost:8080/` 或配置 HTTPS |
| 日志提示“未找到本地语音模型” | 运行 `./scripts/setup_asr.sh medium`（或 `small`）；确认 `assets/models/faster-whisper-<model>/model.bin` 存在 |
| 语音识别很慢 | 检查 `/api/asr/status` 的 `device` 是否为 `cuda`；GPU 不可用时自动回退 CPU，可改用 `--asr-model small` |
| 推流只有 4 FPS | 当前走 CPU 渲染回退；运行 `./scripts/setup_gpu_render.sh` 后重启服务，启动日志应显示 `渲染后端: nvidia-egl` |
| 页面显示 401/无法连接 WebSocket | 反向代理未转发 WebSocket Upgrade；或本地 SSH 隧道连接已断开 |
| 语音识别偏传统/同音词错误 | 已内置繁转简与“蓝箱/回原点”等领域纠错；可升级 `--asr-model large-v3`（更慢更占显存） |
