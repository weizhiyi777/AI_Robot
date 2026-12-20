# AI_Robot

一个**具身智能仿真系统 + 大模型控制**的实验项目：用 MuJoCo 搭建机器人仿真环境，接入大模型（LLM/VLM）作为决策大脑，让用户用自然语言驱动机器人完成任务，并追求接近 OpenAI Skydive 的**实时、流畅、可打断**的交互体验。

> 当前阶段：**M0–M4 已完成**（DeepSeek 多轮闭环决策层：流式观测 + 动作分块 + 可打断；Web 实时控制台 + 指标面板 + 本地语音输入 + NVIDIA GPU 离屏渲染）。下一步见 [docs/roadmap.md](docs/roadmap.md)：长时记忆（P4）与对话式交互 Agent（P5）。

## 为什么是"丝滑"

我们追求的不是单点模型能力，而是**感知 → 决策 → 执行**整条链路的实时性和连续性，用可量化的指标来约束：

| 维度 | 指标 | 目标 |
|------|------|------|
| 底层控制 | 物理步进 / 控制频率 | 物理 500Hz，控制 50–100Hz |
| 视觉反馈 | 相机画面推流帧率 | ≥ 15–30 FPS，低延迟编码 |
| 决策响应 | 模型端到端决策延迟 | < 0.5–1s（尽量接近 0.2s） |
| 交互感 | 指令可打断、动作无跳变 | 新指令可中途覆盖，速度/加速度限幅平滑 |

## 核心架构

分层 + 异步流，把**低频推理**和**高频控制**解耦：

```
┌─────────────────────────────────────────────────┐
│  L3 交互层  自然语言 / 打断 / 状态可视化          │
├─────────────────────────────────────────────────┤
│  L2 决策层 (LLM/VLM, 异步流式, ~1-5Hz)           │
│     观测流 → 推理 → 结构化指令 / 技能 / 动作分块   │
├─────────────────────────────────────────────────┤
│  L1 技能/控制层 (~50-100Hz)                      │
│     目标位姿/关节目标 → IK → 限速插值 → PD        │
├─────────────────────────────────────────────────┤
│  L0 仿真层 (MuJoCo, 500Hz)                       │
│     物理步进 + 相机渲染 (15-30FPS)                │
└─────────────────────────────────────────────────┘
```

三条支撑"丝滑"的工程设计：

1. **流式观测**：相机帧 + 机器人状态以固定频率持续喂给模型，而非"请求-响应截图"。
2. **动作分块 + 异步重规划**：模型一次输出一小段航点/技能计划，L1 平滑执行；模型同时异步算下一段，新指令可抢占并平滑衔接。
3. **平滑器**：所有目标都经限速/限加速度 + 插值，杜绝"瞬移"。

## 两条技术路线

| | **A 看屏式（Skydive 原范式）** | **B 结构化动作式（RUA 范式）** |
|---|---|---|
| 模型输入 | 网页控制台截图 | 相机帧 + 状态 + 可调用技能 |
| 模型输出 | 点击/拖拽/按键 | JSON 技能调用/目标位姿 |
| 延迟 | 链路长 | 短 |
| 可控性/可测 | 低、脆弱 | 高 |
| 依赖 | CUA 模型（Skydive 闭源） | 任意 LLM（现有 DeepSeek 即可） |

**当前选择：以 B 为主，A 作为后续可插拔后端。** 详见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

```bash
# 1) 安装依赖（headless 环境需离屏渲染依赖，仅 Linux 需要）
apt-get install -y libegl1 libegl-mesa0 libosmesa6 libgl1-mesa-dri
# 需要 Web 控制台 + 语音输入（M4）时安装可选依赖
pip install -e ".[server,voice]"
# 仅跑仿真/CLI 可只装基础依赖：pip install -e .
# 只装控制台不装语音：pip install -e ".[server]"

# 2) 拉取 Franka Panda 模型（mujoco_menagerie，sparse checkout）
./scripts/fetch_assets.sh
# 可选但推荐：容器已有 NVIDIA 设备/CUDA 但缺 OpenGL/EGL 用户态库时，
# 无需改容器配置，下载约 44MB 同版本用户态库到 assets/nvidia-gl/ 即可启用 GPU 渲染
./scripts/setup_gpu_render.sh
# 语音输入模型（Web 控制台用，默认 medium 约 1.5GB；也可 ./scripts/setup_asr.sh small）
./scripts/setup_asr.sh medium

# 3) 跑 M1 演示：步进物理并离屏渲染一帧到 artifacts/m1_frame.png
python -m ai_robot.sim.demo --steps 500

# 4) 预览 M2 任务场景：桌面 + 3 个彩色方块（红/绿/蓝）+ 2 个箱子（蓝/绿），front / wrist 两路相机
python -m ai_robot.sim.preview

# 5) M2 完整抓放：文字指令 -> 技能（IK + 平滑限速），快照存到 artifacts/m2_run/
python -m ai_robot.skills.pick_place --cmd "把绿色方块放进绿色箱子"
# 也可用 --object green_block --bin green_bin 指定对象/目标箱（默认 red_block / blue_bin）

# 6) 录一段完整视频（左 front + 右 wrist，默认 30fps）→ artifacts/m2_pick_place.mp4
python -m ai_robot.skills.pick_place --cmd "把方块放进箱子" \
  --video artifacts/m2_pick_place.mp4
# 可选：--video-view both|front|wrist  --video-fps 30

# 7) M3 DeepSeek 决策层：自然语言 -> 多轮动作分块（需要 DeepSeek key）
#    默认读取顺序：环境变量 DEEPSEEK_* -> ~/.bashrc 的 export DEEPSEEK_* ->（旧）~/.pi/agent/models.json
#    默认关闭 reasoning（--reasoning none，更快省 token）；--reasoning default 可重新开启思考
python -m ai_robot.planner.agent --cmd "把方块放进箱子"
# 可选：--vision (附带 front 帧序列)  --mock (规则回退)  --fast (不等实时)
#       --vision-hz 3 --vision-frames 2 (视觉观测帧率/附带最近帧数)
#       --max-rounds 10 (单任务最多自动续规划轮数)
#       --reasoning none|default|low|medium|high

# 7b) 多物体 + 开放长任务示例
python -m ai_robot.planner.agent \
  --cmd "把绿色方块放进蓝箱，把红色方块放进绿箱，把蓝色方块放到桌子上" \
  --video artifacts/open_task_multi.mp4

# 7c) 单个方块围绕蓝色箱子 4 个方位（旧长任务回归示例）
python -m ai_robot.planner.agent \
  --cmd "把红色方块分别放到蓝色箱子的前后左右四个方位,然后再将红色方块放回起点" \
  --video artifacts/open_task_2.mp4

# 8) M3 可打断演示 + 录像：仿真 t=1.5s 时用"回原点"打断当前抓放
python -m ai_robot.planner.agent --cmd "把方块放进箱子" \
  --interrupt-cmd "回原点" --interrupt-after 1.5 \
  --video artifacts/m3_interrupt.mp4
# 交互输入：--interactive（运行中从 stdin 输入新指令即可打断重规划）

# 9) M4 Web 控制台 + 实时指标面板（浏览器打开 http://<host>:8080/）
python -m ai_robot.server --cmd "把方块放进箱子"
# 默认 1280x960；启用 GPU 渲染时自动 15 FPS，CPU 回退时自动 4 FPS
# 语音输入：点击底部 🎤 开始录音，再点一次停止 -> 本地 faster-whisper 转文字 -> 自动发送
# （浏览器麦克风需要 HTTPS 或 http://localhost；远程 HTTP 可 SSH 隧道：
#  ssh -L 8080:127.0.0.1:8080 用户@服务器 后打开 http://localhost:8080/；
#  或配 --ssl-certfile/--ssl-keyfile 走 HTTPS）
# 本地语音模型首次需下载：./scripts/setup_asr.sh [medium]
# 可选：--mock  --vision --vision-hz 3 --vision-frames 2 --asr-model medium
#       --host 0.0.0.0 --port 8080 --stream-fps 20
# 页面支持：front/wrist 双路 MJPEG、随时打断的指令输入框、停止/回原点、
#          HUD（阶段/轮次/当前 op/plan）、实时指标面板与事件日志
# 10) 本地渲染客户端（client/server 分离；状态走 /ws/render，本地渲染；指令从本地页面发）
# 云端：python -m ai_robot.server --no-stream --state-hz 30   # 不用 --cmd，后台常驻即可
# 本地：ssh -N -L 8080:127.0.0.1:8080 -p <SSH端口> root@<实例地址>
# 本地：pip install -e ".[client]" && python -m ai_robot.client
#       浏览器打开 http://127.0.0.1:8090/，在页面输入指令 / 停止并查看云端日志
#       （参数/协议见 docs/render-client-protocol.md）
```

## LIBERO 评测（P0–P3 已完成）

在标准 benchmark [LIBERO](https://libero-project.github.io/) 上评测 L2/L3 决策层。**独立 venv**（LIBERO 锁 robosuite 1.4.x + mujoco 3.2.3，与主环境的 mujoco 4.2.0 冲突，互不污染）：

```bash
# P0：一键安装（py3.10 venv + LIBERO 克隆 + torch shim，幂等可重跑）
./scripts/setup_libero_env.sh

# P1：脚本化验收（计划硬编码，验证 L0/L1 技能在 LIBERO 上能抓放）
.venv-libero/bin/python -m ai_robot.libero.scripted --suite libero_spatial --task 0

# P2：接 DeepSeek 端到端（任务语言来自 bddl，L2/L3 现场规划，官方判定）
.venv-libero/bin/python -m ai_robot.libero.llm_run --suite libero_spatial --task 0 --max-rounds 20
# 退出码 0=官方 check_success 成功；--mock 仅验证连通性（规则不认 LIBERO 场景）

# P3：批量评测 + 成功率报告（JSON 落到 artifacts/libero_eval_<suite>.json）
.venv-libero/bin/python -m ai_robot.eval.libero_eval --suite libero_spatial --tasks 0-4 --episodes 1
```

当前状态（`libero_spatial` 前 5 任务）：**P1 脚本化 4/5，P2/P3 DeepSeek 端到端 4/5**（task 4 “柜子顶层”为已知限制：受限空间抓取，`grasp_z` 按桌面假设）；M0–M4 回归不受影响。评测口径（GT / vla / image 三档，当前为 GT 档 privileged 观测）与指标定义见 **[docs/libero-eval.md](docs/libero-eval.md)**。关键实现：

- `src/ai_robot/libero/`：compat（EGL/torch shim）/ bddl（任务语义）/ backend（SimBackend 实现，SceneSpec 由 bddl+真值生成）/ controller（L1 实现）/ scripted（P1）/ llm_run（P2 单任务）
- `src/ai_robot/eval/libero_eval.py`：P3 批量 runner + 成功率报告
- `SceneSpec`（`sim/spec.py`）：场景规格驱动名称解析、限幅、抓取/释放高度；缺省 = 原 M2 场景，现有行为不变
- 宽物体（碗/盘 > 夹爪开口 0.08m）自动边缘捏取（`grasp_offset`），放置时反向补偿（LIBERO 的 On 谓词要求水平偏差 <0.03m）
- **口径**：当前为 GT 档（真值观测，privileged info），与 OpenVLA 等纯视觉方法的数字不可直接对比；三档定义见 docs/libero-eval.md

## 换机器 / 云服务器部署

项目**不强制需要 GPU**：MuJoCo 用 CPU 跑物理，离屏渲染无 GPU 时走 Mesa（EGL/OSMesa）软件回退；有 NVIDIA 设备时可用项目脚本启用 GPU 离屏渲染（1280×960 双路推流从 4 FPS 提升到 15 FPS）。换机器时注意：

1. **代码**：`git clone` 仓库（`assets/` 和 `artifacts/` 在 `.gitignore` 中，不随仓库走）。
2. **一键部署脚本（Debian/Ubuntu，推荐）**：
   ```bash
   git clone https://github.com/weizhiyi777/AI_Robot.git ~/Code/AI_Robot
   cd ~/Code/AI_Robot
   ./scripts/deploy_server.sh          # key 已在 ~/.bashrc 时直接跑
   # 或临时覆盖：DEEPSEEK_API_KEY=sk-... ./scripts/deploy_server.sh
   ```
   `deploy_server.sh` 会调用 `setup_env.sh` 安装系统依赖（`git / python3-pip / libegl1 / libegl-mesa0 / libosmesa6 / libgl1-mesa-dri`）、`pip install -e ".[server,voice]"`、拉取 Panda 模型、检测 NVIDIA 设备并配置 GPU 渲染、下载本地语音模型（默认 medium），然后后台启动服务、做 `/api/health` 健康检查，并写出 `~/ai_robot_server.pid` / `~/ai_robot_server.log`；最后会打印本地 SSH 隧道和客户端启动命令。

   常用参数：
   ```bash
   ./scripts/deploy_server.sh --port 8080 --asr-model medium
   ./scripts/deploy_server.sh --skip-setup   # 环境已装好，仅重启服务
   ./scripts/deploy_server.sh --no-start     # 只装环境，不启动
   ./scripts/deploy_server.sh --help
   ```
   key 已写在 `~/.bashrc` 或 `/etc/environment` 时直接 `./scripts/deploy_server.sh` 即可；也可临时传 `DEEPSEEK_API_KEY=sk-... ./scripts/deploy_server.sh`。都没有时会提示配置。

   只装环境、不启动服务时也可以单独执行：
   ```bash
   ./scripts/setup_env.sh
   ```
3. **手动步骤**：
   ```bash
   apt-get install -y git python3-pip libegl1 libegl-mesa0 libosmesa6 libgl1-mesa-dri
   pip install -e ".[server,voice]"  # Ubuntu 24.04 如受 PEP668 限制可加 --break-system-packages 或用 venv
   ./scripts/fetch_assets.sh     # 从 GitHub 拉 Franka Panda（约 36MB，需要能访问 github.com）
   ./scripts/setup_gpu_render.sh # 可选：启用 GPU 离屏渲染（不改容器/系统配置）
   ./scripts/setup_asr.sh medium # 语音输入模型（从 hf-mirror 下载，约 1.5GB）
   ```
4. **模型 Key**：代码读取顺序：环境变量 `DEEPSEEK_*` → `~/.bashrc` 的 `export DEEPSEEK_*` →（旧配置兜底）`~/.pi/agent/models.json` 的 `providers.deepseek`。

   - **推荐：写进 `/etc/environment`**。由 pam_env 在每个 ssh 会话启动时加载，**交互与非交互调用（`ssh host 'cmd'`、CI、部署脚本）都能拿到环境变量**，无需重启 sshd：
     ```bash
     echo 'DEEPSEEK_API_KEY=sk-...' >> /etc/environment   # 不要加 export 前缀，只写 KEY=value
     # 可选：DEEPSEEK_BASE_URL（默认 https://api.deepseek.com/v1） / DEEPSEEK_MODEL（默认 deepseek-flash）
     ```
   - **备选：写进 `~/.bashrc`**（仅交互式 shell 生效）：
     ```bash
     echo 'export DEEPSEEK_API_KEY=sk-...' >> ~/.bashrc
     ```
     注意 `.bashrc` 开头有 `[ -z "$PS1" ] && return` 交互守卫，非交互 ssh 命令读不到；为兼容这种情况，`deploy_server.sh` 与 `load_bashrc_env()` 会显式解析 `~/.bashrc` 文件作为兜底。
   - 没有 key 时可用 `--mock` 离线跑规则决策。
5. **网络与端口**：CLI 只需要出站 HTTPS 访问 `api.deepseek.com`（`fetch_assets.sh` 需要访问 GitHub，国内网络如慢可手动拷贝 `assets/menagerie/mujoco_menagerie/franka_emika_panda` 或换代理地址）；M4 Web 控制台 `python -m ai_robot.server` 默认监听 `0.0.0.0:8080`（可用 `--port` / `AI_ROBOT_PORT` 覆盖），云服务器需在安全组放行 8080。
6. **渲染性能**：默认 `MUJOCO_GL=egl` 离屏渲染；如果新机器没有 EGL 可设 `MUJOCO_GL=osmesa`。运行时会自动检测 `assets/nvidia-gl/`，有则走 NVIDIA EGL（1280×960 每路 JPEG 渲染约 10ms，默认推流 15 FPS，保留阴影），否则回退 Mesa llvmpipe（每路约 80–110ms，默认推流 4 FPS、关闭阴影）。`setup_env.sh` / `setup_gpu_render.sh` 会自动匹配内核驱动版本下载同版本用户态库，无需修改容器配置。
7. **语音输入与麦克风**：语音模型默认 `medium`，可用 `--asr-model small|medium|large-v3` 或 `ASR_MODEL=small ./scripts/setup_asr.sh` 覆盖。浏览器只在 **HTTPS 或 `http://localhost`** 安全上下文开放麦克风：远程 HTTP 访问时可用 SSH 端口转发 `ssh -L 8080:127.0.0.1:8080 用户@服务器` 后打开 `http://localhost:8080/`，或给服务配置 `--ssl-certfile/--ssl-keyfile`。详见 [docs/m4-web-console.md](docs/m4-web-console.md)。

## 技术栈

- **仿真**：MuJoCo（首个场景：Franka Panda 桌面抓放）；物理 500Hz，控制 ~100Hz
- **渲染/推流**：NVIDIA EGL（GPU，优先）或 Mesa llvmpipe（CPU 回退），关阴影可跑；默认 1280×960 JPEG 75，双路 MJPEG
- **交互/推流**：FastAPI + WebSocket + 单页 HTML 控制台（为 A 路线预留）
- **语音输入**：浏览器 MediaRecorder → `POST /api/asr` → 本地 faster-whisper（GPU float16 / CPU int8 回退）+ 繁转简/领域纠错 → 自动发送指令
- **决策模型**：DeepSeek API（支持视觉帧序列）；`--mock` 规则回退便于离线调试
- **异步**：asyncio + 独立仿真线程（MuJoCo 步进/渲染不阻塞 LLM 调用）
- **骨架**：`pyproject.toml` + `src/ai_robot/{sim,skills,planner,server}` + `docs/`

## 文档导航

- [docs/architecture.md](docs/architecture.md) — 整体方案：分层架构、路线取舍、技术栈、里程碑
- [docs/mujoco-overview.md](docs/mujoco-overview.md) — MuJoCo 能力边界与在项目中的角色
- [docs/route-b-structured-action.md](docs/route-b-structured-action.md) — B 路线「结构化动作式」详解
- [docs/m3-decision-layer.md](docs/m3-decision-layer.md) — M3 决策层：观测/动作 schema、并发与打断时序、实测指标
- [docs/m4-web-console.md](docs/m4-web-console.md) — M4 Web 控制台：推流/WebSocket/ASR 语音/指标面板/GPU 渲染/远程访问说明
- [docs/render-client-protocol.md](docs/render-client-protocol.md) — 云端仿真 + 本地渲染客户端协议（`/ws/render` 状态流，Mac mini 端实现参考）
- [docs/roadmap.md](docs/roadmap.md) — 后续路线：长时记忆（P4）与对话式交互 Agent（P5）的设计与验收标准

## MVP 里程碑

- ✅ **M0** 项目骨架 + 依赖 + 文档
- ✅ **M1** MuJoCo 跑起 Panda 场景，相机能出画面
- ✅ **M2** L1 技能层（IK / 限速 / 平滑）+ 接口：文字指令 → 动作
- ✅ **M3** 接 DeepSeek 决策层：流式观测 + 动作分块 + 可打断
- ✅ **M4** Web 控制台 + 延迟/帧率指标面板 + 本地语音输入 + GPU 离屏渲染
- ⏳ **P4 / M5** 长时记忆：跨指令会话记忆 + 任务内滚动摘要 + 记忆检索
- ⏳ **P5 / M6** 对话式交互 Agent：意图路由（问答/指令/澄清/控制）+ 多轮交流 + 指代消解

## 已知限制与后续 TODO

当前版本偏重“实时执行”，以下两项已列入下一阶段（详见 [docs/roadmap.md](docs/roadmap.md)）：

1. **长时记忆较弱**：`_task_history` 在新指令到来时清空，跨任务没有记忆；单任务内仅记录每轮 plan/ops/status/方块位置，缺少失败尝试、夹爪状态、语义摘要；`max_rounds` 默认 10，超长任务会提前停止。
2. **交互偏固定流水线**：所有输入都当作新指令并抢占当前动作，缺少问答/聊天、意图澄清、指代消解（“把它放回原处”）等对话式 Agent 能力。

## 许可

MIT，见 [LICENSE](LICENSE)。
