# AI_Robot

一个**具身智能仿真系统 + 大模型控制**的实验项目：用 MuJoCo 搭建机器人仿真环境，接入大模型（LLM/VLM）作为决策大脑，让用户用自然语言驱动机器人完成任务，并追求接近 OpenAI Skydive 的**实时、流畅、可打断**的交互体验。

> 当前阶段：**M0–M3 已完成**（DeepSeek 多轮闭环决策层：流式观测 + 动作分块 + 可打断，支持开放式长任务）。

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
pip install -e .

# 2) 拉取 Franka Panda 模型（mujoco_menagerie，sparse checkout）
./scripts/fetch_assets.sh

# 3) 跑 M1 演示：步进物理并离屏渲染一帧到 artifacts/m1_frame.png
python -m ai_robot.sim.demo --steps 500

# 4) 预览 M2 任务场景：桌面 + 方块 + 箱子，front / wrist 两路相机
python -m ai_robot.sim.preview

# 5) M2 完整抓放：文字指令 -> 技能（IK + 平滑限速），快照存到 artifacts/m2_run/
python -m ai_robot.skills.pick_place --cmd "把方块放进箱子"

# 6) 录一段完整视频（左 front + 右 wrist，默认 30fps）→ artifacts/m2_pick_place.mp4
python -m ai_robot.skills.pick_place --cmd "把方块放进箱子" \
  --video artifacts/m2_pick_place.mp4
# 可选：--video-view both|front|wrist  --video-fps 30

# 7) M3 DeepSeek 决策层：自然语言 -> 多轮动作分块（需要 DeepSeek key）
#    默认读取环境变量 DEEPSEEK_API_KEY 或 ~/.pi/agent/models.json
python -m ai_robot.planner.agent --cmd "把方块放进箱子"
# 可选：--vision (附带 front 帧)  --mock (规则回退)  --fast (不等实时)
#       --max-rounds 10 (单任务最多自动续规划轮数)

# 7b) 开放长任务（多轮闭环规划示例）
python -m ai_robot.planner.agent \
  --cmd "把红色方块分别放到蓝色箱子的前后左右四个方位,然后再将红色方块放回起点" \
  --video artifacts/open_task_2.mp4

# 8) M3 可打断演示 + 录像：仿真 t=1.5s 时用"回原点"打断当前抓放
python -m ai_robot.planner.agent --cmd "把方块放进箱子" \
  --interrupt-cmd "回原点" --interrupt-after 1.5 \
  --video artifacts/m3_interrupt.mp4
# 交互输入：--interactive（运行中从 stdin 输入新指令即可打断重规划）
```

## 技术栈（起步）

- **仿真**：MuJoCo（首个场景：Franka Panda 桌面抓放）
- **交互/推流**：FastAPI + WebSocket + 简单 HTML 控制台（为 A 路线预留）
- **模型**：DeepSeek API（支持视觉帧）；先做 mock 层便于离线调试
- **异步**：asyncio + 独立仿真线程（MuJoCo 步进不阻塞）
- **骨架**：`pyproject.toml` + `src/ai_robot/{sim,skills,planner,server}` + `docs/`

## 文档导航

- [docs/architecture.md](docs/architecture.md) — 整体方案：分层架构、路线取舍、技术栈、里程碑
- [docs/mujoco-overview.md](docs/mujoco-overview.md) — MuJoCo 能力边界与在项目中的角色
- [docs/route-b-structured-action.md](docs/route-b-structured-action.md) — B 路线「结构化动作式」详解
- [docs/m3-decision-layer.md](docs/m3-decision-layer.md) — M3 决策层：观测/动作 schema、并发与打断时序、实测指标

## MVP 里程碑

- ✅ **M0** 项目骨架 + 依赖 + 文档
- ✅ **M1** MuJoCo 跑起 Panda 场景，相机能出画面
- ✅ **M2** L1 技能层（IK / 限速 / 平滑）+ 接口：文字指令 → 动作
- ✅ **M3** 接 DeepSeek 决策层：流式观测 + 动作分块 + 可打断
- **M4** Web 控制台 + 延迟/帧率指标面板

## 许可

MIT，见 [LICENSE](LICENSE)。
