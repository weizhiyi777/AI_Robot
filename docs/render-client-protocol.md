# 本地渲染客户端协议（方案 2：云端仿真 + 本地渲染）

云端只跑 MuJoCo 仿真、控制、决策和 ASR，不再生成视频流；本地客户端（如 Mac mini）
通过 WebSocket 接收**场景状态**（关节角、时间、物体位置），用同一份 MuJoCo 模型
在本地重建场景并渲染 front / wrist 两路画面。

## 启动服务端

```bash
# 推荐：关闭云端 JPEG 推流，只推送状态（默认 30 Hz，可调）
python -m ai_robot.server --cmd "把方块放进箱子" --no-stream --state-hz 30

# 仍保留云端推流（兼容原来的浏览器控制台）
python -m ai_robot.server --cmd "把方块放进箱子" --stream-fps 15
```

- `--no-stream`：不渲染/不编码云端 JPEG，`/frame/*` 返回 503；若同时开 `--vision`，
  仍会按 `--vision-hz` 渲染 front 供模型视觉使用。
- `--state-hz`：状态回调频率（仿真线程内采样，默认 30，范围建议 15–60）。
- 控制/语音/指标仍走原有 HTTP + `/ws`，不受影响。

## 接口

### 1. WebSocket `/ws/render`

连接后服务端立即下发 `render_hello`，随后持续推送 `render_state`。
只保留最新状态：客户端慢时自动跳过中间帧，不会积压旧状态。

握手消息（示例）：

```json
{
  "type": "render_hello",
  "protocol": "ai-robot-render/1",
  "model": {
    "builder": "ai_robot.sim.scene.build_task_model",
    "scene_path": null,
    "nq": 16,
    "nv": 15,
    "nbody": 13,
    "ngeom": 89,
    "cameras": ["front", "wrist"]
  },
  "state_hz": 30.0,
  "render_hint": {
    "width": 1280,
    "height": 960,
    "fps": 30,
    "shadows": true,
    "jpeg_quality": 75
  }
}
```

状态消息：

```json
{
  "type": "render_state",
  "seq": 123,
  "wall_time": 1720000000.123,
  "sim_time": 12.345,
  "qpos": [ ... 16 个 float ... ],
  "qvel": [ ... 15 个 float ... ],
  "cube_pos": [0.5, -0.15, 0.24],
  "hand_pos": [0.45, 0.0, 0.5],
  "phase": "execute",
  "round": 1
}
```

| 字段 | 说明 |
|---|---|
| `seq` | 服务端单调递增序号，用于丢弃/检测跳帧 |
| `sim_time` | 仿真时间（秒），也可用 `wall_time` 做本地插值时钟 |
| `qpos` | MuJoCo 完整 `qpos`（当前任务 16 维：Panda 7 臂 + 2 指 + 方块 free joint 7） |
| `qvel` | MuJoCo 完整 `qvel`（15 维），可用于外推/平滑，可选 |
| `cube_pos` / `hand_pos` | 方便 HUD 或调试，渲染不依赖 |
| `phase` / `round` | 决策阶段/轮次，方便 HUD |

客户端可发送：

| 消息 | 说明 |
|---|---|
| `{"type":"ping"}` | 返回 `{"type":"pong"}` |
| `{"type":"set_hz","hz":30}` | 调整该连接状态推送频率（1–120 Hz），返回 ack |
| 其它 | 返回 `{"type":"ack","ok":false,"error":"..."}` |

### 2. HTTP `GET /api/render/state`

返回最新一份状态（无图像），便于调试或简单轮询客户端；尚无状态时 503。

## 本地重建与渲染（参考）

客户端使用同一仓库代码（或锁定版本）构造模型：

```python
import json
import mujoco
from ai_robot.sim.scene import build_task_model
from ai_robot.sim.env import PandaSim

# 1. 建立本地模型（与云端同源：默认 cube 起点即为任务初始场景）
sim = PandaSim(model=build_task_model())
sim.set_shadows(True)            # 可选；画面质量与性能取舍
renderer = mujoco.Renderer(sim.model, height=960, width=1280)
cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
opt.sitegroup[:] = 0             # 不显示 tcp 等 site，与云端一致

# 2. 收到 render_state 后：
def apply_state(st):
    sim.data.qpos[:] = st["qpos"]
    sim.data.qvel[:] = st["qvel"]
    sim.data.time = st["sim_time"]
    mujoco.mj_forward(sim.model, sim.data)   # 只做运动学，不需要 mj_step

def render(camera_name):
    renderer.update_scene(sim.data, camera=camera_name, scene_option=opt)
    return renderer.render()                 # (H, W, 3) RGB uint8
```

- 相机名固定为 `front`（固定全局相机）和 `wrist`（装在 `hand` 上）。
- 只做渲染时只需 `mj_forward`，**不要**在本地 `mj_step`（物理仍由云端负责）。
- 状态以 30 Hz 到达，本地可按 30/60 FPS 循环渲染：用最近两帧 `qpos` 按时间插值
  （或直接复用最新帧）可让画面更顺滑；状态序号没变时无需重算太多。
- 如需显示图像到本地浏览器：本地再起 HTTP/WS 服务或直接用本机窗口显示即可；
  本地回环/局域网带宽足够，不需要再走公网视频。

## macOS（Mac mini 4）注意事项

- 不要运行 Linux 专用的 `scripts/setup_gpu_render.sh`；`env.py`/`scene.py` 已改为仅在
  Linux 默认 `MUJOCO_GL=egl`，macOS 交给 MuJoCo 原生 GLFW/OpenGL 后端。
- 需要图形登录会话（有 WindowServer），纯 SSH 后台可能无法创建 OpenGL 上下文；
  必要时在已登录的桌面会话/LaunchAgent 中启动渲染客户端，或改用 CGL 离屏上下文。
- 建议先做最小验证：构造模型 + 连续渲染 100 帧，确认耗时与上下文正常。
- 协议不要求客户端运行 ASR/LLM；本地只做渲染，语音/决策/仿真仍在云端。
- 如果浏览器不在 Mac mini 本机（例如局域网另一台电脑），可让本地渲染器在局域网内
  提供画面（局域网 720p@30 双路通常没问题）；避免再经公网转发画面。

## 兼容性

- `qpos`/`qvel` 长度由握手 `model.nq`/`model.nv` 给出；若客户端模型不一致，
  应在启动时对比并报错（例如 `nq != 16` 说明模型/版本不匹配）。
- 旧的 MJPEG（`/video/*`）、按帧拉取（`/frame/*`）、浏览器控制台、`/ws` 控制通道
  全部保留；默认服务行为不变，只有加 `--no-stream` 才关闭云端 JPEG 渲染。
