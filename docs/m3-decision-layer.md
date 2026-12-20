# M3 决策层：DeepSeek + 流式观测 + 动作分块 + 可打断

## 1. 模块分工

| 模块 | 作用 |
|------|------|
| `planner/observation.py` | `ObservationStream`（线程安全的最新观测槽，10Hz 持续更新）+ `build_observation()` + JPEG 编码 |
| `planner/deepseek.py` | `DeepSeekClient`（OpenAI 兼容 `/chat/completions`）+ 多轮系统提示词 + `DeepSeekPlanner`（JSON 校验重试、空内容自动翻倍 max_tokens 重试）；默认 `reasoning_effort="none"` 关闭思考 |
| `planner/schema.py` | `Plan` 数据类 + `validate_plan()` 安全护栏 |
| `planner/mock.py` | 规则版回退（`--mock` 或 API 不可用） |
| `planner/executor.py` | `PlanExecutor`：顺序执行 chunk；被抢占时抛 `Interrupted`，由平滑器保持连续 |
| `planner/agent.py` | `PlannerAgent`：L3 指令队列、L2 决策线程（多轮闭环）、L0/L1 仿真执行线程、任务上下文/历史/起点记录 + CLI |

模型配置读取顺序：环境变量 `DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL` → `~/.bashrc` 里的 `export DEEPSEEK_*`（`load_bashrc_env()` 会手动解析文件，因为非交互 ssh 不会 source `.bashrc`）→（旧配置兜底）`~/.pi/agent/models.json` 的 `providers.deepseek`。默认 `https://api.deepseek.com/v1`，模型名取 `DEEPSEEK_MODEL`（缺省 `deepseek-flash`）。

> 非交互调用（`ssh host 'cmd'`、CI、被脚本拉起的服务）拿不到 `.bashrc` 的值，因为它开头有 `[ -z "$PS1" ] && return` 交互守卫。要让所有场景都拿到环境变量，推荐把 key 写进 `/etc/environment`（`KEY=value`，不加 `export` 前缀），由 pam_env 在每个 ssh 会话启动时注入。

推理强度：默认发送 `reasoning_effort="none"`（关闭 thinking，`reasoning_tokens=0`），可用 `--reasoning default|low|medium|high` 或环境变量 `DEEPSEEK_REASONING_EFFORT` 覆盖；实测 `minimal` 不会真正关闭思考。

## 2. 流式观测（模型输入）

`ObservationStream` 在仿真线程里按 10Hz 发布最新结构化观测（真值），决策线程永远读取最新一份：

```json
{
  "time": 1.51,
  "robot": {
    "ee_pos": [0.498, -0.149, 0.334],
    "ee_quat": [0.0, 0.0, 1.0, 0.0],
    "gripper_open": 1.0,
    "joint_pos": [...],
    "joint_vel": [...]
  },
  "objects": {
    "blocks": {
      "red_block": {"pos": [0.5, 0.0, 0.2399], "size": 0.04},
      "green_block": {"pos": [0.36, 0.0, 0.2399], "size": 0.04},
      "blue_block": {"pos": [0.64, 0.0, 0.2399], "size": 0.04}
    },
    "bins": {
      "blue_bin": {"center": [0.5, 0.22, 0.245], "rim_z": 0.27, "inner_half": 0.072},
      "green_bin": {"center": [0.5, -0.22, 0.245], "rim_z": 0.27, "inner_half": 0.072}
    },
    "red_block": {"pos": [0.5, 0.0, 0.2399], "size": 0.04},
    "blue_bin": {"center": [0.5, 0.22, 0.245], "rim_z": 0.27, "inner_half": 0.072}
  },
  "table_z": 0.22
}
```

`--vision` 时还会附带 `front` 相机 JPEG 帧序列（默认 3Hz 更新、每次请求带最近 2 帧，base64 `image_url`），与结构化状态互补；Web 控制台下直接复用推流帧，不额外渲染。

## 3. 动作分块（模型输出）

```json
{
  "plan": "简短计划说明",
  "status": "in_progress",
  "chunk": [
    {"op": "pick"},
    {"op": "move_to", "pos": [0.5, 0.36, 0.42], "quat": "top_down", "gripper": 0.0},
    {"op": "move_to", "pos": [0.5, 0.36, 0.245], "quat": "top_down", "gripper": 0.0},
    {"op": "set_gripper", "open": 1.0},
    {"op": "move_to", "pos": [0.5, 0.36, 0.42], "quat": "top_down", "gripper": 1.0}
  ]
}
```

可用 `op`：

| op | 说明 |
|----|------|
| `pick` / `place` / `pick_and_place` / `home` | 高层技能，直接复用 L1 |
| `move_to` | 目标 `pos=[x,y,z]`，`quat` 默认 `"top_down"`，也支持 `"keep"`（保持当前朝向）或四元数 `[w,x,y,z]`；`gripper` 省略=保持 |
| `set_gripper` | `open`: 0=闭合, 1=张开 |
| `wait` | `seconds`: 0–3 |

**安全护栏**（`validate_plan`）：只允许白名单 op；chunk ≤ 20（提示词建议每轮 ≤ 8）；工作空间限幅 `x∈[0.28,0.82] y∈[-0.42,0.42] z∈[0.23,0.72]`；`quat` 归一化；数值参数 clamp；JSON 非法时自动带上错误信息重试，模型空内容时自动翻倍 `max_tokens`（默认 4000，最多 8192）重试。

## 4. 多轮闭环与可打断时序

```
L3 用户指令 ──► 任务上下文（原始指令/起点/历史）
                     ▼
L2 决策线程：读最新观测 + 历史 ──► DeepSeek（每轮一小段 chunk）
                     │ 输出经校验的 Plan（含 status=in_progress/done）
                     ▼
               PlanExecutor（pending 槽，新计划覆盖旧计划）
                     │ submit 时若正在执行：set cancel_event
                     ▼
仿真线程：执行 chunk ──(每个控制 tick 检查 cancel_event)──► Interrupted
                     │ chunk 完成且 status=in_progress → 记录历史，自动请求下一轮
                     │ status=done → 任务完成
                     ▼
              新计划 move_to_pose 从当前 q 重新 IK
              平滑器保留当前 q/v → 速度/加速度连续，无跳变
```

- 决策期间仿真/执行线程不阻塞（实时节奏下机器人继续按旧计划运动）
- 每轮执行完把最新观测 + 已执行轮次历史（含起点位置、每轮 ops 和执行后方块位置）交给模型续规划
- 新用户指令到来时抢占旧计划、平滑衔接并重置任务上下文/历史
- 空闲时持续按实时节奏步进，保持观测流更新
- 执行误差补偿：控制器加入重力/科氏力前馈（`qfrc_bias / kp`），TCP 静差从约 10mm 降到 <0.1mm

## 4.1 P1 实时性优化（流式 + 预取 + 即时打断）

为接近 Skydive 式“边看边想边做”的连续体验，在原有串行回合上增加了三层流水线：

1. **流式规划（边生成边执行）**
   `DeepSeekClient.chat_json_stream()` 使用 SSE（`stream=true`）接收模型输出；`ChunkOpExtractor` 增量扫描 `chunk` 数组，每解析出一个完整对象就经 `validate_op()` 校验并 `Plan.push_op()` 推给执行器。执行器在收到第一个合法 op 时即开始动作，不等整段 JSON 返回。日志中会看到 `[L1] (1/N) ...` 先于 `[L2] 规划完成` 出现。
2. **后台预取下一轮（消除轮间停顿）**
   当前轮定稿且 `status=in_progress`、正在执行时，`PlannerAgent._maybe_request_prefetch()` 立刻在后台发起下一轮规划（上下文标记上一轮“正在执行中，即将完成”，要求模型基于预期终态续规划）。预取计划通过 `PlanExecutor` 的 `deque` 队列排队，当前轮结束的同一时刻立即被 `claim()` 接续执行，不再等一次 LLM 往返；预取失败自动回退为常规续规划（最多重试 2 次）。
3. **新指令即时抢占**
   `submit_instruction()` 立即取消在途 LLM 流（`PlanningCancelled` + 关闭活跃响应）、清空旧预取计划、设置执行器 `cancel_event`；当前动作在下一控制 tick 中断，`SkillController.hold()` 按加速度限幅平滑减速并原地保持，随后直接开始新指令的流式规划。

实测（`--fast`，`--reasoning none`）：
- 两段任务“先放箱子前面、再放箱子后面”：第 1 轮执行中后台预取第 2 轮（延迟 ~1.0s 完全隐藏在动作时间里），第 1 轮结束瞬间直接开始 `[L1] (1/1) pick`（第 2 轮），轮间无等待。
- 定时打断 `--interrupt-cmd "回原点" --interrupt-after 1.5`：t=1.50s 当前动作立即中断并保持，新指令流式规划首个 `home` op 随即执行。
- 单轮 `pick_and_place`：首个 op 在规划返回前即开始执行（日志顺序 `[L1] (1/1)` 早于 `[L2] 规划完成`）。

## 4.2 P2 感知与节奏优化

1. **更高频、带时间戳序列的视觉观测**
   - `--vision-hz` 默认提高到 **3Hz**（可调到 3–5Hz），`--vision-frames` 控制每次请求附带的最近帧数（默认 2）。
   - `Observation` 携带 `image_time` 与 `image_frames: [(t, jpeg), ...]`（旧→新），`DeepSeekPlanner._build_messages()` 将每帧以 `视觉帧 t=...s:` 文本标签 + `image_url` 依次送入同一条 user 消息；系统提示要求“以最后一帧为当前状态、前面帧看趋势，精确坐标以结构化观测为准”。
2. **更短的动作分块**
   - 系统提示从“建议 ≤8 op”改为“通常 1–4 op，硬上限 20”，要求把大任务拆成短 chunk 以便流式首动作更快；同时要求 chunk 在清晰稳定状态收尾（抓取抬稳后、或松开抬起后），避免半完成状态。
   - 预取上下文新增强提示：随附观测可能采自上一轮执行中途，必须基于上一轮 ops 的预期终态规划，避免模型根据旧观测重复动作。
3. **等待期待命微动作**
   - 当机器人未夹持物体且末端高度安全（gripper_open≥0.8、ee_z≥0.34）且在等待规划（planner busy / pending work）时，控制器以 0.5Hz 极小幅度摆动基座关节与腕部（关节幅度约 0.008–0.012rad，毫米级），避免画面完全静止；新计划到达时 `stop_idle()` 立即恢复保持并平滑衔接到动作。

P2 实测：
- `--vision --vision-hz 3` 多帧请求成功（tokens 从 ~1500 增至 ~1850；首轮 0.56s 返回并流式执行）。
- 两段定位任务仍稳定完成（2 轮，19.84s），预取计划不再因旧观测重复 `pick`。
- 实时模式完整抓放 10.72s 正常完成，无控制异常。

## 5. 实测指标（本机）

- 观测流：10Hz；状态+物体真值，可选 3Hz 图像（默认每次附带最近 2 帧）
- 简单抓放：1 轮 `status=done`，LLM 0.33s（`--reasoning none`，tokens ~1.5k；开思考时约 0.5s），`--vision` 0.56s
- 开放长任务"四方位放置 + 回起点 + 每次松爪重抓"：
  - 关闭思考后 5 轮自动续规划（前/后/左/右/起点），每轮延迟 0.66–1.15s（总 ~4.9s，此前每轮 0.67–5.0s），tokens 每轮 ~1.6–2.5k
  - 仿真 47.2s（fast），无警告，最终方块 `[0.4936,-0.1502,0.2399]`（起点 `[0.5,-0.15,0.24]`）
  - 视频 `artifacts/open_task_2.mp4`：1006 帧 / 20fps / 1280×480
- 打断连续性：抢占前后最大指令关节速度 `1.200 rad/s`（限幅 1.2，无跳变）
- 控制器重力补偿后 TCP 到位误差约 0.02–0.2mm（此前约 10mm）
- 动作分块：高层技能 chunk（1 op）或位姿级 chunk（5–7 ops）均可执行
- 箱内抓取 / 翻面放桌（"扔进箱子→捡起翻面→放旁边桌子"）：关闭思考后 1 个规划调用 0.92s 完成 `pick_and_place+pick+flip+放桌`（+空确认轮 0.42s），最终方块 `[0.4936,0.09,0.2399]`；此前开思考 1 轮完成需 2.41s；视频 `artifacts/open_task_3.mp4`（543 帧 / 20fps）

## 6. 命令

```bash
# 单条指令（DeepSeek 决策）
python -m ai_robot.planner.agent --cmd "把方块放进箱子"
# 可选：--vision  --fast  --mock  --obs-hz 10
# 推理控制：--reasoning none(默认关闭思考) | default(模型默认思考) | low/medium/high

# 开放指令（多轮闭环示例：四个方位 + 放回起点）
python -m ai_robot.planner.agent \
  --cmd "把红色方块分别放到蓝色箱子的前后左右四个方位,然后再将红色方块放回起点.每次放置都要松开机械爪,放好之后再加起来" \
  --video artifacts/open_task_2.mp4

# 含翻面动作（flip）的开放任务
python -m ai_robot.planner.agent \
  --cmd "先把红色方块扔进蓝色箱子,然后再捡起来,上下翻个面,放在旁边的桌子上" \
  --video artifacts/open_task_3.mp4

# 其它开放指令（位姿级规划示例）
python -m ai_robot.planner.agent --cmd "把红方块放到箱子旁边的桌面上，不要放进箱子"

# 可打断演示：仿真时间 1.5s 时用"回原点"打断
python -m ai_robot.planner.agent --cmd "把方块放进箱子" \
  --interrupt-cmd "回原点" --interrupt-after 1.5 \
  --video artifacts/m3_interrupt.mp4

# 交互模式：运行中在 stdin 输入新指令即可打断重规划（quit 退出）
python -m ai_robot.planner.agent --cmd "把方块放进箱子" --interactive
```

## 7. 已知限制与后续演进

当前决策层仍是“单一任务、指令式”的闭环，两项主要限制已列入 [roadmap.md](roadmap.md)：

1. **长时记忆较弱**：`_task_history` 仅在当前指令内累积，`submit_instruction()` 新指令到来时会清空；历史只保存每轮 `plan/ops/status/cube_pos_after/time`，未记录夹爪状态、其他物体位置、失败/中断尝试与语义摘要；`max_rounds` 默认 10，超长任务会提前终止。后续 P4 将引入持久化会话记忆 + 任务内滚动摘要 + 检索。
2. **交互偏固定流水线**：所有输入都直接当作新指令并抢占当前动作，没有问答/聊天、意图澄清和指代消解。后续 P5 将增加 L3 对话式 Agent / 意图路由层，明确区分 `command / question / clarify / control / modify`，其中问答不打断执行，动作规划仍复用现有流式 Planner 与安全护栏。
