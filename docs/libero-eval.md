# LIBERO 评测（P3）

在标准 benchmark [LIBERO](https://libero-project.github.io/) 上评测本项目的
L2/L3 决策层（DeepSeek 规划 → L1 技能执行 → 官方判定）。

- 环境安装：`./scripts/setup_libero_env.sh`（独立 `.venv-libero`，与主环境隔离）
- 单任务：`.venv-libero/bin/python -m ai_robot.libero.llm_run --suite libero_spatial --task 0`
- 批量 + 报告：`.venv-libero/bin/python -m ai_robot.eval.libero_eval --suite libero_spatial --tasks 0-4`
- P1 脚本化验收（不接大模型）：`.venv-libero/bin/python -m ai_robot.libero.scripted --suite libero_spatial --task 0`

## 观测口径（重要）

评测按**观测档位**分三档，**不同档位之间不可直接比较**：

| 档位 | 观测输入 | 状态 |
|---|---|---|
| **gt** | 真值结构化观测：物体/容器世界坐标、夹爪开合、`success` 标志（由 `SceneSpec` + 仿真真值生成，见 `planner/observation.py` 的 spec 路径） | ✅ 当前实现 |
| **vla** | 观测 → 开源 VLA（如 OpenVLA）出动作 → 回灌本项目 L1 | ⏳ P4 预留 |
| **image** | 原始相机像素（agentview / wrist）直接给多模态 LLM | ⏳ P4 预留 |

**为什么 gt 档不能与 OpenVLA 等纯视觉方法的数字直接对比**：

1. gt 观测是 **privileged info**（直接读仿真真值坐标，无噪声、无遮挡、无视野限制），
   纯视觉方法要从像素里恢复这些信息，难度完全不同；
2. 成功判定虽然都用 LIBERO 官方 `check_success()`，但动作空间不同：
   本项目是「LLM 出符号动作 → 技能状态机执行」（op 级语义），
   VLA 是「端到端连续动作」（7-DoF 控制级）；
3. 轮次预算、重试策略不同：本项目允许多轮闭环重规划（默认 20 轮）。

因此本项目的 gt 数字回答的是「**决策层在拿到真值时能否正确理解任务并规划到成功**」，
衡量的是 L2/L3（任务理解 + 规划 + 闭环恢复），不是感知或底层控制。

## 指标定义

| 指标 | 定义 |
|---|---|
| `success` | LIBERO 官方 `env.check_success()`（bddl 目标谓词，如 `On(bowl, plate)`），**不是**我方几何判定 |
| `rounds` | L2 续规划轮数（模型返回 `status=in_progress` 则继续；后端 `check_success=True` 会短路结束） |
| `tokens` | DeepSeek 输入+输出 token 累计（决策层 + 意图分类） |
| `wall` / `sim_time` | 墙钟秒 / 仿真秒 |
| `error` | trial 异常（基础设施问题，与「任务失败」不同；报告退出码 1 当且仅当有 error） |

JSON 报告（默认 `artifacts/libero_eval_<suite>.json`）包含 config、summary（总体
+ 分任务成功率）与逐 trial 明细（含物体终点坐标）。

## 参数

```bash
--suite libero_spatial|libero_object|libero_goal|libero_10|...   # 默认 libero_spatial
--tasks 0-4 | 0,2,5 | all     # 默认 0-4（已验证区间）
--episodes N                   # 每任务依次跑前 N 个初始状态（每任务最多 50 个）
--max-rounds 20                # 单任务最多自动续规划轮数
--reasoning none|default|low|medium|high   # DeepSeek 推理强度（默认 none）
--verbose                      # 打印 agent 全量 L1/L2 日志
--out <path>                   # JSON 报告路径
--mock                         # 规则 mock，仅验证连通性（不认 LIBERO 场景，预期失败）
```

## 当前结果（gt 档，`libero_spatial` task 0–4，episode 0）

| 来源 | 成功率 | 说明 |
|---|---|---|
| P1 脚本化（计划硬编码） | **4/5 = 80%** | 验证 L0/L1 技能在 LIBERO 上可抓放 |
| P2/P3 DeepSeek 端到端 | **4/5 = 80%** | 单 trial 墙钟 8–12s（成功任务），约 2.8k tokens/trial |

- task 0–3：全部 1 轮通过；DeepSeek 能正确推理空间关系（"between the plate and
  the ramekin" → 选对 bowl）。
- task 4（柜子顶层的碗）：**已知限制**。物体不在桌面，`grasp_z` 按桌面假设；
  受限空间内夹爪受柜顶干涉，pick 与手动 move_to 抓取均失败。闭环恢复链路本身
  正常（失败回灌 → 分步重规划 → 预取均工作），失败属物理/技能层限制。
- 复现：`.venv-libero/bin/python -m ai_robot.eval.libero_eval --suite libero_spatial --tasks 0-4`

## 已知限制与后续（P4 预留）

1. **task 4 类受限空间抓取**：需要按 receptacle 生成的 `grasp_z`（非桌面假设）
   或进入策略；
2. **libero_goal / libero_10**：含抽屉开关等动作，需要新 op（如 `open_drawer`）
   → 现有 op 词汇只覆盖 pick/place/move_to/flip 家族，先跑 libero_spatial /
   libero_object；
3. **vla / image 档**：接入视觉观测（`--vision` 链路已存在）与 VLA 动作回灌；
4. **多 episode 统计**：`--episodes` 已支持（每任务 50 个初始状态），
   正式报告建议 ≥10 episodes/task 以降低单初始状态的偶然性。

## 相关代码

```
src/ai_robot/eval/libero_eval.py    批量 runner + 汇总报告（run_trial/summarize）
src/ai_robot/libero/llm_run.py      单任务 CLI（复用 run_trial）
src/ai_robot/libero/scripted.py     P1 脚本化验收（不接大模型）
src/ai_robot/libero/backend.py      SimBackend 实现 + SceneSpec 生成
src/ai_robot/planner/observation.py spec 路径观测（gt 档数据源）
src/ai_robot/planner/deepseek.py    build_system_prompt(spec) 场景化提示
```
