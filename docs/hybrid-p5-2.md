# P5-2 分层混合执行进展（2026-12-22，云端实例释放前记录）

> 当前分支：`main`。本文件记录 **DeepSeek 图像拆解/监督 + OpenVLA-OFT 端到端 + 工具执行层 + 腕相机视觉伺服** 的实现状态、评测结果、已知问题和后续计划。
> 关键结果 JSON 与日志已归档到 `docs/env_freeze/hybrid_spatial_results/`（原始 `artifacts/` 不入库）。

## 1. 架构与公平性口径

- **观测公平性**：DeepSeek 监督与视觉伺服只使用图像（256×256 的 front/wrist 相机）+ 指令 + 机器人自身 proprio；**不读取 `body_xpos` 等物体真值坐标**。
  - `HYBRID_DEBUG=1` 下会打印目标物体 GT 仅用于事后诊断，不参与决策。
- **职责分层**：
  - **DeepSeek = Agent**：纯图像任务拆解、阶段判断、工具建议；不允许输出原始 7 维动作。
  - **OpenVLA-OFT = 执行器**：输出 7 维连续动作 chunk（8 步一 query）。
  - **工具层 = 可调用技能执行器**：`retry_grasp`、`grasp_align`、`servo_place`，由 DeepSeek 建议或状态机安全检查触发。
  - **官方 `env.check_success()` = 最终判据**。
- **视觉伺服 = 腕相机 PBVS**：`detect_plate_wrist` + `detect_bowl_body_wrist` 做像素检测，通过相机外参/深度反投影到世界坐标，闭环移动末端对中；成功后释放并再次由官方谓词判定。
- **安全约束**：
  - `grasp_align` 对齐阶段只做 XY + yaw 调整、保持安全高度，不下降；
  - 抓取深度 = 碗底高度 − 0.015 m；
  - 夹持校验依赖连续两帧运动一致性 + 图像确认；
  - 视觉伺服只允许尝试一次，且碗/盘必须不在腕相机边缘的安全像素区内；
  - 抓取/对齐检测失败（`no_count=True`）不消耗调用次数预算。

## 2. 本轮新增/修改文件

新增：

- `src/ai_robot/skills/visual_servo.py`：圆形检测（RANSAC）、碗体/盘子腕相机检测、相机投影/反投影工具。
- `src/ai_robot/skills/tool_executor.py`：`ToolExecutor`、`ToolResult`、`ToolSpec` 及夹爪/垂直移动辅助。
- `src/ai_robot/skills/vla_hybrid.py`：`DeepSeekVisionSupervisor`、`HybridVlaSkill`、工具前置条件/触发状态机、抓取对齐、腕相机伺服。
- `docs/hybrid-p5-2.md`（本文件）与 `docs/env_freeze/hybrid_spatial_results/`。

修改：

- `src/ai_robot/eval/libero_eval.py`：hybrid 模式接入、`--hybrid-no-servo`、`--hybrid-no-tools`（no-tools 同时关闭伺服），输出工具/推理统计。
- `src/ai_robot/libero/backend.py`：新增 `camera_pose(camera)` 返回机器人自身相机位姿与 fovy（只读相机自身位姿，不含物体真值）。

## 3. 当前评测结果（libero_spatial，每任务 1 episode）

**重要说明：以下全部为单 episode 结果，任务级存在明显随机翻转；仅用于阶段性对比，不能替代多 episode 统计。**

| 实验组 | 命令配置 | 成功率 | 通过任务 | 结果文件 |
|---|---|---:|---|---|
| 纯 VLA（历史基线） | `--exec-mode vla` | **6/10** | 0,2,3,4,8,9 | `restore_spatial_all.json` |
| DeepSeek 图像监督 + VLA（无工具、无伺服） | `--exec-mode hybrid --hybrid-no-tools` | **5/10**（修正版） | 0,2,3,5,9 | `ablation_spatial_deepseek_only.json` + `ablation_spatial_deepseek_only_t8fix.json` |
| +工具（无伺服） | `--exec-mode hybrid --hybrid-no-servo` | **3/10** | 2,6,9 | `ablation_spatial_tools_no_servo.json` |
| **完整 hybrid（工具 + 伺服）** | `--exec-mode hybrid` | **8/10** | **1,2,3,4,5,7,8,9** | `hybrid_spatial_final.json` |

完整 hybrid 失败任务：

- **task 0**：220 步超时；同一任务单独重跑纯 VLA 也失败（`vla_spatial_t0_recheck.log`），属于 trial 波动，不是 hybrid 引入的退化。
- **task 6**：`grasp_align` 工具本身成功（15 步对齐，`xy_err=0.010 m`、`rot_err=0.009 rad`，下降成功，抬升 `dz=0.127 m`、`z_rise=0.136 m` 确认夹持，共 55 步），失败发生在后续 VLA 搬运/放置；此前任务 6 单跑曾连续通过（121/126 步）。

### 消融归因（基于日志）

- **伺服是当前最明确的增益**：完整 hybrid 中 task1（`servo_place ok steps=30`）、task3（`steps=17`）、task5（`steps=33`）、task8（伺服 31 步中触发成功）都靠伺服通过；关闭伺服后这 4 个任务全部失败。
- **工具层收益不稳定**：`grasp_align` 会抢占 VLA 轨迹。最典型是 task3：no-tools 组 VLA 用 72 步直接成功；无伺服组触发 `grasp_align` 成功抓取（49 步）后，因没有伺服精修放置而失败。工具触发应更保守，避免在 VLA 本来能顺畅完成的任务上过早接管。
- **no-tools 5/10 vs 纯 VLA 6/10 基本属于单次波动**：no-tools 组 `tools=0, servo_runs=0`，动作完全来自 VLA；但纯 VLA 自己重跑 task0 也失败，且任务 0/4/5 在两次运行间翻转。若按纯 VLA 重跑结果计也会是 5/10。
- **修正说明**：`--hybrid-no-tools` 最初遗漏联动关闭伺服，导致 task8 意外触发 1 次伺服并通过；已修复为 no-tools 同时禁用 `servo_enabled`，并单独重跑 task8 为失败，因此严格 no-tools 结果为 **5/10**。

## 4. 关键实现细节备忘

- `grasp_align` 前置条件：目标碗必须在腕相机视野内（安全像素范围）、重建桌面高度 `z <= 1.035 m`（高柜/高台任务交给 VLA）、尺度合理；拒绝不消耗 `max_calls`。
- 碗沿抓取方向：在 16 个候选方向中按净空评分选择（任务 6 选择 `+y` 方向，避开 `wooden_cabinet_1`）。
- 抓取后持物状态：工具成功后初始化 `_grasp_track/_held_confirmed`，避免主循环立即误判空爪；运动一致性要求连续 2 帧、`px_err <= 12`、`r_err <= 8`、位移 ≥ 0.03 m。
- 盘子检测：红色条纹点做 RANSAC 圆拟合 + 白盘面验证，替代原 bbox 中心法（原方法遮挡时会偏约 9 cm）。
- `servo_place` 检测失败返回 `no_count=True`，不占用调用预算；腕相机像素安全区 `[24, 224]` 之外暂不触发伺服。
- `retry_grasp`：张爪→抬升→回初始观察位姿；仅在夹爪闭合持物且运动一致性连续失败 ≥4 次后执行。
- `detect_bowl_body_wrist` 仍偶尔会出现半径 73–87 px 的合并伪拟合，目前靠自动触发的半径窗口 28–55 px 和 `min_fill=0.65` 规避，仍需加固。

## 5. 复现命令

```bash
# 完整 hybrid（10 任务）
HYBRID_DEBUG=1 OPENVLA_MODEL_DIR=/hy-tmp/models/oft-spatial \
.venv-libero/bin/python -u -m ai_robot.eval.libero_eval \
  --suite libero_spatial --tasks all --episodes 1 \
  --exec-mode hybrid --verbose --out artifacts/hybrid_spatial_final.json

# 消融：DeepSeek 监督 + VLA，无工具/无伺服
HYBRID_DEBUG=1 OPENVLA_MODEL_DIR=/hy-tmp/models/oft-spatial \
.venv-libero/bin/python -u -m ai_robot.eval.libero_eval \
  --suite libero_spatial --tasks all --episodes 1 \
  --exec-mode hybrid --hybrid-no-tools --verbose \
  --out artifacts/ablation_spatial_deepseek_only.json

# 消融：工具 + VLA，无伺服
HYBRID_DEBUG=1 OPENVLA_MODEL_DIR=/hy-tmp/models/oft-spatial \
.venv-libero/bin/python -u -m ai_robot.eval.libero_eval \
  --suite libero_spatial --tasks all --episodes 1 \
  --exec-mode hybrid --hybrid-no-servo --verbose \
  --out artifacts/ablation_spatial_tools_no_servo.json
```

日志归档（`docs/env_freeze/hybrid_spatial_results/`）：

- `hybrid_spatial_final.log/.json`
- `ablation_spatial_deepseek_only.log/.json`
- `ablation_spatial_deepseek_only_t8fix.log/.json`
- `ablation_spatial_tools_no_servo.log/.json`
- `restore_spatial_all.json`、`vla_spatial_t0_recheck.log`

## 6. 后续计划（下次云实例恢复后）

1. **多 episode 统计**：对 task 1/3/5/8（伺服增益）和 task 0/4/6（波动）做 3–5 episode，得到均值±方差，区分能力差异与单次噪声。
2. **保守化 `grasp_align` 触发**：考虑仅在多次抓取失败/明确空抓后触发，减少对 VLA 本来能完成任务的抢占（task3 反例）。
3. **加固碗体检测**：抑制 r=73–87 px 合并伪拟合（半径上限、内点比例、多帧中心一致性）。
4. **补齐特权坐标上限组**：用于报告中量化“图像-only 方法距离特权上界还差多少”。
5. 提交/同步本次代码后，云端 `~/.bashrc` 的 `DEEPSEEK_API_KEY`、`/hy-tmp/models/oft-spatial`、`.venv-libero` 等环境资产按 `docs/env_freeze/README.md` 恢复；模型与 CUDA wheels 已在阿里云盘 `/Private_Cloud/AI_Robot/`。
