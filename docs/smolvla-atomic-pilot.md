# SmolVLA 原子子任务 pilot（`smol_atomic_ft1`）

## 数据集

- 路径：`/hy-tmp/data/HuggingFaceVLA/smol-libero-atomic`
- 规模：250 episodes / 26,042 frames / 5 tasks / 20Hz
- 组成：50 条完整任务 episodes（task_index 0）+ 200 条原子子任务 episodes（task_index 1–4）
  - `pick up the cream cheese box`
  - `place the cream cheese box in the basket`
  - `pick up the butter`
  - `place the butter in the basket`
- 构建脚本：`scripts/build_atomic_subtasks.py`；构建摘要：`meta/atomic_pilot_summary.json`

## 训练配置（2026-12-24 20:53 启动）

- 初始化：`/hy-tmp/smol_min_ft5/checkpoints/015000/pretrained_model`（单任务 7/10 最佳 checkpoint）
- 输出：`/hy-tmp/smol_atomic_ft1`
- steps：5000；batch_size：16；num_workers：4；seed：7
- save_freq：2500（预期 ck2500、ck5000）
- log_freq：100；wandb：关闭；policy.device：cuda
- 环境变量：`HF_HUB_OFFLINE=1`，`HF_DATASETS_CACHE=/hy-tmp/hf_cache/datasets`
- 启动脚本：`/hy-tmp/run_atomic_train.sh`
- 日志：`/hy-tmp/logs/smol_atomic_ft1.log`
- 状态：`/hy-tmp/logs/smol_atomic_ft1.status`（结束写入 `END ... rc=...`）
- PID 文件：`/hy-tmp/logs/smol_atomic_ft1.pid`

启动后观测：约 1.50 s/step，GPU 100% / 约 7.1GB；lerobot 因 steps=5000 < scheduler num_decay_steps=30000 自动将 warmup 1000→166。step 100 时 loss=0.093、lr=3.1e-05、epoch 0.06（约 3 epoch 总量）。

## 训练结果（已完成）

- 结束时间：2026-12-24 23:10:05，`rc=0`
- 总耗时：2:15:26（约 1.63 s/step 含保存等开销，瞬时约 1.48–1.50 s/step）
- 最终 step 5000：`loss=0.021`，`grdn=0.182`，`lr=2.5e-06`，`epoch=3.07`，共 80K samples
- Loss 轨迹：step100 0.093 → step2K ~0.032 → step3K ~0.022 → step4K ~0.020–0.022 → step5K 0.021（末段基本收敛）
- Checkpoint：`/hy-tmp/smol_atomic_ft1/checkpoints/{002500,005000}`，`last -> 005000`，总计 3.6G
- 训练后 GPU 已释放；`/hy-tmp` 约剩 21G

## 完整任务保持性验证结果（已完成）

- 模型：`smol_atomic_ft1/checkpoints/005000/pretrained_model`
- 任务：`libero_10 task1` ep0–9，优化后的 `chunk` 模式
- 结果：**4/10**（ep3/4/5/7 成功，success 步数 241–264；ep0/1/2/6/8/9 失败跑满 520 步）
- 对照：
  - 单任务初始 checkpoint `smol_min_ft5/015000`：**7/10**
  - 多任务基线 `smol_multi_ft2/015000`：**3/10**（同任务其他评测集总 14/40）
- 结论：混合原子数据训练后仍保留部分完整任务能力（略高于多任务基线），但相比单任务 7/10 有明显遗忘（降到 4/10）；符合完整任务数据只占 20%、完整任务实际训练不足约 1 epoch 的预期。原子指令执行能力见下节。
- `ck2500` 对照（同一任务 ep0–9）：**5/10**（成功 ep1/2/3/5/7；失败 ep0/4/6/8/9），略好于 ck5000 的 4/10，但都低于单任务基线 7/10。
- 评测脚本：`/hy-tmp/run_eval_atomic_ck5000.sh`
- 输出：`/hy-tmp/eval_atomic_ck5000/full_task1_ep0_9.json`（已归档 `docs/env_freeze/smolvla_atomic/`）
- 日志：`/hy-tmp/logs/eval_atomic_ck5000_fullt1.log`
- 状态：`/hy-tmp/logs/eval_atomic_ck5000_fullt1.status`（2026-12-24 23:38:21 rc=0）

## 后续验证计划

1. 完整任务保持性：`libero_10 task1` ep0–9（对照 `smol_min_ft5` 7/10）。
2. 原子指令执行：从源轨迹中段帧回放前缀到原子段起点，下发原子指令，自定义成功判定（不只用完整任务 `check_success()`）。
3. 接入 DeepSeek+SmolVLA：实现 `SmolVLAAdapter`，再跑 A/B/C 分层对照。


## 原子指令执行评测（20/20）

脚本：`scripts/smolvla_atomic_eval.py`（模型 `smol_atomic_ft1/005000`）

### 评测方法

- 源数据：`smol-libero` 源 episode 选 `0,1,2,3,5`（5 条不同源轨迹）。
- 起始状态重建（仅环境侧初始化，不给策略任何 GT）：
  1. 为每条源轨迹选择初始 robot joints 最接近的 LIBERO 评测 init state；
  2. 回放源 expert actions 到原子段起点（pick1/place1/pick2/place2）；
  3. 在源抓取闭合帧把被抓物体 xy 与当前夹爪对齐（仅重建起点），其余时间正常物理仿真；
  4. 校验 4 个原子段起点前置条件全部通过（物体已夹持/已入篮/仍在桌面）。
- 指令：4 条原子指令（`ATOMIC_TASKS`）。
- 动作协议：`flip=rot180, nact=8, max_steps=220, chunk` 模式。
- 成功判定：
  - pick：目标物体被抬升超过静止高度 +8cm 且距 EEF <14cm；
  - place：LIBERO 原生谓词 `in <object> basket_1_contain_region` 为真（与完整任务 goal 同一判定）。
- 每个任务 5 个不同起始状态，共 20 次评测；结果 JSONL/JSON 增量保存，失败/成功末帧图像存于 `/hy-tmp/eval_atomic_ck5000/images/`。

### 结果

| 原子任务 | 成功/总数 | 成功步数范围 | 平均 wall |
|---|---:|---:|---:|
| pick up the cream cheese box | **5/5** | 69–75 | ~14s |
| place the cream cheese box in the basket | **5/5** | 46–59 | ~10s |
| pick up the butter | **5/5** | 50–65 | ~11s |
| place the butter in the basket | **5/5** | 23–30 | ~5.5s |
| **合计** | **20/20 (100%)** | 23–75 | — |

- 20 次全部 `pre_ok=True`，均无报错；成功步数与训练原子段长度一致（pick 段 71–108/63–125 帧，place 段 51–68/33–52 帧）。
- 结论：**原子 pilot 数据集训练成功**，SmolVLA 能稳定执行 4 条原子指令；完整任务保持性下降是混合配比导致的遗忘，而不是原子技能没学会。
- 结果归档：`docs/env_freeze/smolvla_atomic/atomic_pilot_ck5000.json`、`full_task1_ep0_9.json`（ck2500）。

## 下一步

1. 实现 `SmolVLAAdapter`（`reset/predict/process_action`）， generalize `HybridVlaSkill`，加 `--vla-backend smolvla` / `--smol-model`；
2. 先复现纯 SmolVLA 原子/完整任务评测链路，再跑 DeepSeek+SmolVLA A/B/C 分层对照（A：DeepSeek 规划 + SmolVLA 完整指令；B：DeepSeek 拆原子指令 + SmolVLA 原子执行）；
3. 若使用 B 路线，可把完整任务保持性下降视为可接受（DeepSeek 负责分解/纠错），或后续提高完整任务回放比例再微调；
4. 把原子数据集与 checkpoint 上传 Aliyun 备份。
