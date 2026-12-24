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
- 结论：混合原子数据训练后仍保留部分完整任务能力（略高于多任务基线），但相比单任务 7/10 有明显遗忘（降到 4/10）；符合完整任务数据只占 20%、完整任务实际训练不足约 1 epoch 的预期。原子指令执行能力需单独评测确认。
- 评测脚本：`/hy-tmp/run_eval_atomic_ck5000.sh`
- 输出：`/hy-tmp/eval_atomic_ck5000/full_task1_ep0_9.json`（已归档 `docs/env_freeze/smolvla_atomic/`）
- 日志：`/hy-tmp/logs/eval_atomic_ck5000_fullt1.log`
- 状态：`/hy-tmp/logs/eval_atomic_ck5000_fullt1.status`（2026-12-24 23:38:21 rc=0）

## 后续验证计划

1. 完整任务保持性：`libero_10 task1` ep0–9（对照 `smol_min_ft5` 7/10）。
2. 原子指令执行：从源轨迹中段帧回放前缀到原子段起点，下发原子指令，自定义成功判定（不只用完整任务 `check_success()`）。
3. 接入 DeepSeek+SmolVLA：实现 `SmolVLAAdapter`，再跑 A/B/C 分层对照。
