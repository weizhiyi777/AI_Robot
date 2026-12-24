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

启动后观测：约 1.50 s/step，GPU 100% / 约 7.1GB，预计 ~2h05m（约 22:58 完成）；lerobot 因 steps=5000 < scheduler num_decay_steps=30000 自动将 warmup 1000→166。step 100 时 loss=0.093、lr=3.1e-05、epoch 0.06（约 3 epoch 总量）。

## 后续验证计划

1. 完整任务保持性：`libero_10 task1` ep0–9（对照 `smol_min_ft5` 7/10）。
2. 原子指令执行：从源轨迹中段帧回放前缀到原子段起点，下发原子指令，自定义成功判定（不只用完整任务 `check_success()`）。
3. 接入 DeepSeek+SmolVLA：实现 `SmolVLAAdapter`，再跑 A/B/C 分层对照。
