# SmolVLA + LIBERO 最小微调实验

日期：2026-12-23。目标：在 3060 12G 上验证 SmolVLA 的 LIBERO 数据/训练/评测链路，并跑出一个成功基线。

## 1. 环境

- 独立虚拟环境 `.venv-smol`（Python 3.10），通过 `.pth` 复用 `.venv-libero` 的 CUDA 版 `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124`，只安装 LeRobot 相关包。
- 安装：`lerobot[smolvla]==0.4.4`（带入 `transformers==4.57.6`、`tokenizers==0.22.2`、`numpy==2.2.6` 等），未重装 torch，venv 约 1.4G。
- `.venv-smol` 也能直接导入本仓库 `src/ai_robot` 与 `third_party/LIBERO`（通过 `airobot_paths.pth`）；训练显存峰值约 **7.1GB（batch_size=16）**，加载约 30s。
- `.venv-smol` 的 numpy 是 2.2.6，LIBERO 能跑但会打印 gym/NumPy 2.0 警告；正式批量评测仍建议保持 `.venv-libero` 不变。

## 2. 模型与数据

- 起点：`HuggingFaceVLA/smolvla_libero`（605M 总参数，97.5M 可训练；权重 1.2GB）。
- 基础 VLM 配置/tokenizer：仅下载 `HuggingFaceTB/SmolVLM2-500M-Instruct` 的 config/tokenizer/processor 小文件（4.8MB），修改本地 `smolvla_libero/config.json` 的 `vlm_model_name` 为本地路径、`load_vlm_weights=false`，避免联网加载完整 VLM（原配置备份为 `.orig`）。
- 数据集：`HuggingFaceVLA/smol-libero`（1.7GB，50 episodes，13021 frames，20Hz，单任务 `libero_10` task1：`put both the cream cheese box and the butter in the basket`）。
- 下载后格式为 LeRobot v2.1，已用 `lerobot.datasets.v30.convert_dataset_v21_to_v30` 原位转换为 v3.0，路径：
  `/hy-tmp/data/HuggingFaceVLA/smol-libero`。
- **图像朝向坑**：`smol-libero` 图像相对 `LiberoBackend.render()` 原本是 `flipud`；已将所有图像原地左右翻转，使其等于 `rot180(render)`（即 LeRobot 的 LIBERO 约定）。验证：front MAE 50.5→**7.03**，wrist MAE 21.5→**11.27**。评测时使用 `rot180`。
- **动作语义验证**：把数据集 episode 0 的 expert action 逐步喂给本仓库环境，60 步内 EEF 位置与数据集 `observation.state` 误差约 **0.016–0.03m**，动作坐标/夹爪符号/归一化空间一致。
- **初始夹爪状态坑（关键）**：`LiberoBackend.reset()` 后 `robot0_gripper_qpos` 约为 `[0.0205,-0.0205]`，而数据集第一帧是 `[0.034,-0.034]`（更张开）。不做处理时策略首步会误判夹爪已闭合，直接输出闭合动作；在评测前先执行 **5 步张开动作** `[0,0,0,0,0,0,-1]`，状态到 `[0.0339,-0.0339]` 后与数据集首帧一致，首步动作变为张开，成功率显著提升。脚本通过环境变量 `SMOL_WARMUP_OPEN=5` 控制。

## 3. 训练

统一命令（`lerobot-train`，hf offline）：

```bash
HF_HUB_OFFLINE=1 .venv-smol/bin/lerobot-train \
  --dataset.repo_id=HuggingFaceVLA/smol-libero \
  --dataset.root=/hy-tmp/data/HuggingFaceVLA/smol-libero \
  --policy.path=<上一阶段 checkpoint 或 /hy-tmp/models/smolvla_libero> \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=<out> --job_name=<name> \
  --steps=<N> --batch_size=16 --num_workers=4 \
  --log_freq=50 --save_checkpoint=true --save_freq=500 \
  --eval_freq=0 --wandb.enable=false --seed=<seed>
```

共 3 段累计训练（3000 optimizer steps）：

| 阶段 | 起始模型 | steps × batch | 有效帧数 | 速度 | loss | 日志 |
|---|---|---|---|---|---|---|
| 1 | `smolvla_libero` | 1000 × 4 | 4k (~0.3 epoch) | 1.4 step/s | 0.143→0.110 | `/hy-tmp/logs/smol_ft_train.log` |
| 2 | stage1 ck1000 | 1000 × 16 | 16k (~1.2 epoch) | 1.48 step/s | 0.113→0.092 | `/hy-tmp/logs/smol_ft_train2.log` |
| 3 | stage2 ck1000 | 1000 × 16 | 16k (~1.2 epoch) | 1.49 step/s | 0.096→0.077 | `/hy-tmp/logs/smol_ft_train3.log` |

- 累计约 **36k 帧 ≈ 2.8 epoch**，总训练墙钟约 **62 分钟**；batch16 显存 7.1GB。
- 最终 checkpoint：`/hy-tmp/smol_min_ft3/checkpoints/001000/pretrained_model`（1.8G，保留）。
- 曲线摘录：`docs/env_freeze/smolvla_minimal/train_curve_ft2.txt`、`train_curve_ft3.txt`。

## 4. 评测

脚本：`scripts/smolvla_libero_eval.py`。

```bash
SMOL_MODEL=/hy-tmp/smol_min_ft3/checkpoints/001000/pretrained_model \
SMOL_WARMUP_OPEN=5 HF_HUB_OFFLINE=1 PYTHONPATH=src .venv-smol/bin/python -u \
  scripts/smolvla_libero_eval.py libero_10 1 0 rot180 1 520 /tmp/out.json
```

- `nact=1`：每步重规划，约 0.9–1.0s/query，约 5–10 分钟/集。
- `nact=8`：每 8 步一次推理，约 2–3 分钟/集。
- `nact=50`：一次预测执行 50 步，约 2.5 分钟/集。

### 最终结果（libero_10 task1，`rot180`，`SMOL_WARMUP_OPEN=5`）

| 模型 | episode | nact | 结果 | steps | wall |
|---|---|---|---|---|---|
| stage3 ck1000 | 0 | 8 | **SUCCESS** | 279 | 105.2s |
| stage3 ck1000 | 0 | 1 | **SUCCESS** | 272 | 316.5s |
| stage3 ck1000 | 1 | 8 | fail | 520 | 189.6s |

- 结果 JSON 在 `docs/env_freeze/smolvla_minimal/`：
  - `ft3_ck1000_nact8_warmup5_ep0_success.json`
  - `ft3_ck1000_nact1_warmup5_ep0_success.json`
  - `ft3_ck1000_nact8_warmup5_ep1_fail.json`
- 之前 1000 步 stage1 ck1000、stage2 ck1000（未加 warmup 或仅加 warmup）在 ep0 均失败；日志 `/hy-tmp/logs/smol_eval_*.log`。
- 初始模型 `smolvla_libero` 早期在 ep0 nact=50/1 也未成功（旧日志，未见 warmup）。
- 从轨迹看 stage2 起就已经会先接近第一个物体再抬起移动；stage3 在 ep0 能完成完整的两物体搬运。ep1 失败说明 2.8 epoch 仍明显欠拟合/泛化不足，不是稳定 10/10 策略。

## 5. 结论与下一步

- **链路跑通并拿到首个成功**：3060 12G 上 SmolVLA 训练（7.1GB VRAM，batch16 约 1.5 step/s）与 LIBERO 闭环推理可行；累计 3k steps、约 1 小时训练即可在 task1 ep0 成功。
- **两个必须记录的环境细节**：
  1. 数据集图像需统一为 `rot180(render)`；
  2. LIBERO reset 后先张开夹爪 5 步，才能匹配 SmolVLA 训练数据首帧状态。
- **局限**：ep1 520 步失败，成功率约 1/2（仅测 2 个初始化），训练轮数还很少。下一步可：
  1. 从 stage3 ck1000 继续训练 3k–5k steps（或换 `batch_size=16` 跑完整 2500+ 步）并评测 5–10 episodes；
  2. 在 `libero_goal` / 其他任务上混合数据微调，避免单任务过拟合；
  3. 固定评测协议：`rot180 + SMOL_WARMUP_OPEN=5 + nact=1/8`；
  4. 稳定后再接入 DeepSeek target 十字/框条件。
- 磁盘清理：已删除旧阶段 `smol_min_ft*` 和中间 checkpoint 500，仅保留最终 `smol_min_ft3/checkpoints/001000`（1.8G）；`/hy-tmp` 当前剩余约 35G，overlay 剩余约 16G；无后台训练进程。

## 6. 进一步训练（stage4，3000 steps）

在 stage3 成功 checkpoint 基础上继续训练：

- 起始：`/hy-tmp/smol_min_ft3/checkpoints/001000/pretrained_model`
- `--steps=3000 --batch_size=16 --num_workers=4 --save_freq=1000 --seed=3`
- 输出：`/hy-tmp/smol_min_ft4`，日志 `/hy-tmp/logs/smol_ft_train4.log`
- 墙钟 **1:14:54**（约 75 分钟，1.48 s/step），loss **0.079 → 0.054**，最终 lr 2.6e-6
- 保留最终 checkpoint：`/hy-tmp/smol_min_ft4/checkpoints/003000/pretrained_model`（1.8G）
- 中间 checkpoint 1000/2000 已删除；曲线见 `docs/env_freeze/smolvla_minimal/train_curve_ft4.txt`

### stage4 评测结果

协议：`libero_10 task1, episodes 0–4, flip=rot180, SMOL_WARMUP_OPEN=5, nact=8, max_steps=520`

| episode | 结果 | steps | wall |
|---|---|---|---|
| 0 | **SUCCESS** | 263 | 101.2s |
| 1 | fail | 520 | 192.1s |
| 2 | fail | 520 | 200.3s |
| 3 | **SUCCESS** | 258 | 100.0s |
| 4 | **SUCCESS** | 274 | 102.9s |

**3/5（60%）成功**，相比 stage3 的 2 个 episode 中 1 个成功（1/2）有提升；episode0 成功步数也从 279 降到 263。结果 JSON 见 `docs/env_freeze/smolvla_minimal/ft4_ck3000_n8_warm_ep*.json`。

仍存在的局限：episode1/2 失败，说明单任务 50 episodes、累计约 6.2 epoch（stage1–4 共 84k 帧）仍未达到稳定高成功率；后续可继续训练或增加任务/数据多样性。

## 7. 长时训练（stage5，15000 steps ≈ 6.2 小时）

利用机器约 7 小时空闲，从 stage4 最佳 checkpoint 继续长训练：

- 起始：`/hy-tmp/smol_min_ft4/checkpoints/003000/pretrained_model`
- `--steps=15000 --batch_size=16 --num_workers=4 --save_freq=5000 --seed=4`
- 输出：`/hy-tmp/smol_min_ft5`，日志 `/hy-tmp/logs/smol_ft_train5.log`
- 墙钟 **6:13:40**（约 6.23 小时，1.48 s/step），loss **0.079 → 0.020**，最终 lr 2.5e-6
- 数据集 epoch 18.43（240k 帧）；累计 stage1–5 约 324k 帧 / 约 25 epoch
- 保留最终 checkpoint：`/hy-tmp/smol_min_ft5/checkpoints/015000/pretrained_model`（1.8G）
- 中间 checkpoint 5000/10000 已删除；曲线见 `docs/env_freeze/smolvla_minimal/train_curve_ft5.txt`

### stage5 评测结果

协议：`libero_10 task1, episodes 0–9, flip=rot180, SMOL_WARMUP_OPEN=5, nact=8, max_steps=520`

| episode | 结果 | steps | wall |
|---|---|---|---|
| 0 | **SUCCESS** | 261 | 101.2s |
| 1 | **SUCCESS** | 279 | 105.8s |
| 2 | fail | 520 | 200.8s |
| 3 | **SUCCESS** | 249 | 97.0s |
| 4 | **SUCCESS** | 267 | 100.5s |
| 5 | **SUCCESS** | 399 | 150.7s |
| 6 | **SUCCESS** | 357 | 131.4s |
| 7 | **SUCCESS** | 246 | 93.1s |
| 8 | fail | 520 | 189.2s |
| 9 | fail | 520 | 197.9s |

**7/10（70%）成功**，stage4 为 3/5（60%）；此前失败的 episode1 现在成功，仍为失败的 ep2/8/9。结果 JSON 见 `docs/env_freeze/smolvla_minimal/ft5_ck15000_n8_warm_ep*.json`。

进展明显但尚未完全收敛；若要继续，可再训练或增加数据/任务覆盖，并在正式评测时补 `nact=1` 的完整对照。

## 8. TODO：SmolVLA 评测 CPU/GPU 异步与吞吐优化（暂缓）

状态：**部分完成**（2026-12-24 记录；后续再改）。第一项 action chunk 循环优化已实现并验证（见下），多任务基线 stage2 结果使用旧 `select` 同步模式采集。

### 现象

- 单进程同步评测循环；SmolVLA 模型常驻显存约 1.7GB，但 `nvidia-smi` 采样经常显示 GPU 利用率 0%。
- 日志中 `nact=8` 队列命中时 `dt=0.01–0.02s`，真正模型 forward 只在每 8 步一次；但成功 episode 约 250 步仍耗时 ~95–105s（~0.4s/step），失败 520 步约 250s（~0.48s/step）。
- 评测进程 CPU 约 248%（~2.5 核）；容器内 EGL 不可用，渲染走 Mesa llvmpipe CPU 软件渲染。

### 主要原因

1. `scripts/smolvla_libero_batch_eval.py` 每步都调用 `make_raw()` 渲染 front+wrist 256×256，并执行 `pre(raw)` 图像/语言预处理；
2. `SmolVLAPolicy.select_action()` 队列非空时虽跳过 `_get_action_chunk()`，但仍执行 `_prepare_batch()` / queue 检查，所以缓存动作步的 CPU 渲染与预处理是冗余的；
3. 单环境串行：GPU forward 与 CPU `env.step()` / 渲染无法重叠，且没有多环境 batch 推理或多 worker 并行。

### 建议优化项

- [x] **Action chunk 级循环（已完成）**：`scripts/smolvla_libero_batch_eval.py` 增加 `--exec-mode chunk`（新默认）：
  - 仅在 action 队列空时 render + `pre()` + `policy.predict_action_chunk()`；
  - 随后执行 `nact` 步缓存动作时不再调用 `make_raw()` / `pre()`；
  - 保留 `--exec-mode select` 旧同步循环用于对照；
  - **等价性验证**：同一观测、同一随机种子下，`select_action` 队列的 8 个归一化动作与 `predict_action_chunk()[:8]` 逐动作 max diff = **0.0**，postprocess 后 max diff = **0.0**。
  - **实测加速**（ck15000）：
    - `libero_10 task1 ep0` 成功：252 步 **44.4s**（旧同步 253 步 ~97.5s）≈ **2.2×**；耗时分解 `infer=28.64s, pre=6.76s, env=8.91s, post=0.05s`，GPU 推理已成为主要部分（~65%）。
    - `libero_spatial task0 ep0` 失败 520 步：**105.4s**（旧同步 250.0s）≈ **2.4×**；`infer=63.26s, pre=19.04s, env=22.76s`。
    - 模型加载 30s/进程不变（批量评测按进程摊销）；结果 JSON 见 `docs/env_freeze/smolvla_eval_opt/`。
  - 注意：SmolVLA flow-matching 每次采样有随机性，因此同一 episode 两次运行的步数/动作不完全逐位相同（252 vs 253 步），等价性用固定种子验证。
- [x] **多 worker 并行（2-worker 已试跑）**：新增 `scripts/smolvla_libero_parallel_eval.py`，按任务静态 round-robin 分片启动多个 worker 子进程，每个 worker 独立加载 SmolVLA 并写自己的 JSONL/JSON，结束后合并 summary。
  - 小试（`libero_spatial` task0,2，均失败 520 步）：2 个 worker 同时跑，每集 episode wall 108.3s / 105.1s（与单 worker 的 105.4s 接近，说明两进程可重叠执行），wrapper 总墙钟 164.7s（含两个模型各 ~30s 加载和启动）；相比单进程串行估算 ~260s 约 **1.6×**。
  - 全 suite 试跑（`libero_spatial` 全 10 任务 ep0）：2 worker 总墙钟 **632.8s（10.5 分钟）**；旧同步基线 2259s（37.6 分钟）→ **3.57×**；相比优化后单 worker 估算 ~980s（16.4 分钟）→ **1.55×**。成功数 **2/10**（与旧基线同数，但具体 task 因 flow-matching 采样随机性发生翻转：本次 task0/task8 成功，旧基线 task1/task8 成功）。
  - 观察：静态分片不均（worker0 482.5s 含 2 个成功，worker1 632.8s 全失败）；可进一步做动态任务队列/按耗时均衡，减少尾部等待。
  - 显存：每个 worker 约 1.7GB，2 worker 约 3.4GB/12GB，安全；结果 JSON 见 `docs/env_freeze/smolvla_eval_opt/par2_spatial_*.json`。
- [ ] 进一步优化（可选）：3+ worker、多环境 batch 推理、动态任务分配。
- [ ] 评测脚本加 resume/分片，支持中断后继续与按任务并行。
- [ ] 评测脚本加 resume/分片，支持中断后继续与按任务并行。
- [ ] 优化版用于后续原子子任务评测 / DeepSeek+SmolVLA A-B-C 对照时，记录 wall time 与 GPU 利用率对比。
