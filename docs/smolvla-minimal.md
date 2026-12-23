# SmolVLA + LIBERO 最小微调实验

日期：2026-12-23。目标：在 3060 12G 上验证 SmolVLA 的 LIBERO 数据/训练/评测链路，作为后续小模型路线的最小基线。

## 1. 环境

- 独立虚拟环境 `.venv-smol`（Python 3.10），通过 `.pth` 复用 `.venv-libero` 的 CUDA 版 `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124`，只安装 LeRobot 相关包。
- 安装：`lerobot[smolvla]==0.4.4`（带入 `transformers==4.57.6`、`tokenizers==0.22.2`、`numpy==2.2.6` 等），未重装 torch，venv 约 1.4G。
- `.venv-smol` 也能直接导入本仓库 `src/ai_robot` 与 `third_party/LIBERO`（通过 `airobot_paths.pth`）；训练时显存峰值约 **3.3GB**，推理加载约 30s。
- 注意：`.venv-smol` 的 numpy 是 2.2.6，LIBERO 能跑但会打印 gym/NumPy 2.0 警告；正式批量评测仍建议保持 `.venv-libero` 不变。

## 2. 模型与数据

- 预训练/微调起点：`HuggingFaceVLA/smolvla_libero`（605M 总参数，97.5M 可训练；全部权重 1.2GB）。
- 基础 VLM 配置/tokenizer：仅下载 `HuggingFaceTB/SmolVLM2-500M-Instruct` 的 config/tokenizer/processor 小文件（4.8MB），修改本地 `smolvla_libero/config.json` 的 `vlm_model_name` 为本地路径、`load_vlm_weights=false`，避免联网加载完整 VLM（原配置备份为 `.orig`）。
- 数据集：`HuggingFaceVLA/smol-libero`（1.7GB，50 episodes，13021 frames，20Hz，单任务 `libero_10` task1：`put both the cream cheese box and the butter in the basket`）。
- 下载后格式为 LeRobot v2.1，已用 `lerobot.datasets.v30.convert_dataset_v21_to_v30` 原位转换为 v3.0，路径：
  `/hy-tmp/data/HuggingFaceVLA/smol-libero`。
- **图像朝向坑**：`smol-libero` 原始图像相对本仓库 `LiberoBackend.render()` 是 `flipud`，而 `HuggingFaceVLA/smolvla_libero` / LeRobot 的 LIBERO 评测约定是 `rot180`（`LiberoProcessorStep` 会翻转 H/W）。已将本地数据集所有图像水平翻转，使其等于 `rot180(render)`；验证两者 MSE 从约 48 降到 **11.1**。评测时使用 `rot180`。
- **动作语义验证**：把数据集 episode 0 的 expert action 逐步喂给本仓库环境，60 步内 EEF 位置与数据集 `observation.state` 的误差约 **0.016–0.03m**，说明动作坐标/夹爪符号/归一化空间与 LIBERO OSC_POSE 一致；完整 50 条 replay 未成功是初始物体状态/场景 init state 与数据集不完全对应，不是动作语义问题。

## 3. 训练命令（1000 步最小实验）

```bash
HF_HUB_OFFLINE=1 .venv-smol/bin/lerobot-train \
  --dataset.repo_id=HuggingFaceVLA/smol-libero \
  --dataset.root=/hy-tmp/data/HuggingFaceVLA/smol-libero \
  --policy.path=/hy-tmp/models/smolvla_libero \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=/hy-tmp/smol_min_ft --job_name=smol_libero_min_ft \
  --steps=1000 --batch_size=4 --num_workers=2 \
  --log_freq=50 --save_checkpoint=true --save_freq=250 \
  --eval_freq=0 --wandb.enable=false --seed=0
```

- 约 **1.4 step/s**，1000 步约 11.5 分钟；97.5M 可训练参数；显存 3.3GB。
- 训练 loss：step 50 `0.143` → step 500 `0.127` → step 900/950 `0.110`；日志 `/hy-tmp/logs/smol_ft_train.log`。
- 仅训练了约 0.3 epoch（batch 4 × 1000 = 4000 帧 / 13021 帧），属于最小链路验证，远少于官方 20k steps 规模。

## 4. 评测

新增可复现脚本：`scripts/smolvla_libero_eval.py`。

```bash
SMOL_MODEL=/hy-tmp/smol_min_ft/checkpoints/001000/pretrained_model \
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv-smol/bin/python -u \
  scripts/smolvla_libero_eval.py libero_10 1 0 rot180 1 520 /tmp/out.json
```

- `nact=1`：每步重规划，约 0.9s/query + 渲染，520 步约 10 分钟。
- `nact=50`：一次预测执行 50 步，约 2.5 分钟/520 步。
- 结果（libero_10 task1, episode 0）：
  - 原始 `smolvla_libero`：nact=50 520 步失败；nact=1 260 步失败（未跑完 520）。
  - 1000 步微调 `checkpoints/001000`：nact=50 520 步失败；nact=1 320 步失败。
  - 结果 JSON 存于 `docs/env_freeze/smolvla_minimal/`。

## 5. 结论与下一步

- **链路已跑通**：3060 12G 上 SmolVLA 训练显存/速度完全可接受，且无需重装 torch；1000 步训练约 12 分钟。
- **1000 步不足以在当前单任务上取得成功率**；loss 仍在下降，且仅覆盖约 0.3 epoch。下一步应：
  1. 用 `batch_size=16`（显存预计 <8–9GB）或更多步数训练到 3k–5k 步，最低覆盖 1–3 epoch；
  2. 评测至少 5–10 个 episode，并同时看 nact=1/8/50；
  3. 将 `libero_goal` / 其他任务加入数据集后再评估多任务混合微调；
  4. 训练稳定后再加入 DeepSeek target 十字/框条件。
- 磁盘清理：已删除中断的 `oft-all` 半成品（约 13G）、v2.1 旧数据备份（1.7G）、中间 checkpoint 250/500/750（约 5.4G）；当前 `/hy-tmp` 剩余约 35G，overlay 剩余约 16G。保留了 `smol_min_ft/checkpoints/001000`（1.8G）供下一轮续训。
