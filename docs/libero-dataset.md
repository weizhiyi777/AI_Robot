# HuggingFaceVLA/libero 全量数据集校验

日期：2026-12-24。用途：为 SmolVLA 从单任务 `libero_10 task1` 扩展到 LIBERO 全 40 任务准备数据。

## 下载信息

- 来源：`HuggingFaceVLA/libero`（hf-mirror 下载）
- 本地路径：`/hy-tmp/data/HuggingFaceVLA/libero`
- 大小：33G（377 个 parquet + meta）
- 版本：LeRobot v3.0，无需转换
- 规模：1693 episodes / 273,465 frames / 40 tasks / metadata fps=10

## 任务覆盖

40 个任务全部覆盖 LIBERO 4 个 suite（spatial/object/goal/libero_10），每个任务约 29–50 个 episode。
任务语言串与 LIBERO suite task 指令可一一匹配。

## 校验结论

1. **图像朝向**：对任务 `put both the cream cheese box and the butter in the basket`（task_index=7，对应 `libero_10 task1`）抽帧对比，数据集图像本身为 `rot180(render)`：
   - none MAE 51.28 / ud 38.61 / lr 48.37 / **rot180 10.78**
   - 因此新数据集不需要再做左右翻转；评测仍用 `rot180` 读环境图。
2. **动作语义**：虽然 metadata fps=10，但逐帧 action 对应默认 `control_freq=20` の **一次 `env.step`**：
   - 用数据集 episode 动作序列回放 60 步，相对 EEF 位移误差 **0.0025m**（control_freq=20）；
   - control_freq=10 时误差 0.1297m，不匹配；
   - 结论：训练/评测按每帧一个 action、默认 20Hz `backend.step` 使用，不要按 10Hz 重采样。
3. **状态/动作维度**：state 8 维、action 7 维，与现有 SmolVLA pipeline 一致；action 范围约 [-1,1]，gripper ±1。
4. **磁盘/缓存**：LeRobotDataset 会把 parquet 加载成 HF arrow 缓存，默认缓存在 `/`（仅 16G 可用）会 OOM/ENOSPC；训练时必须设置 `HF_DATASETS_CACHE=/hy-tmp/hf_cache/datasets`（预计缓存约 33G，`/hy-tmp` 使用量约 73G < 80G）。

## 复现命令

```bash
# 只验证/抽帧时可直接读 parquet，避免生成整库 arrow 缓存
python .venv-smol/bin/python scripts/...  # 见本次校验日志
```

（本次校验脚本为临时 inline 脚本，未单独入库；关键数值记录在本文件。）
