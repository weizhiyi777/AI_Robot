# SmolVLA 多任务（HuggingFaceVLA/libero 40 任务）评测记录

日期：2026-12-24。模型：`/hy-tmp/smol_multi_ft2/checkpoints/015000/pretrained_model`（多任务 train1 3000 + train2 15000 steps，batch16，共 18k steps / 约 288k samples；train2 日志 epoch 0.88，loss 0.076）。

## 评测协议

- **纯 SmolVLA**（无 DeepSeek、无工具层、无视觉伺服、无额外重试）
- 输入：`rot180` 的 front/wrist 256×256 图像 + 8 维 state + 完整任务指令
- `flip=rot180`，`SMOL_WARMUP_OPEN=5`，`nact=8`，`max_steps=520`，控制频率 20Hz
- 批量脚本：`scripts/smolvla_libero_batch_eval.py`（单进程，单次加载模型，任务内复用 env 并 `reset`）
- 注：本次基线结果（2026-12-24）采集时使用旧的 `--exec-mode select` 同步循环；之后脚本默认已切到 `--exec-mode chunk`（动作等价性已验证，单集评测提速约 2.2–2.4×），并新增 2-worker 并行脚本 `scripts/smolvla_libero_parallel_eval.py`（`libero_spatial` 全 10 任务 2-worker 10.5 分钟 vs 旧同步 37.6 分钟，约 3.57×；见 `docs/smolvla-minimal.md` 第 8 节）
- 增量结果：`/hy-tmp/eval_multi_ck15000/*.jsonl`（已归档 `docs/env_freeze/smolvla_multitask/`）

## 结果汇总

### 1. `libero_10 task1` episodes 0–9

**3/10（30%）成功**（ep0/3/4 成功：253/250/240 步，~91–97s；失败 ep 均跑满 520 步）。

对比单任务 `smol_min_ft5` ck15000：**7/10**（ep0/1/3/4/5/6/7 成功，ep2/8/9 失败）。

多任务 18k 步后 task1 明显退化，但仍能以 240–253 步完成部分 episode；可能原因：
- task1 占全量帧约 4.8%，288k 样本中仅见到约 1 次 epoch，而单任务训练约 25 epoch；
- 40 任务共享 97M 可训练参数，多任务干扰；
- 多任务 loss 0.076 vs 单任务 0.020（不可直接比较，但表明仍未充分拟合）；
- 尚未评测 010000/005000 检查点趋势；也未排除单次 10 episodes 的波动。

### 2. 四个 suite 全部 10 个任务，每任务 episode 0（纯 SmolVLA）

| suite | 成功 | 成功 task |
|---|---|---|
| `libero_spatial` | **2/10** | task1, task8 |
| `libero_object` | **4/10** | task0, task3, task4, task8 |
| `libero_goal` | **4/10** | task5, task6, task7, task8 |
| `libero_10` | **4/10** | task1, task2, task5, task9 |
| **合计** | **14/40（35%）** | |

任务明细（成功/失败）见各 JSON 归档；失败任务均跑满 520 步（spatial ~242–267s，object ~176–179s，goal ~222–235s，libero_10 ~144–234s）。

### 与旧 OpenVLA-OFT 纯 VLA 参考（干净优化评测，每任务 episode 0）

| suite | OpenVLA-OFT（旧） | SmolVLA 多任务 ck15000（新） |
|---|---|---|
| libero_spatial | 4/10 | 2/10 |
| libero_object | 9/10 | 4/10 |
| libero_goal | 5/10 | 4/10 |
| libero_10 | 0/10 | 4/10 |
| 合计 | 18/40 | 14/40 |

注意不是完全同条件对比：OpenVLA-OFT 为 7B 且每个 suite 单独微调；SmolVLA 为 605M、40 任务联合训练约 1 epoch。SmolVLA 在 `libero_10` 多步长任务上拿到 4/10，同时 spatial/object 明显偏弱，说明多任务联合训练有效但覆盖/训练量仍不足。

## 结论与后续

1. 多任务纯 SmolVLA 基线为 **14/40（每任务 1 episode）**；在 40 种不同任务上都有一定泛化，不是只过拟合 task1。
2. `libero_10 task1` 从单任务 7/10 降到多任务 3/10，主要怀疑训练量不足（整体约 1 epoch、task1 约 1 epoch）及多任务干扰。
3. 下一步：
   - 训练原子子任务 pilot 数据集 `smol-libero-atomic`（完整任务 + 4 个原子指令，250 episodes）；
   - 实现 `SmolVLAAdapter` 并接入 `HybridVlaSkill`，先跑 DeepSeek supervision + 完整任务指令（用法 A），再做原子指令/工具 handoff（用法 B）；
   - 若继续多任务训练，可增加 steps/epoch 或对任务加权，并补评中间 checkpoint 趋势。
4. 评测吞吐优化 TODO 见 `docs/smolvla-minimal.md` 第 8 节（当前同步单进程评测 GPU 利用率低）。
