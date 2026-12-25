# 扩充原子数据多样性（2026-12-25）

## 背景

拆解+原子执行联调（`docs/smolvla-decomposed.md`）的结果：

- DeepSeek 拆解 10/10 正确；
- 原子模型在真实环境 ep0–9 上的拆解执行 3–4/10，低于纯完整任务基线 6–7/10；
- 失败全部至少有一个 **pick** 没完成，place 基本稳定；
- 旧原子数据集只有 task1 的 50 条源轨迹切出的原子段，pick 在真实初始布局（与源布局差几厘米）上不稳定；
- 因此需要补充原子训练数据的多样性，重点是 pick 起点/物体布局/物体外观。

## 数据来源与设计

使用已下载的 `HuggingFaceVLA/libero`（40 任务，1693 eps，273,465 frames，LeRobot v3.0）挑选与 task1 直接相关的任务：

| 源 task_index | 源任务 | 用途 |
|---:|---|---|
| 7 | put both the cream cheese box and the butter in the basket | task1 full + 4 个原子段（保留原始原子指令） |
| 22 | pick up the cream cheese and place it in the basket | 映射到 task1 的 `cream cheese box` 原子指令 |
| 27 | pick up the butter and place it in the basket | 映射到 task1 的 `butter` 原子指令 |
| 20 | pick up the orange juice and place it in the basket | 新增 `orange juice` pick/place 原子任务 |
| 21 | pick up the ketchup and place it in the basket | 新增 `ketchup` 原子任务 |
| 23 | pick up the bbq sauce and place it in the basket | 新增 `bbq sauce` 原子任务 |
| 24 | pick up the alphabet soup and place it in the basket | 新增 `alphabet soup` 原子任务（也是 task1 场景干扰物） |
| 25 | pick up the milk and place it in the basket | 新增 `milk` 原子任务（task1 场景干扰物） |
| 26 | pick up the salad dressing and place it in the basket | 新增 `salad dressing` 原子任务 |
| 28 | pick up the tomato sauce and place it in the basket | 新增 `tomato sauce` 原子任务（task1 场景干扰物） |
| 29 | pick up the chocolate pudding and place it in the basket | 新增 `chocolate pudding` 原子任务 |

关键点：

1. **同对象/同容器直接扩充**：task 22（cream cheese）和 task 27（butter）都是“单物体放进 basket”，与 task1 的两个物体完全一致；它们的原子段指令统一映射为 task1 的规范句式：
   - `pick up the cream cheese box` / `place the cream cheese box in the basket`
   - `pick up the butter` / `place the butter in the basket`
   这样 task1 两个对象的原子数据从 49 个源布局扩展到 **94 个 pick + 94 个 place**（49 task1 + 45 单物体），布局多样性翻倍。
2. **同场景干扰物多样性**：object 套件 20–29 覆盖 task1 场景中的 alphabet soup / tomato sauce / ketchup / orange juice / milk 等资产，也覆盖 basket 容器；增加 8 个新物体的 pick/place 原子任务（共 21 个 task，含 full task）。
3. **只用 action gripper 信号切分，不用 GT 坐标**：
   - 找 `action[:,6] > 0.5` 的闭合区间，过滤长度 `< 25` 的短区间；
   - task7：要求恰好 2 个主闭合区间，沿用 pilot 的 `LIFT_FRAMES=30`、`RETREAT_FRAMES=15` 四段切分；
   - 单物体任务：要求恰好 1 个主闭合区间，`pick=[0, c0+30)`，`place=[c0+30, N)`；
   - 4 条多主区间/重试轨迹被跳过（task20 两条、task23 两条），保证切分干净；
   - full task 只保留 task7 的 49 条完整轨迹（`task_index=0`），不再对其他单物体任务保留 full 副本。

## 构建结果

脚本：`scripts/build_diverse_atomic_dataset.py`

输出：`/hy-tmp/data/HuggingFaceVLA/smol-libero-atomic-diverse`（12G）

| 指标 | 旧原子 pilot | 新 diverse 原子集 |
|---|---:|---:|
| 源 episode 数 | 50 | 499 |
| 输出 episode 数 | 250 | **1145** |
| 总 frames | 26,042 | **91,583** |
| task 数 | 5 | **21** |
| task1 canonical pick cheese | 50 eps / 3,514 frames（约） | **94 eps / 8,020 frames** |
| task1 canonical place cheese | 50 eps / 2,945 frames（约） | **94 eps / 5,351 frames** |
| task1 canonical pick butter | 50 eps / 2,000 frames（约） | **94 eps / 7,430 frames** |
| task1 canonical place butter | 50 eps / 2,000 frames（约） | **94 eps / 5,381 frames** |
| parquet 文件数 | — | 47 |

新数据集任务分布（`task_index: instruction | episodes / frames`）：

- `0`: put both the cream cheese box and the butter in the basket | 49 eps / 12,702
- `1`: pick up the cream cheese box | 94 / 8,020
- `2`: place the cream cheese box in the basket | 94 / 5,351
- `3`: pick up the butter | 94 / 7,430
- `4`: place the butter in the basket | 94 / 5,381
- `5–6`: orange juice pick/place | 43 / 3,438；43 / 2,431
- `7–8`: ketchup pick/place | 45 / 3,783；45 / 3,136
- `9–10`: bbq sauce pick/place | 44 / 3,986；44 / 2,354
- `11–12`: alphabet soup pick/place | 44 / 3,731；44 / 3,136
- `13–14`: milk pick/place | 45 / 3,530；45 / 2,913
- `15–16`: salad dressing pick/place | 47 / 3,712；47 / 2,488
- `17–18`: tomato sauce pick/place | 42 / 3,912；42 / 2,185
- `19–20`: chocolate pudding pick/place | 50 / 4,201；50 / 3,763

完整统计、episode 映射和切分信息见 `docs/env_freeze/smolvla_diverse/diverse_atomic_summary.json`。

## 格式校验

- schema 沿用 `HuggingFaceVLA/libero`：`observation.images.image`、`observation.images.image2`、`observation.state` (8)、`action` (7)，无 `observation.state.joint`（SmolVLA 不需要该列）；
- 图像沿用源数据集朝向（已经是 `rot180(render)`），训练/评测仍按现有 `flip=rot180` 协议；
- 用 `LeRobotDataset('HuggingFaceVLA/smol-libero-atomic-diverse', root=...)` 加载通过：
  - `len=91583, episodes=1145, frames=91583, tasks=21`；
  - item 检查：state `[8]`、action `[7]`、images `[3,256,256]`、`task` 字段存在；
- 构建时重新计算了 `observation.state` 与 `action` 的统计量，并写入 `meta/stats.json`；
- 构建期间只使用 CPU 数据读写；为腾出空间清理了旧 atomic / balanced 的 arrow 缓存（3.4G + 6.7G，数据集 parquet 保留，可自动重建）；新数据集 arrow 缓存约 12G；当前 `/hy-tmp` 剩余约 24G。

## 下一步训练计划（等 GPU 空闲）

- 建议以 `/hy-tmp/smol_min_ft5/checkpoints/015000/pretrained_model` 为初始化（与之前原子实验一致），在新 diverse 数据集上继续 fine-tune；
- 起始配置：`steps=15000`（约 240K samples / 2.6 epoch）、`batch_size=16`、`save_freq=4500`、`seed=7`、`num_workers=4`，离线 HF，输出 `/hy-tmp/smol_atomic_diverse_ft1`；
- 训练时必须设置 `HF_DATASETS_CACHE=/hy-tmp/hf_cache/datasets`；
- 在真实环境上先用 `scripts/smolvla_decomposed_eval.py --episodes 0-9` 对比旧权重 4/10，重点看 pick cheese / pick butter 的阶段完成率；再做源轨迹重建原子评测检查原子段是否仍稳定；
- 固定种子/多次重复，减少 flow matching 随机性对 A/B 的影响。
