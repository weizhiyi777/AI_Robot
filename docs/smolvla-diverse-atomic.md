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

## 训练执行（2026-12-25）

- 以 `/hy-tmp/smol_min_ft5/checkpoints/015000/pretrained_model` 为初始化，在新 diverse 数据集上 fine-tune；
- 配置：`steps=15000`（约 240K samples / 2.62 epoch）、`batch_size=16`、`save_freq=5000`、`seed=7`、`num_workers=4`，离线 HF，输出 `/hy-tmp/smol_atomic_diverse_ft1`；
- 训练耗时 6h12m51s，最终 loss ≈ 0.054–0.057；保存 ck5000 / ck10000 / ck15000；
- 训练时必须设置 `HF_DATASETS_CACHE=/hy-tmp/hf_cache/datasets`；
- 真实环境评测使用 `scripts/smolvla_decomposed_eval.py --episodes 0-9`，并用 `--seed` 做多次重复。

## 评测结果（2026-12-26，真实 env `libero_10 task1 ep0–9`）

训练完成后按固定的拆解执行协议评测：

`--flip rot180 --nact 8 --max-steps 520 --warmup-open 5 --pick-hold-frames 26 --place-open-frames 6`

| checkpoint | 成功 | 成功 episode | pick 阶段完成 | place 阶段完成 |
|---|---:|---|---:|---:|
| ck5000 | **0/10** | — | 5/20 | 20/20 |
| **ck10000** | **7/10** | ep0,3,4,5,6,8,9 | **17/20** | 18/20 |
| ck15000 | 3/10 | ep1,4,5 | 13/20 | 20/20 |

对比：

| 方案 | 成功 |
|---|---:|
| 旧原子模型拆解执行（ck5000） | 4/10 |
| 旧原子模型拆解执行（ck13500） | 3/10 |
| 新 diverse 原子模型拆解执行（ck10000） | **7/10** |
| 纯完整任务基线（`smol_min_ft5/015000`） | 6/10 retest / 7/10 original |

分析：

- **新数据多样性有效**：同样 `steps=10000` 水平的拆解执行达到 7/10，已追平纯完整任务模型；pick 阶段完成率从旧模型的约一半提升到 17/20。
- **非单调**：ck5000 只有 0/10（pick 5/20），ck10000 达到 7/10，ck15000 又降到 3/10；说明从单任务初始权重适配 21 任务 heterogeneous 数据时，早期还没完成适配，10k 附近是当前最佳，15k 继续训练反而对 task1 变差/过拟合。
- ck10000 的 3 条失败中：ep1 是第一次 pick cheese 超时、ep2 是 pick butter 超时、ep7 四个阶段都有 timeout；其余 7 条全部 4 阶段完成并由 `env.check_success()` 判定成功。
- 归档 JSON：`docs/env_freeze/smolvla_diverse/eval/ck{5000,10000,15000}.json`。
- 下一步建议：优先重复验证 ck10000（固定 seeds / 多次重复），并从 ck10000 继续短步数（例如 +2k/+3k）或调小学习率/减少新任务采样比例，避免 ck15000 的性能回落；同时补测纯完整任务评测，确认拆解执行是否稳定超过基线。

## ck10000 重复评测（2026-12-26）

为排除 flow-matching 采样随机性，给 `scripts/smolvla_decomposed_eval.py` 增加可选 `--seed`，对 ck10000 在完全相同的 env ep0–9 上重复 4 次（1 次原无 seed + seeds 0/1/2）：

| run | 成功 | 成功 episodes |
|---|---:|---|
| 原评测（unseeded） | 7/10 | 0,3,4,5,6,8,9 |
| seed0 | 7/10 | 0,1,4,5,6,8,9 |
| seed1 | 6/10 | 0,1,2,3,5,6 |
| seed2 | 6/10 | 0,1,4,6,8,9 |
| **合计** | **26/40 = 65%** | 平均 6.5/10，范围 6–7/10 |

逐 episode 通过次数：ep0=4/4, ep6=4/4, ep1/4/5/8/9=3/4, ep3=2/4, ep2=1/4, ep7=0/4。

结论：

- ck10000 的 **6–7/10 是稳定结果**，不是随机抽样碰巧 7/10；
- 对比旧原子拆解模型（4/10、3/10）和纯完整任务基线（6–7/10），新 diverse 数据带来的提升是真实且可重复的；
- 剩余失败仍集中在 pick 阶段（尤其 ep7 黄油 pick、ep2 等）；place 阶段基本都能完成。
- 归档：`docs/env_freeze/smolvla_diverse/eval_repeats/ck10000_seed{0,1,2}.json`。


## 定向失败分析（2026-12-26，ck10000）

对 4 次 ck10000 重复评测（orig + seeds 0/1/2）的失败模式做了阶段级排查，证据保存在 `docs/env_freeze/smolvla_diverse/failure_ep2_ep7/`（`initial_layouts.json` 为 ep0–9 初始物体位置，`sheet1.png` 为 ep7/ep2 初始与阶段结束图像；涉及物体 GT 位置只用于离线诊断，不进入策略或评测切换）。

### 全局阶段统计（4 runs × 10 eps）

- pick 阶段完成 **62/80（77.5%）**，18 次 timeout；
- place 阶段完成 **76/80（95.0%）**，4 次 timeout；
- 成功/失败集中在少数 episode：ep0=4/4、ep6=4/4；ep7=0/4、ep2=1/4；其余 ep 为 2–3/4。

### ep7（0/4）

- 初始布局正常：cheese `[0.0877, -0.2018, 0.4457]`，butter `[0.0515, 0.0681, 0.4455]`，basket `[0.0012, 0.2567, 0.4322]`，均在 ep0–9 正常范围内；
- 4 次评测全部在 **stage0 `pick up the cream cheese box` 就 140 步 timeout**；
- 失败轨迹收尾 eef 约 `[0.056~0.071, 0.343~0.363, 0.733~0.780]`，夹爪 `0.034 → 0.000~0.002`（完全合拢、空夹）；即策略把机械臂带到了篮筐上方/高处，而没有到达 cheese 所在 `y≈-0.20` 区域；
- 后续 place 从失败的物理状态继续，往往也无法完成。属于 **pick 策略方向性漂移/模式失败**，不是 ep7 初始物体位置极端或夹爪没闭合。

### ep2（1/4）

- 初始布局：cheese `[0.1116, -0.1990, 0.4457]`，butter `[0.0260, 0.0745, 0.4455]`，basket `[-0.0050, 0.2528, 0.4322]`；其中 butter 的 x=0.0260 位于 ep0–9 butter x 范围 `[0.0260, 0.0716]` 的边界；
- 4 次评测中 cheese 的 pick/place 都稳定完成；3/4 在 **stage2 `pick up the butter` timeout**（seed1 成功，用了 118 步）；
- 失败收尾 eef 在 `[0.05~0.063, 0.13~0.28, 0.62~0.75]` 或靠近篮筐一侧，夹爪 `0.039 → 0.001~0.009`（已闭合但没夹到物体）；随后 place 阶段仍然能走完 open_frames，但 butter 不在篮筐里，最终 `env.check_success()` 失败；
- 说明 **从篮筐上方状态切换到 pick butter 时存在脆弱性**，可能与物体靠近左侧边界以及 handoff 状态有关；place 本身不是主因。

### 结论与候选修复方向

1. 剩余失败几乎全部是 **pick 失败**（空夹/走错区域），尤其 ep7 stage0 的 cheese pick 和 ep2 stage2 的 butter pick；
2. 直接继续原混合数据训练不会解决（ck15000 已证明回落）；
3. 定向候选：给 atomic pick 数据补充任务初始状态/边缘布局（如 butter 左边界）、以及从篮筐上方 handoff 开始的 pick 状态；或者用 ck10000 + task1 高占比小步数微调并每一步监控；执行侧可评估失败检测+重试/DeepSeek 视觉校验（需保持 GT-free）；
4. ep7 的失败不是布局 OOD 能解释的，需优先检查 pick 策略视觉定位/指令条件是否被篮筐区域吸引（或训练数据中类似首步漂移样本不足）。

## 阿里云盘备份（2026-12-26）

> **2026-12-27 核查更新**：下面提到的两个 20261226 归档、`AI_Robot_venv_libero_20261222.tar.gz`、`oft-object.tar`、`oft-spatial.tar` 在当前 `/Private_Cloud/AI_Robot/` 列表中已不存在；旧 ck10000 / `smol_min_ft5` 权重因此无法从当前云盘恢复（仓库仅保留旧评测 JSON/诊断）。本地相关旧权重目录也已清理。

远端目录：`/Private_Cloud/AI_Robot/`（阿里云盘，`gpushare-cli ali up`；已有旧的 `libero_datasets_20261224.tar` 含 `libero` + `smol-libero`，本次不重复上传）。

本次新增两个归档：

| 归档 | 内容 |
|---|---|
| `smolvla_diverse_20261226.tar`（18G） | `data/HuggingFaceVLA/smol-libero-atomic-diverse`；`smol_atomic_diverse_ft1`（ck5000/10000/15000）；`eval_diverse_*`；`diag_ep2_ep7`；`logs`；`AI_Robot_da69130.bundle` |
| `smolvla_old_atomic_balanced_20261226.tar`（约 23G） | `smol-libero-atomic`、`smol-libero-atomic-balanced` 数据集；`smol_min_ft5`、`smol_multi_ft2`、`smol_atomic_ft1`、`smol_atomic_balanced_ft1`；旧评测结果和日志 |

备份已完成（2026-12-26 09:02）：两个归档均上传成功，远端 `ali ls` 校验存在，本地 tar 已删除；状态/日志：`/hy-tmp/logs/backup_20261226.status`、`/hy-tmp/logs/backup_20261226.log`。流程为逐个 tar 打包→上传→用 `ali ls` 校验远端存在→删除本地 tar，再处理下一个。清单副本见 `docs/env_freeze/smolvla_diverse/BACKUP_README_20261226.txt`。

恢复示例：

```bash
tar xf smolvla_diverse_20261226.tar -C /hy-tmp
git clone /path/to/AI_Robot_da69130.bundle AI_Robot
```

## 阿里云盘备份（2026-12-27，当前 base-init 轮次）

远端目录 `/Private_Cloud/AI_Robot/`，新前缀 `smolvla_diverse_base_20261227_`。每个分片上传后立即下载回做 SHA256 校验，校验通过后才删除本地分片。

| 组件 | 远端文件 | 分片 | 大小 | 内容 |
|---|---|---:|---:|---|
| checkpoints | `smolvla_diverse_base_20261227_checkpoints.tar.part-*` | 17 | 17,239,152,640 B | `/hy-tmp/smol_atomic_diverse_ft1_base/` 全部 9 个 checkpoint（002000–018000，含 `pretrained_model` + `training_state`）、`/hy-tmp/eval_diverse_base/`、`/hy-tmp/logs/` |
| env | `smolvla_diverse_base_20261227_env.tar.gz.part-*` | 5 | 4,658,553,794 B | 完整 `.venv-smol`、`.venv-libero`、`third_party/LIBERO`、`assets`，以及 `env_aux/`（env_extras、openvla-oft、libero-config、pip freeze、versions） |
| snapshot | `smolvla_diverse_base_20261227_snapshot.tar.gz` | 1 | 29,476,773 B | 当前工作树 `repo_current.tar`、`AI_Robot_current_smolvla_diverse_base_20261227.bundle`、git diff/status |

同时上传 `smolvla_diverse_base_20261227_manifest.json`、`..._SHA256SUMS.txt`、`..._BACKUP_README.txt`、`..._backup.log`。清单/校验/恢复说明仓库副本：`docs/env_freeze/smolvla_diverse/BACKUP_README_20261227.txt`、`BACKUP_MANIFEST_20261227.json`、`BACKUP_SHA256SUMS_20261227.txt`。

- **数据与初始化模型**已由 20261226 备份覆盖并复核仍在远端：`smolvla_diverse_base_20261226_dataset.tar.part-000..011`（`smol-libero-atomic-diverse`，12,666,675,200 B）、`..._models.tar.part-000..001`（`/hy-tmp/models`，1,222,973,440 B）、`..._snapshot.tar.part-000`（550,236,160 B）。
- **part-003 已修正（2026-12-27）**：checkpoints 的 part-003 首次上传曾截断为 310 MiB，重传文件曾被网盘命名为 `...(1).part-003`；现已删除残片并把完整文件重命名为标准 `smolvla_diverse_base_20261227_checkpoints.tar.part-003`（1,073,741,824 B，SHA256 `d01b56227c0802cb33095287f03ab93e07bc8d81a56fc353668e03f326a07373` 复核一致）。远端 17 个分片现均为标准命名，按 `part-000..016` 顺序拼接即可。
- 恢复命令见 `BACKUP_README_20261227.txt`（checkpoints 解压到 `/hy-tmp`；env 解压到 `/root/Code/AI_Robot` 后把 `env_aux/*` 拷回 `/hy-tmp` 与 `~/.libero`；dataset 解压到 `/hy-tmp/data/HuggingFaceVLA`；models 解压到 `/hy-tmp`）。
