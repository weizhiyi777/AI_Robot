# DeepSeek 拆解 + SmolVLA 原子执行（2026-12-25）

## 目标

验证最终想要的执行形态：

1. **DeepSeek 负责拆解**：只看完整任务指令 + 初始 front/wrist 图像，输出有序的原子技能指令列表；
2. **SmolVLA 原子模型负责执行**：逐条下发原子指令（`pick up the cream cheese box` / `place the cream cheese box in the basket` / `pick up the butter` / `place the butter in the basket`），从真实环境状态连续执行，而不是像此前原子评测那样每条都从源示范重放状态开始；
3. 最终成功仍以 `env.check_success()`（LIBERO 官方判定）为准；阶段切换只用机器人自身 proprio，不读物体坐标、不使用成功谓词。

脚本：`scripts/smolvla_decomposed_eval.py`

## 实现细节

### 1. DeepSeek 拆解

- 输入：完整指令 + 初始 front/wrist 原始图像（256×256），不提供任何物体坐标/步数/成功信息；
- 输出 JSON：`{"task_understanding": "...", "subtasks": [{"kind":"pick|place","instruction":"...", ...}]}`；
- prompt 要求使用与原子训练一致的简短英文句式：
  - `pick up the <object>`
  - `place the <object> in the <receptacle>`
- 同一指令在进程内缓存，10 个 episode 只调用一次 DeepSeek；
- 实测输出（10/10 一致正确）：
  ```json
  {"task_understanding": "把奶油奶酪盒和黄油都放进篮子里。",
   "subtasks": [
     {"kind": "pick", "instruction": "pick up the cream cheese box"},
     {"kind": "place", "instruction": "place the cream cheese box in the basket"},
     {"kind": "pick", "instruction": "pick up the butter"},
     {"kind": "place", "instruction": "place the butter in the basket"}
   ]}
  ```
- DeepSeek 调用 1 次：约 2.8s，765 tokens。

### 2. 原子执行与阶段切换

- 动作协议与完整任务评测保持一致：`flip=rot180, nact=8, chunk` 模式，20Hz，episode 开始 5 步张爪 warmup；每个子任务前 `policy.reset()`；
- 协议只用 proprio 检测阶段完成，不使用 GT/成功谓词：
  - **pick**：夹爪宽度（`mean(abs(robot0_gripper_qpos))`）连续处于 `[0.010, 0.032]`（夹持物体）达 **26 步**；
  - **place**：夹爪宽度连续 `>= 0.034`（已张开）达 **6 步**；
- 这两个帧数来自对训练原子切分边界的统计：
  - 源示范 pick 段结束于闭合命令后 30 帧，物理上首次进入夹持宽度约在闭合后 3–7 帧，因此“进入夹持后约 26 帧”与训练段终点对齐；
  - 源示范 place 段结束于张开命令后 15 帧，物理上首次达到张开阈值约在张开后 9 帧，因此“达到张开后约 6 帧”与训练段终点对齐。
- **初始版本**用“抬升 8cm 即结束 pick + 张开后 10 步结束 place”，会过早切换到 place（此时末端还在 z≈0.53，而训练 place 起点 z≈0.64–0.67），属于 OOD 交接；修正为上述帧数对齐后结果提升。

## 评测结果（`libero_10 task1`，ep0–9）

| 方案 | 完整任务成功率 | 说明 |
|---|---:|---|
| 纯 SmolVLA 完整任务基线 `smol_min_ft5/015000` | **6–7/10** | 原 7/10；复测 6/10 |
| 原子 pilot 权重完整指令 `smol_atomic_ft1/005000` | 4/10 | 同一权重直接跑完整指令 |
| 平衡回放权重完整指令 `smol_atomic_balanced_ft1/013500` | 4/10 | 同上 |
| 原子评测（源轨迹重建起点） | 20/20 | 起点来自训练源轨迹重建（in-distribution） |
| **拆解+原子执行（ck13500，初始阶段切换）** | 2/10 | 阶段切换过早，place 起点 OOD |
| **拆解+原子执行（ck13500，帧数对齐切换）** | **3/10** | 成功 ep3,5,7；失败全部有 pick 未完成 |
| **拆解+原子执行（ck5000，帧数对齐切换）** | **4/10** | 成功 ep0,3,5,7；ep5 的 butter pick 超时但 place 阶段救回 |

结果归档：

- `docs/env_freeze/smolvla_decomposed/ck13500_early_switch.json`
- `docs/env_freeze/smolvla_decomposed/ck13500_aligned_stages.json`
- `docs/env_freeze/smolvla_decomposed/ck5000_aligned_stages.json`

## 结果分析

1. **DeepSeek 拆解部分没有问题**：任务理解、子任务顺序、指令句式、物体/容器名称 10/10 正确，调用开销可忽略。
2. **当前瓶颈是原子 pick 的泛化，不是 place**：
   - ck5000 aligned 运行：pick cheese 完成 7/10、pick butter 完成 6/10；place 阶段只要拿到物体基本都能完成；
   - 4 个成功 episode 均完成完整 4 段；失败 episode 全部至少有一个 pick 超时；
   - ck13500 aligned 运行同样：两个 pick 都完成的 3 个 episode 全部最终成功；
   - 因此当前 3–4/10 的上限主要来自 pick 在真实环境初始布局上的不稳定，而不是分解/放置。
3. **此前原子评测 20/20 的口径需要谨慎解读**：
   - 原子评测的起点是通过回放源示范 + 把目标物体传送到源示范抓取点构造的，复用训练的源 episode 0,1,2,3,5，物体位置/姿态与训练轨迹高度一致；
   - 真实 env ep0–9 是官方评测初始状态，物体位置与源轨迹存在几厘米差异；SmolVLA 原子 pick 在这类小位移下常出现“夹爪不闭合/悬停/碰到篮子/抓空”，失败率明显上升。
   - 这说明原子 20/20 验证了“原子段能学会、能从源示范起点复现”，但不等于“对真实环境初始布局有强泛化”。
4. **失败形态**：
   - pick 超时多数表现为末端已到目标附近但夹爪保持张开/停在低处（部分 episode 后续 place 能意外救回，如 ck5000 ep5）；
   - 少数 pick 跑到篮子附近夹到篮沿（如 ep4/6/8）；
   - 从当前失败状态直接 `policy.reset()` 重试 pick（ep2 验过 140+140 步）没有救回，说明不是单次采样噪声，而是状态/视觉条件进入模型不擅长的区域；
   - SmolVLA flow matching 本身有随机性，同一权重不同 run 成功集合会翻转（ck13500 2/10 → 3/10）。
5. **阶段切换修复的价值**：对齐原子训练段边界后，ck13500 从 2/10 提到 3/10、ck5000 达到 4/10，证明交接状态对齐是必要的；但上限仍受 pick 能力限制。

## 结论与下一步

- **拆解+原子执行链路已跑通**：DeepSeek 拆解准确，原子阶段顺序执行与最终官方判定均可用；当前 4/10 明显低于纯完整任务基线 6–7/10，暂不能替代完整任务模型。
- 要把这条路做起来，优先解决 **原子 pick 泛化**：
  1. 扩充原子训练数据：不仅用 50 条源轨迹的固定起点，还要覆盖更多真实初始布局/物体位置扰动，并把 pick 失败恢复状态纳入数据；
  2. 或增加 pick 阶段专项训练/更大模型/更长训练，并在真实 env ep0–9 上做 held-out 验证（不能用源轨迹重建 20/20 当泛化成绩）；
  3. 在 DeepSeek 监督层加入 pick 完成/失败图像判断 + 重试或视觉 grounding 兜底，而不是只靠 proprio 超时；
  4. 评测固定 seed/多次重复，减少 flow matching 随机翻转对 A/B 的影响；
  5. 继续用“DeepSeek 拆解 + 原子执行”作为最终形态时，可以先用完整任务模型做 fallback，或对 pick 使用更强的完整任务权重，后续再逐段替换为原子技能。
