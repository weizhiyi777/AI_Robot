# LIBERO 评测效率优化

针对 GPU 利用率低 / 单任务墙钟偏长的问题，在保持 VLA 与 hybrid 判定口径不变的前提下，
做了两项默认开启的优化：

## 1. 按需渲染（on-demand rendering）

**问题**：`LiberoBackend` 之前以 `use_camera_obs=True` 构造环境，robosuite 会在
每个 `env.step` 内为 `agentview` + `robot0_eye_in_hand` 分别渲染 256×256 图像；
而 VLA 每 8 步才用一次图、DeepSeek 更低频，导致大量 CPU 软渲染（当前容器无
硬件 EGL，Mesa/llvmpipe）被浪费。

**改动**：
- `compat.make_env(..., use_camera_obs=...)` 支持关闭每步相机 obs；
- `LiberoBackend(on_demand_render=True)` 只在 `render()` 时调用
  `env.sim.render(width, height, camera_name=...)`，并按当前仿真状态缓存，
  `step()`/`reset()` 时清空缓存；
- `LiberoBackend(settle_for_spec=...)` 保留给 hand 模式建 spec 使用的初始
  10 步沉降（VLA/hybrid 仍沿用默认行为）。

**实测（libero_object task0，20 步零动作平均）**：

| 模式 | env.step 平均 |
|---|---:|
| 每步相机 obs（旧） | 0.2172 s |
| 按需渲染（新，不含渲染） | 0.0312 s |
| `sim.render` 单相机 | 0.110 s (front) / 0.075 s (wrist) |

按每 8 步一个 VLA chunk 摊薄，环境侧每步约从 0.217s 降到 0.054s（约 4×）。

## 2. DeepSeek 监督异步化（async checks）

**问题**：`HybridVlaSkill` 原来在 VLA 推理后同步调用 `supervisor.check()`，
每次网络往返数秒，期间 CPU 环境步进和 GPU 推理都停下来等 API。

**改动**：
- `HybridVlaSkill(async_checks=True)` 在 check 边界用后台 daemon 线程发起
  `supervisor.check()`（传当前帧、计划、历史、工具反馈快照）；
- 主循环继续执行当前 VLA 动作 chunk；后续 query 边界再 `get_nowait()` 消费结果，
  结果消费后再执行 `retry_grasp` / `grasp_align` / `servo_place` 等工具；
- 同一时刻只允许一个 in-flight check；`checks` 仍受 12 次上限约束；
- 保留 `--sync-checks` 作为对照，保留 `--no-on-demand-render` 作为旧渲染对照。

## 3. 实测收益

| 评测 | 旧墙钟（skill） | 新墙钟（skill） | 加速 |
|---|---:|---:|---:|
| 纯 VLA，libero_object task1（123 步） | 42.2 s | 23.5 s | 1.80× |
| Hybrid，libero_object task1 | 49.2 s | 24.2 s | 2.03× |
| Hybrid，libero_spatial 全 10 task | 735.1 s（trial 867.0s） | 273.3 s（trial 351.7s） | 2.69×（trial 2.47×） |

说明：
- 单任务首次 trial 的 `wall` 含 ~40s 模型加载；上表 hybrid skill 为
  `[hybrid] done wall=...`，trial 总墙钟含模型加载/环境重建。
- VLA query 本身约 0.83s 不变；新 `[vla] query` 约 1.0s 是因包含两张图
  按需渲染（~0.185s）。
- 新完整 spatial hybrid 单次结果 7/10（旧 8/10）：异步结果比同步慢一个
  chunk 生效，且按需渲染与 obs 采样时刻存在极小的像素时序差异，边界任务
  （task4/7 失、task6 得）可能翻转；需要严格复现旧时序时可加
  `--sync-checks --no-on-demand-render`。
- EGL 硬件渲染未启用：当前容器只暴露 `/dev/nvidia1` + `nvidiactl/uvm`，
  缺少 `/dev/dri` 与 `/dev/nvidia-modeset`，`eglQueryDevicesEXT` 返回 0；
  因此继续使用 Mesa CPU 渲染。

## 4. CLI

```bash
# 默认：按需渲染 + 异步 DeepSeek check
python -m ai_robot.eval.libero_eval --suite libero_spatial --tasks all \
  --exec-mode hybrid --verbose --out artifacts/hybrid_spatial.json

# 对照/严格旧路径
python -m ai_robot.eval.libero_eval ... --no-on-demand-render
python -m ai_robot.eval.libero_eval ... --sync-checks
```

评测 JSON 的 `config` 中会记录 `on_demand_render` 与 `async_checks` 实际取值。

## 5. 干净全量评测（优化后代码，2026-12-23）

8 个评测串行运行（每个进程重新加载模型），命令与耗时记录在
`docs/env_freeze/clean_optimized_results/opt_eval_timing_summary.log`；
总墙钟 **4406s（73m26s）**。

| 套件 | 方法 | 成功率（旧 → 新） | 耗时（旧 trial 和 → 新进程） | 加速 |
|---|---|---:|---:|---:|
| libero_spatial | 纯 VLA | 6/10 → 4/10 | 803.5s → 412s | 1.95× |
| libero_spatial | Hybrid | 8/10 → 7/10 | 867.0s → 384s | 2.26× |
| libero_object | 纯 VLA | 7/10 → 9/10 | 800.3s → 383s | 2.09× |
| libero_object | Hybrid | 9/10 → 9/10 | 826.4s → 428s | 1.93× |
| libero_goal | 纯 VLA | 5/10 → 5/10 | 969.5s → 418s | 2.32× |
| libero_goal | Hybrid | 1/10 → 3/10 | 1520.7s → 521s | 2.92× |
| libero_10 | 纯 VLA | 2/10 → 0/10 | 1819.9s → 912s | 2.00× |
| libero_10 | Hybrid | 0/10 → 0/10 | 2109.9s → 948s | 2.23× |

- 总耗时：旧 `wall_total_s` 之和 9717.2s → 新进程实际墙钟 4406s（**2.21×**）；
  新 JSON `wall_total_s` 之和 4349.4s。
- 新结果单人单 episode，success 受图像帧时序微小差异影响，边界任务有翻转
  （如 spatial 纯 VLA 6→4、object 纯 VLA 7→9）；如需严格复现旧时序可用
  `--sync-checks --no-on-demand-render`。
- 本轮 hybrid token 总量 582,273（spatial 89,494 / object 133,140 /
  goal 151,043 / 10 208,596），全部 rc=0。
