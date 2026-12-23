# Hybrid 通用工具层（P5-3 第一步）

## 背景

P5-2 的工具是碗/盘专用的：`grasp_align` 依赖碗体检测与碗沿 16 方向先验，
`servo_place` 依赖盘/碗圆检测，并且自动触发只看“腕相机出现碗”，不检查
任务目标。干净评测里这导致 `libero_goal` 的 task7/9 自动抓干扰物丢失原本
VLA 能成功的任务（Hybrid 3/10 vs VLA 5/10），`libero_10` 工具基本被拒绝，
没有收益。

## 本次改动

### 1. 停止自动触发（立即止血）

- 移除主循环里“腕相机检测到碗体且步数 ≥20 就自动 `grasp_align`”的逻辑；
- 所有工具只在 DeepSeek 明确给出 `pick` / `place` / `recover` 建议，并且
  执行器前置条件通过时才会执行；
- DeepSeek 的旧建议名做兼容映射：
  - `grasp_align` → `pick`
  - `align_now` → `place`
  - `retry_grasp` → `recover`

### 2. 工具抽象为通用原语

| 旧工具 | 新工具 | 输入 | 说明 |
|---|---|---|---|
| `grasp_align` | `pick` | `target` grounding（wrist_point/bbox）、`surface_z` | 通用抓取原语：像素点反投影到支撑平面 → 闭环 XY 对齐 → 下降 → 闭合 → 抬升 |
| `servo_place` | `place` | 当前夹持物体 grounding + `receptacle` grounding + `relation` | 通用放置原语：像素反投影估计物体-末端偏移，闭环对中到容器/区域点，下降释放 |
| `retry_grasp` | `recover` | 无 | 通用恢复原语：张爪、抬升、回观察位姿 |

默认注册的工具名现在是 `recover / place / pick`；`servo_place`/`grasp_align`/
`retry_grasp` 不再作为默认工具暴露给监督模型。

### 3. Grounding 输出代替碗/盘专用检测

新增 `src/ai_robot/skills/target_grounding.py`：

- `GroundedTarget` / `GroundingResult` 数据结构；
- `GROUND_SYSTEM` 纯图像 grounding 提示：只要求 VLM 输出 `target` /
  `receptacle` 的 `wrist_point` / `bbox` 与 `relation`，不输出世界坐标；
- `DeepSeekVisionSupervisor.ground()`：按需调用 VLM grounding 并解析；
- `check()` 的 JSON 也支持直接附带 `target` / `receptacle` / `relation`；
  如果 check 没给或工具参数缺失，工具执行前再多调用一次 `ground()` 补全；
- `no_count=True`：grounding 失败/目标不在画面/安全区外的拒绝不消耗调用次数；
- 主循环夹持状态改用 proprio 夹爪窗口 + DeepSeek `grasped` 图像判断，不再依赖
  `detect_bowl_body_wrist` / `detect_plate_wrist` 做默认工具触发。

### 4. 需要后续继续打磨的点

- `pick` 目前按默认桌面支撑平面做反投影，适合桌面上的目标；高柜/高台物体
  仍应交给 VLA 或后续接入深度/表面高度估计；
- 大尺寸物体需要 VLM grounding 指向可抓取的边缘/把手（提示词已要求），后续可
  接 SAM/深度点云做抓取点生成；
- `place` 的 `relation` 目前主要作为元数据和容器点定位，left/right 等相对
  偏移需要 grounding 直接给出目标区域点或后续加入关系几何；
- `libero_goal` / `libero_10` 的 `--hybrid-no-tools` 纯监督基线用于分离
  “DeepSeek 监督本身”与“工具介入”的影响。
