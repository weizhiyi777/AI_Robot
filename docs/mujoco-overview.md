# MuJoCo 能做什么

MuJoCo（Multi-Joint dynamics with Contact）是 DeepMind 维护的**机器人物理仿真引擎**，核心优势是**接触动力学算得准又快**，是机器人控制 / 强化学习 / 操作研究的事实标准之一。

## 它擅长什么

| 能力 | 说明 |
|------|------|
| **刚体动力学** | 关节、连杆、多体系统；自由关节 / 铰链 / 滑动 / 球关节 |
| **接触与摩擦** | 箱、球、圆柱、胶囊、网格、高度场、SDF 之间都能碰；摩擦锥、软接触、穿透恢复 |
| **驱动器建模** | 电机（力矩）、位置 / 速度伺服、肌腱（tendon）、通用传动；可自写 PD 闭环 |
| **传感器** | IMU、力 / 力矩、触觉、测距、相机（RGB / 深度 / 分割） |
| **约束** | 等式约束（焊接、关节限位、闭链）、接触约束、摩擦约束 |
| **建模格式** | **MJCF**(XML) 与 URDF；`mujoco_menagerie` 提供大量现成机器人模型 |
| **渲染** | OpenGL（GLFW / EGL / OSMesa），支持离屏渲染、深度图、分割掩码 |
| **性能** | 纯 CPU 即很快（单步毫秒级甚至更快）；**500Hz–1kHz 物理步进轻松**；物理不需要 GPU |
| **生态** | Python 官方绑定、Gymnasium/MuJoCo、dm_control、**MJX**（JAX/GPU 加速）、`mujoco_menagerie` |

## 它不擅长 / 做不到

- **不是游戏引擎**：画质朴素（无 PBR 级光追），不适合大规模开放世界场景。
- **不是多机器人分布式 / 大规模场景仿真**（那是 Isaac Sim / SAPIEN 的领域）。
- 没有内置的"场景编辑器 GUI"（新版有 simulate 工具，但仍偏工程）。
- 复杂软体 / 可变形物体支持有限（近年有 flex/deformable，但不如专业引擎）。

## 基本用法（Python）

```python
import mujoco

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# 物理步进
mujoco.mj_step(model, data)

# 读状态
print(data.qpos, data.qvel, data.xpos, data.ctrl)

# 离屏渲染（Linux 无显示环境需设置 MUJOCO_GL=egl 或 osmesa）
renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data, camera="front")
frame = renderer.render()  # numpy RGB 数组
```

关键对象：

- `model`：几何、惯量、关节、执行器、相机等定义
- `data`：运行时的 `qpos`（位置）、`qvel`（速度）、`ctrl`（控制输入）、`xpos`/`xquat`（世界位姿）、`sensordata`
- `mj_step`：前进一个物理步（步长由 `model.opt.timestep` 决定）
- `Renderer`：离屏渲染器，可指定相机 / 高度 / 宽度

## 在项目中的角色

MuJoCo 就是架构里的 **L0 仿真层 + L1 控制执行**：

- **L0**：500Hz 步进物理，30FPS 渲染相机画面，返回机器人状态。
- **L1**：接收"目标位姿 / 关节目标"，做 IK 和 PD / 插值，把平滑后的力矩或位置写回 MuJoCo。

> 一句话：**MuJoCo 负责"身体和物理世界"，大模型负责"大脑"，中间我们补"技能和小脑"。**

## 参考

- 官方文档：https://mujoco.readthedocs.io/
- 模型库：https://github.com/google-deepmind/mujoco_menagerie
- MJX（GPU）：https://github.com/google-deepmind/mujoco/tree/main/mjx
