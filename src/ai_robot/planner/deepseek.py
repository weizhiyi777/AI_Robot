"""DeepSeek 决策层（OpenAI 兼容 API，支持可选图像输入、多轮闭环规划）。"""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import threading
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..sim.scene import DEFAULT_SPEC
from ..sim.spec import SceneSpec
from .schema import Plan, PlanError, validate_op, validate_plan

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
# 默认关闭 reasoning（结构化动作规划不需要长思考，显著降延迟/省 token）
# 可通过环境变量 DEEPSEEK_REASONING_EFFORT 或 --reasoning 覆盖：
#   none/off -> 关闭思考；default/auto -> 模型默认（开启思考）；也可传 low/medium/high
DEFAULT_REASONING_EFFORT = "none"


def normalize_reasoning_effort(value: str | None) -> str | None:
    if value is None:
        value = os.environ.get(
            "DEEPSEEK_REASONING_EFFORT", DEFAULT_REASONING_EFFORT
        )
    v = str(value).strip().lower()
    if v in ("", "default", "auto", "on"):
        return None
    if v in ("none", "off", "disabled", "false", "0"):
        return "none"
    return v

SYSTEM_PROMPT = """你是 Franka Panda 机械臂的 L2 决策层。根据用户指令、任务上下文、历史执行记录和当前结构化观测，输出当前这一轮的动作分块 (chunk) JSON。

## 观测字段
- time: 仿真时间（秒）
- robot.ee_pos: 夹爪末端 tcp 的世界坐标（tcp 在两指尖中心）
- robot.ee_quat: tcp 姿态四元数 [w,x,y,z]
- robot.gripper_open: 0=完全闭合，1=完全张开
- objects.blocks.<name>.pos: 各彩色方块（边长 4cm）中心坐标；可用方块：
  - red_block（红方块）、green_block（绿方块）、blue_block（蓝方块）
- objects.bins.<name>.center / rim_z / inner_half: 各开口箱中心、箱沿高度、内部半宽；可用箱子：
  - blue_bin（蓝箱）、green_bin（绿箱）
- table_z: 桌面高度（0.22）

## 可用 op（chunk 内按顺序执行）
- {"op":"pick","object":"red_block"} 自动走到指定方块当前位置（桌面或箱内均可）、夹起并抬升 10cm；object 可省略（默认 red_block）
- {"op":"place","bin":"blue_bin"} 把当前夹持的方块放进指定箱子；bin 可省略（默认 blue_bin）
- {"op":"pick_and_place","object":"green_block","bin":"green_bin"} 自动抓取指定方块并放入指定箱子；object/bin 可省略（默认 red_block / blue_bin）
- {"op":"home"} 回到初始位姿并张开夹爪
- {"op":"flip","object":"red_block"} 抓起指定方块（若未夹持）并抬到搬运高度，原地平滑旋转 180° 完成"翻面/转向"；完成后仍夹持方块，可接 move_to 放下；自带抓取，不要先 pick 再 flip；object 可省略（默认 red_block）
- {"op":"move_to","pos":[x,y,z],"quat":"top_down"或"keep","gripper":0..1}
    quat 可省略（默认 top_down，夹爪竖直向下）；"keep"=保持当前朝向；gripper 省略=保持当前开合
- {"op":"set_gripper","open":0..1}
- {"op":"wait","seconds":0.1..3}

## 多轮闭环规划（重要）
- 任务可能很长（如多次搬运/巡检多个位置）。每次只输出接下来的一小段动作，chunk 通常 1–4 个 op（硬上限 20）；不要把多个独立阶段塞进同一个 chunk，完整抓放可用 1 个技能 op（如 pick_and_place）表达
- 系统会流式解析并**在执行到第一个 op 后立即开始动作**，因此 chunk 越短首动作越快；但每个 chunk 应在一个**清晰稳定、可交接的状态**结束（例如：抓取并抬稳后结束；或已松开夹爪并抬起后结束）。不要在“夹持方块已降到目标位置但尚未松开/抬起”这种半完成状态结束本轮
- 若看到上下文标注“上一轮正在执行中，即将完成”，说明随附观测可能是上一轮执行中途的旧状态：请以“上一轮 ops 全部执行完后的预期终态”作为规划起点，绝对不要重复上一轮 ops 已包含的动作
- status 表示本轮 chunk 执行完后整个任务是否完成：
  - "in_progress"：还需继续，系统执行完本轮后会带上新观测和历史让你规划下一轮
  - "done"：本轮动作执行完，整个任务就全部完成
- 本轮 chunk 会被完整执行；若任务已全部完成或无需动作，输出 status="done" 且 chunk=[]
- 如果本轮 chunk 已经能完成用户指令的全部剩余目标，必须把 status 设为 "done"，不要为“确认”多留一轮空 chunk
- 用历史记录跟踪已完成进度，不要重复已完成的目标；需要重抓时用 pick（会自动找方块当前位置）
- 涉及多个方块/多个箱子时，必须明确区分 object 和 bin；按用户顺序逐个处理并记录已完成项，不要漏做或重复；不要假设场景里只有一个红方块或蓝箱
- 在桌面/箱子外放置：先 move_to 到目标上方（z≥0.40），再下降到释放高度（桌面释放约 z≈table_z+0.035，箱子释放约 z≈0.31），set_gripper open=1.0，wait 0.2，再抬起
- 连续搬运同一个方块到多个位置时（例如依次放到蓝框 4 个方位外侧）：每次松开夹爪后，如果下一轮还要抓同一方块，本轮可以省略最后的“抬回高处” move_to，停在释放高度结束（set_gripper open=1.0 后 wait 0.2 即可）；系统下一轮 pick 会直接原地闭合重抓，避免抬起再下降的停顿。若这是最后一步或下一轮不再需要抓它，才正常抬起
- 围绕某个箱子外侧桌面放置（如前后左右）：方块中心距该箱 center 建议约 0.13m（例如前方 (bin_x, bin_y-0.13)、后方 (bin_x, bin_y+0.13)、左侧 (bin_x-0.135, bin_y)、右侧 (bin_x+0.135, bin_y)）；太近会导致张开的夹爪碰箱壁，后方过远会超出臂展；注意另一个箱子的位置，避免把方块放到另一个箱子上/碰壁
- 松开夹爪后若要再次移动方块，必须重新抓取（pick 或 move_to 下降 + set_gripper open=0.0 + 抬起）
- 遇到"翻面/翻转/转个面"用 flip 完成（无标记对称立方体以原地旋转 180° 近似）；flip 后若要保持旋转后的朝向，后续 move_to 用 quat="keep"
- 思考保持简洁，直接给出可执行计划；若某子目标现有 op 无法精确完成（如抛掷），用现有 op 做合理近似并在 plan 中说明，不要反复推演物理细节
- 放回"起点"等位置时参考上下文中给出的任务开始时对应方块位置

## 约束
- 只输出 JSON 对象：{"plan":"简短计划","status":"in_progress"或"done","chunk":[op, ...]}
- 若提供了多帧视觉观测（带时间戳），以最后一帧为当前状态，前面帧用于判断运动趋势；结构化观测字段优先作为精确坐标依据
- 名义工作空间: x∈[0.28,0.82], y∈[-0.42,0.42], z∈[0.23,0.72]，但机械臂实际可达范围受臂展限制，规划时必须遵守：
  - 用水平距离 r=hypot(x,y) 检查可达性：搬运高度 z≈0.42 时 r 应≤0.71；z≈0.30 时 r≤0.77；桌面释放高度 z≈0.255 时 r≤0.78
  - 尤其 x 较大的远侧角点在高处不可达（如 (0.78,0.38)、(0.72,0.36) 在 z=0.42 都会 IK 失败）；不要简单把坐标往 x=0.82/y=0.42 推
  - 桌面几何尺寸 x∈[0.25,0.89], y∈[-0.45,0.45]；若用户说“桌角/角落”，请选可达角点，例如近侧桌角 (0.27,±0.40)，或远侧可达桌角近似 (0.68,±0.36)；不要选几何远端 (0.89,±0.45)
  - 靠近桌角/远端放置时，搬运高度降到 z≈0.30–0.34（仍高于箱沿 rim_z≈0.27），不要在高处先移到目标正上方；必要时先在中间位置（如 (0.60,0.30)）降低高度再斜向移动
- 若历史里出现 `IK 未收敛`：说明目标位姿接近/超出臂展，不要原样重复或只把坐标改 2–4cm；应明显降低搬运高度、向机器人方向缩小目标 (减小 x 或 |y|)、改用可达桌角，或分两步先移到中间位置
- 抓取方块时 tcp 下到目标方块中心高度 z≈objects.blocks.<object>.pos[2]；下降前确保夹爪张开
- 搬运时通常保持 z≈0.40 避免碰到箱沿 rim_z≈0.27；但远端/桌角除外，见上面的可达性约束
- 简单抓放优先用 pick / place / pick_and_place；自定义位置用 move_to/set_gripper 组合
- 只使用观测中存在的物体；不要编造传感器数据
"""


def build_system_prompt(spec: SceneSpec) -> str:
    """按场景规格生成 L2 系统提示（LIBERO 等非默认场景用）。

    原 M2 场景仍用模块级 ``SYSTEM_PROMPT``（逐字不变，保证回归）；
    这里为任意 SceneSpec 生成等价的场景化提示：物体/容器清单、抓取与
    释放高度、工作空间边界、success 字段语义全部由规格驱动。
    """
    obj_lines: list[str] = []
    for name, o in spec.objects.items():
        note = (
            f"，边缘捏取偏移 {o.grasp_offset:g}m（技能自动处理）"
            if o.grasp_offset
            else ""
        )
        obj_lines.append(
            f"  - {name}: 尺寸≈{o.size:g}m{note}；"
            f"抓取高度 grasp_z={spec.grasp_z(name):.3f}，"
            f"抓取前悬停={spec.approach_z(name):.3f}"
        )
    rec_lines: list[str] = []
    for name, r in spec.receptacles.items():
        cx, cy = r.center
        extra = "（本身也是可抓物体）" if r.graspable else ""
        rec_lines.append(
            f"  - {name}: 中心=({cx:.3f},{cy:.3f})，"
            f"上表面 top_z={r.top_z:.3f}，"
            f"释放高度 place_z={r.top_z + r.place_dz:.3f}，"
            f"“在内”半宽 inner={r.inner:.3f}{extra}"
        )
    ws = spec.workspace
    dobj = spec.default_object or "(见物体清单)"
    drec = spec.default_receptacle or "table"
    return f"""你是 Franka Panda 机械臂的 L2 决策层。根据用户指令、任务上下文、历史执行记录和当前结构化观测，输出当前这一轮的动作分块 (chunk) JSON。

## 观测字段
- time: 仿真时间（秒）
- robot.ee_pos / robot.ee_quat: 夹爪 tcp 的世界坐标与姿态四元数 [w,x,y,z]
- robot.gripper_open: 0=完全闭合，1=完全张开
- objects.items.<name>.pos: 各物体中心世界坐标；size=特征尺寸；grasp_offset=技能自动施加的捏取偏移
- objects.receptacles.<name>: 可放置目标的 center / top_z / place_z（建议释放高度）/ inner（“在内”半宽）/ graspable
- success: 后端官方任务判定。**true 表示任务已成功：必须立即输出 status="done" 且 chunk=[]**
- table_z: 桌面高度；workspace: 工作空间边界（坐标超出会被系统自动限幅到边界内）

## 场景（由场景规格生成）
- 桌面高度 table_z = {spec.table_top_z:.3f}；搬运高度 lift_z = {spec.lift_z():.3f}
- 工作空间: x∈[{ws['x'][0]:.2f},{ws['x'][1]:.2f}]，y∈[{ws['y'][0]:.2f},{ws['y'][1]:.2f}]，z∈[{ws['z'][0]:.3f},{ws['z'][1]:.3f}]
- 可抓取物体:
{chr(10).join(obj_lines)}
- 可放置目标:
{chr(10).join(rec_lines)}

## 可用 op（chunk 内按顺序执行）
- {{"op":"pick","object":"{dobj}"}} 走到指定物体当前位置（桌面或容器上均可）、夹起并抬升；object 可省略（默认 {dobj}）
- {{"op":"place","bin":"{drec}"}} 把当前夹持的物体放到指定目标上；bin 可省略（默认 {drec}）
- {{"op":"pick_and_place","object":"...","bin":"..."}} 抓取并放置一步完成；object/bin 可省略（默认同上）
- {{"op":"home"}} 回到初始位姿并张开夹爪
- {{"op":"flip","object":"{dobj}"}} 抓起并原地旋转 180°（本后端旋转较慢，非必要不用）
- {{"op":"move_to","pos":[x,y,z],"quat":"top_down"或"keep","gripper":0..1}}
    quat 可省略（默认 top_down）；"keep"=保持当前朝向；gripper 省略=保持当前开合
- {{"op":"set_gripper","open":0..1}}
- {{"op":"wait","seconds":0.1..3}}

## 多轮闭环规划（重要）
- 每次只输出接下来的一小段动作，chunk 通常 1–4 个 op（硬上限 20）；完整抓放可用 1 个技能 op（pick_and_place）表达
- 系统会流式解析并**在执行到第一个 op 后立即开始动作**，chunk 越短首动作越快；每个 chunk 应在一个清晰稳定、可交接的状态结束（如抓稳后、或松开并抬起后），不要停在“已夹持但未松开/未抬起”的半完成状态
- status 表示本轮 chunk 执行完后整个任务是否完成："in_progress"=还需继续（系统会带上新观测和历史让你规划下一轮）；"done"=整个任务全部完成
- 若观测里 success=true，必须输出 status="done" 且 chunk=[]
- 若本轮 chunk 已能完成全部剩余目标，必须设 status="done"，不要为“确认”多留一轮空 chunk
- 用历史记录跟踪已完成进度，不要重复已完成的目标；需要重抓时用 pick（自动走到物体当前位置）
- **事实纪律**：每轮简报（物体位置/在…上/夹爪开合/任务判定）是唯一事实来源；禁止把计划或意图当成已执行结果，简报与预期不符时以简报为准重新规划；未经简报确认不要声称“已放入/已完成”
- 执行报错会带“最后阶段/原因”（如：失败于 move_to(目标上方) 未达容差），先据此定位再调整方案，不要原样重试
- 涉及多个物体/多个目标时，必须明确区分 object 和 bin，按用户顺序逐个处理，不要漏做或重复
- pick 失败会自动回 home 并换 90° 重试一次；若连续失败，先分析原因调整策略（换位置/先 move_to 调整/分步），不要原样重复
- 思考保持简洁，直接给出可执行计划；某子目标现有 op 无法精确完成时用现有 op 合理近似并在 plan 中说明

## 约束
- 只输出 JSON 对象：{{"plan":"简短计划","status":"in_progress"或"done","chunk":[op, ...]}}
- 只使用观测 objects.items / objects.receptacles 中存在的名称；不要编造物体或传感器数据
- 坐标限幅由系统按场景规格自动完成；放置高度用 receptacle 的 place_z，抓取高度参考物体的 grasp_z
- 若历史里出现执行失败，先分析失败原因再调整策略，不要原样重复失败的动作
"""


class DeepSeekError(RuntimeError):
    pass


def build_image_system_prompt(spec: SceneSpec) -> str:
    """P4 image 档系统提示：视觉输入 + 符号接口。

    不含任何位置/坐标/成功判定等特权信息——位置关系由模型
    从俯视图判断；只给合法名字清单（符号接口）与 op 规则。
    """
    obj_names = ", ".join(spec.objects.keys())
    rec_names = ", ".join(spec.receptacles.keys())
    dobj = spec.default_object or "(见物体清单)"
    drec = spec.default_receptacle or "table"
    return f"""你是 Franka Panda 机械臂的 L2 决策层（视觉模式）。你会收到：用户指令、机器人俯视相机图像（agentview，画面下方是机械臂本体）、以及当前观测 JSON。

## 观测字段（视觉模式：没有坐标）
- available_objects: 本场景可抓取物体的合法名字清单
- available_receptacles: 本场景可放置目标的合法名字清单
- **没有任何坐标/位置/成功判定字段**——物体在哪、在谁之间、在谁里面、是否已完成，全部由你从图像与执行反馈判断
- 多轮规划时历史只含动作与结果反馈（不含位置），以最新图像为准

## 场景
- 可抓取物体: {obj_names}
- 可放置目标: {rec_names}
- 抓取/释放高度与偏移由技能层自动处理，你只需指定 object 和 bin 的名字

## 可用 op（chunk 内按顺序执行）
- {{"op":"pick","object":"{dobj}"}} 走到物体当前位置、夹起并抬升；object 可省略（默认 {dobj}）
- {{"op":"place","bin":"{drec}"}} 把当前夹持的物体放到指定目标上；bin 可省略（默认 {drec}）
- {{"op":"pick_and_place","object":"...","bin":"..."}} 抓取并放置一步完成；object/bin 可省略
- {{"op":"home"}} 回到初始位姿并张开夹爪
- {{"op":"wait","seconds":0.1..3}}
- 低层 op（move_to/set_gripper/flip）仅在必要时使用

## 空间关系判断（重要）
- 指令用空间关系指称物体（on / next to / between / in / under 等）时，必须两步推理：
  1. 先在图中定位指令里的**参照物**（如 ramekin、plate、basket），确认它在图中的位置
  2. 再逐一检查同类候选物体与该参照物的关系，选出恰好满足指令关系的那一个
- 存在多个同类物体（如两个黑碗）时必须分别核对，禁止凭“看起来近”直觉选择；选定前先自检：“参照物在图中位于…；候选 A 在它…；候选 B 在它…；所以选 …”
- 注意叠放与遮挡：一个物体位于另一物体正上方（部分遮挡下方物体）即为 on；被遮挡的物体可能只露出边缘，不要漏看

## 多轮闭环规划（重要）
- 每次只输出接下来的一小段动作，chunk 通常 1–4 个 op（硬上限 20）；完整抓放可用 1 个技能 op（pick_and_place）表达
- status 表示本轮 chunk 执行完后整个任务是否完成："in_progress"=还需继续（系统会带上新图像和历史让你规划下一轮）；"done"=整个任务全部完成
- **事实纪律**：只有当最新图像/执行反馈确认目标已达成才输出 done；禁止把计划或意图当成已执行结果；执行报错会带“最后阶段/原因”，先据此定位再调整方案，不要原样重试
- 用历史记录跟踪已完成进度，不要重复已完成的目标；需要重抓时用 pick（自动走到物体当前位置）
- pick 失败会自动回 home 并换 90° 重试一次；若连续失败，先分析原因调整策略，不要原样重复
- 涉及多个物体/多个目标时，必须明确区分 object 和 bin，按用户顺序逐个处理，不要漏做或重复
- 思考保持简洁，直接给出可执行计划

## 约束
- 只输出 JSON 对象：{{"plan":"简短计划","status":"in_progress"或"done","chunk":[op, ...]}}
- object/bin 只能用观测清单里存在的名字；不要编造物体或传感器数据
"""


class EmptyContentError(DeepSeekError):
    """模型 content 为空（通常是 reasoning 用尽了 max_tokens）。"""

    def __init__(self, message: str, reasoning: str | None = None):
        super().__init__(message)
        self.reasoning = reasoning


class PlanningCancelled(DeepSeekError):
    """规划请求被新指令/停止抢占取消。"""


class ChunkOpExtractor:
    """从流式累积的 JSON 文本里增量提取 chunk 数组中的完整 op 对象。"""

    def __init__(self) -> None:
        self.pos = 0
        self.arr_start: int | None = None
        self.done = False

    def feed(self, buffer: str) -> list[dict]:
        out: list[dict] = []
        if self.done:
            return out
        if self.arr_start is None:
            m = re.search(r'"chunk"\s*:\s*\[', buffer)
            if not m:
                return out
            self.arr_start = m.end()
            self.pos = self.arr_start
        i = self.pos
        n = len(buffer)
        while i < n:
            ch = buffer[i]
            if ch == "]":
                self.done = True
                i += 1
                break
            if ch != "{":
                i += 1
                continue
            start = i
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                c = buffer[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            if j >= n or depth != 0:
                # 对象还没收完，下次从 start 重新扫描
                self.pos = start
                return out
            try:
                obj = json.loads(buffer[start : j + 1])
            except json.JSONDecodeError as e:
                raise PlanError(f"chunk 元素不是合法 JSON: {e}") from e
            out.append(obj)
            i = j + 1
        self.pos = i
        return out


@dataclass
class LLMResult:
    content: str
    latency: float
    reasoning: str | None = None
    usage: dict | None = None


_BASHRC_EXPORT_RE = re.compile(
    r"^\s*(?:export\s+)?((?:DEEPSEEK|OPENCODE)_[A-Z_0-9]+)\s*=\s*(.*)$"
)


def _unquote(value: str) -> str:
    """去掉 shell 赋值右侧的引号与行尾注释。"""
    v = value.strip()
    if "#" in v and not (len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]):
        v = v.split("#", 1)[0].strip()
    if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]:
        return v[1:-1]
    return v


def load_bashrc_env() -> dict[str, str]:
    """解析 ``~/.bashrc`` 里的 ``export DEEPSEEK_*``（取最后一次赋值）。

    非交互 ssh 执行命令时 bashrc 开头的 ``[ -z "$PS1" ] && return`` 会让
    导出不生效，所以这里手动读取文件，保证 ``ssh host './scripts/...'``
    也能拿到 key。
    """
    p = Path(os.path.expanduser("~/.bashrc"))
    if not p.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for line in p.read_text(errors="replace").splitlines():
            m = _BASHRC_EXPORT_RE.match(line)
            if not m:
                continue
            val = _unquote(m.group(2))
            if val:
                out[m.group(1)] = val
    except OSError:
        return {}
    return out


def _truthy_env(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_opencode_cli_token() -> str | None:
    """读取本机 OpenCode CLI 已登录的 OAuth access token（Go 套餐）。

    仅当 ``OPENCODE_USE_CLI=1`` 时由 :func:`load_deepseek_config` 调用。
    从 ``~/.local/share/opencode/opencode.db`` 的 credential 表以只读方式
    读取；token 过期或读取失败返回 None（自动回退到 API key/其他配置）。
    """
    db = Path(os.path.expanduser("~/.local/share/opencode/opencode.db"))
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute(
                "select value from credential where integration_id='opencode' "
                "and active=1 order by time_updated desc limit 1"
            ).fetchone()
        finally:
            con.close()
        if not row or not row[0]:
            return None
        cred = json.loads(row[0])
        if not isinstance(cred, dict) or cred.get("type") != "oauth":
            return None
        token = cred.get("access")
        if not token:
            return None
        expires = cred.get("expires")
        if expires is not None:
            try:
                exp_val = float(expires)
                exp_ms = exp_val if exp_val > 1e12 else exp_val * 1000.0
                if exp_ms <= time.time() * 1000.0:
                    return None
            except (TypeError, ValueError):
                pass
        return str(token)
    except Exception:
        return None


def load_deepseek_config() -> tuple[str | None, str, str]:
    """读取 (api_key, base_url, model)，顺序：

    1. ``OPENCODE_API_KEY``（OpenCode Go API key，形如 ``oc_sk_...``）；
    2. ``OPENCODE_USE_CLI=1`` 时读取本机 OpenCode CLI 已登录的 Go OAuth
       token（无需单独创建 API key）；
    3. 环境变量 ``DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL``；
    4. ``~/.bashrc`` 里的 ``export DEEPSEEK_* / OPENCODE_*``；
    5. ``~/.pi/agent/models.json`` 的 ``providers.deepseek``（旧配置，兜底）。
    """
    rc = load_bashrc_env()
    env_ds_key = os.environ.get("DEEPSEEK_API_KEY")
    env_oc_key = os.environ.get("OPENCODE_API_KEY")
    rc_ds_key = rc.get("DEEPSEEK_API_KEY")
    rc_oc_key = rc.get("OPENCODE_API_KEY")
    use_cli = _truthy_env(
        os.environ.get("OPENCODE_USE_CLI") or rc.get("OPENCODE_USE_CLI")
    )
    cli_token = load_opencode_cli_token() if use_cli else None

    provider = "deepseek"
    if env_oc_key:
        api_key = env_oc_key
        provider = "opencode"
    elif cli_token:
        api_key = cli_token
        provider = "opencode"
    elif env_ds_key:
        api_key = env_ds_key
    elif rc_oc_key:
        api_key = rc_oc_key
        provider = "opencode"
    else:
        api_key = rc_ds_key

    if provider == "opencode":
        base_url = (
            os.environ.get("OPENCODE_BASE_URL")
            or rc.get("OPENCODE_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or "https://opencode.ai/inference/go/openai/v1"
        )
        model = (
            os.environ.get("OPENCODE_MODEL")
            or rc.get("OPENCODE_MODEL")
            or os.environ.get("DEEPSEEK_MODEL")
            or "deepseek-v4.1-flash"
        )
    else:
        base_url = (
            os.environ.get("DEEPSEEK_BASE_URL")
            or rc.get("DEEPSEEK_BASE_URL")
            or os.environ.get("OPENCODE_BASE_URL")
            or rc.get("OPENCODE_BASE_URL")
            or ""
        )
        model = (
            os.environ.get("DEEPSEEK_MODEL")
            or rc.get("DEEPSEEK_MODEL")
            or os.environ.get("OPENCODE_MODEL")
            or rc.get("OPENCODE_MODEL")
            or ""
        )

    if not (api_key and base_url and model):
        p = Path(os.path.expanduser("~/.pi/agent/models.json"))
        if p.exists():
            try:
                cfg = json.loads(p.read_text())["providers"]["deepseek"]
                api_key = api_key or cfg.get("apiKey")
                base_url = base_url or cfg.get("baseUrl", "")
                if not model:
                    models = cfg.get("models") or []
                    model = (
                        models[0].get("id", DEFAULT_MODEL)
                        if models
                        else DEFAULT_MODEL
                    )
            except Exception:
                pass
    return api_key, base_url or DEFAULT_BASE_URL, model or DEFAULT_MODEL

def parse_json_content(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise PlanError("模型输出不是合法 JSON")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise PlanError(f"模型输出不是合法 JSON: {e}") from e
    if not isinstance(data, dict):
        raise PlanError("模型输出必须是 JSON 对象")
    return data


class DeepSeekClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 60.0,
    ):
        k, b, m = load_deepseek_config()
        self.api_key = api_key or k
        self.base_url = (base_url or b).rstrip("/")
        self.model = model or m
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self.timeout = timeout
        self._resp_lock = threading.Lock()
        self._active_resp = None
        self._session_id = (
            os.environ.get("DEEPSEEK_SESSION_ID")
            or os.environ.get("OPENCODE_SESSION_ID")
            or f"ses_airobot_{uuid.uuid4().hex[:16]}"
        )
        self._user_agent = os.environ.get(
            "DEEPSEEK_USER_AGENT", "AI_Robot/0.1 (embodied-eval)"
        )
        if not self.api_key:
            raise DeepSeekError(
                "未找到 DeepSeek apiKey（在 ~/.bashrc 里 export DEEPSEEK_API_KEY=sk-... "
                "或直接设置环境变量 DEEPSEEK_API_KEY）"
            )

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": self._user_agent,
            # OpenCode Go 用稳定 session 做路由/提示缓存；普通 DeepSeek 也忽略未知头。
            "x-opencode-session": self._session_id,
        }

    def chat_json(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 4000,
        temperature: float = 0.0,
    ) -> LLMResult:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise DeepSeekError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise DeepSeekError(f"请求失败: {type(e).__name__}: {e}") from e
        latency = time.perf_counter() - t0

        msg = (data.get("choices") or [{}])[0].get("message", {})
        content = (msg.get("content") or "").strip()
        usage = data.get("usage")
        if not content:
            detail = f"max_tokens={max_tokens}"
            if usage:
                detail += (
                    f", completion_tokens={usage.get('completion_tokens')},"
                    f" usage={usage}"
                )
            raise EmptyContentError(
                f"模型返回空内容（reasoning 用尽? {detail}）",
                reasoning=msg.get("reasoning_content"),
            )
        return LLMResult(
            content=content,
            latency=latency,
            reasoning=msg.get("reasoning_content"),
            usage=usage,
        )

    # ---- 流式请求（SSE） ------------------------------------------
    def chat_text(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 500,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> LLMResult:
        """普通对话回复（用于 L3 交互问答/意图分类）。

        json_mode=True 时要求模型返回 JSON 对象。
        """
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise DeepSeekError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise DeepSeekError(f"请求失败: {type(e).__name__}: {e}") from e
        latency = time.perf_counter() - t0
        msg = (data.get("choices") or [{}])[0].get("message", {})
        content = (msg.get("content") or "").strip()
        if not content:
            raise EmptyContentError(
                "模型返回空对话内容",
                reasoning=msg.get("reasoning_content"),
            )
        return LLMResult(
            content=content,
            latency=latency,
            reasoning=msg.get("reasoning_content"),
            usage=data.get("usage"),
        )

    def _open_stream(self, body: dict):
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise DeepSeekError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise DeepSeekError(
                f"请求失败: {type(e).__name__}: {e}"
            ) from e

    def cancel_active_stream(self) -> None:
        """尝试立即关闭进行中的流式响应（被新指令抢占时调用）。"""
        with self._resp_lock:
            resp = self._active_resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def chat_json_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 4000,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
        on_content=None,
    ) -> LLMResult:
        """流式请求 chat/completions：边收 SSE 边回调 on_content(累计文本)。"""

        def check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise PlanningCancelled("规划已取消")

        check_cancel()
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort

        t0 = time.perf_counter()
        resp = None
        try:
            try:
                resp = self._open_stream(body)
            except DeepSeekError as e:
                s = str(e)
                # 兼容不支持 stream_options 的端点
                if (
                    (s.startswith("HTTP 400") or s.startswith("HTTP 422"))
                    and "stream_options" in body
                ):
                    body.pop("stream_options", None)
                    resp = self._open_stream(body)
                else:
                    raise
            with self._resp_lock:
                self._active_resp = resp

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            usage = None
            try:
                for raw in resp:
                    check_cancel()
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        evt = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("usage"):
                        usage = evt["usage"]
                    for ch in evt.get("choices") or []:
                        delta = ch.get("delta") or {}
                        rc = delta.get("reasoning_content")
                        if rc:
                            reasoning_parts.append(rc)
                        piece = delta.get("content")
                        if piece:
                            content_parts.append(piece)
                            if on_content is not None:
                                on_content("".join(content_parts))
            except (PlanError, DeepSeekError):
                raise
            except Exception as e:
                if cancel_event is not None and cancel_event.is_set():
                    raise PlanningCancelled("规划已取消") from e
                raise DeepSeekError(
                    f"流式读取失败: {type(e).__name__}: {e}"
                ) from e
        finally:
            if resp is not None:
                with self._resp_lock:
                    if self._active_resp is resp:
                        self._active_resp = None
                try:
                    resp.close()
                except Exception:
                    pass

        latency = time.perf_counter() - t0
        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts) or None
        if not content:
            detail = f"max_tokens={max_tokens}"
            if usage:
                detail += (
                    f", completion_tokens={usage.get('completion_tokens')},"
                    f" usage={usage}"
                )
            raise EmptyContentError(
                f"模型返回空内容（reasoning 用尽? {detail}）",
                reasoning=reasoning,
            )
        return LLMResult(
            content=content,
            latency=latency,
            reasoning=reasoning,
            usage=usage,
        )


class DeepSeekPlanner:
    """把观测 + 指令 + 历史上下文变成经过安全校验的 Plan。"""

    def __init__(
        self,
        client: DeepSeekClient | None = None,
        *,
        max_tokens: int = 4000,
        max_attempts: int = 3,
        spec: SceneSpec | None = None,
        system: str | None = None,
    ):
        self.client = client or DeepSeekClient()
        self.max_tokens = int(max_tokens)
        self.max_attempts = max(1, int(max_attempts))
        # 校验用场景规格（缺省 = 原 M2 场景）；
        # 系统提示（缺省 = 原 M2 SYSTEM_PROMPT，逐字不变）。
        self.spec = spec or DEFAULT_SPEC
        self.system = system

    def cancel_active(self) -> None:
        if hasattr(self.client, "cancel_active_stream"):
            self.client.cancel_active_stream()

    @staticmethod
    def _build_messages(
        instruction: str,
        obs: dict,
        image_jpeg: bytes | None,
        context: str | None,
        image_frames: list[tuple[float, bytes]] | None = None,
        system: str | None = None,
    ) -> list[dict]:
        parts = [f"用户指令: {instruction}"]
        if context:
            parts.append(context)
        parts.append(
            f"当前观测 (JSON):\n{json.dumps(obs, ensure_ascii=False)}"
        )
        frames: list[tuple[float, bytes]] = []
        if image_frames:
            frames = sorted(
                ((float(t), jpeg) for t, jpeg in image_frames if jpeg),
                key=lambda x: x[0],
            )
        elif image_jpeg is not None:
            frames = [(float(obs.get("time", 0.0)), image_jpeg)]
        if frames:
            ts = ", ".join(f"{t:.2f}s" for t, _ in frames)
            parts.append(
                f"视觉观测帧序列（按时间旧→新，共 {len(frames)} 帧）: {ts}"
            )
        parts.append("请输出本轮动作分块 (chunk) 的 JSON。")
        user_text = "\n\n".join(parts)

        messages: list[dict] = [
            {"role": "system", "content": system or SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        if frames:
            content: list[dict] = [{"type": "text", "text": user_text}]
            for t, jpeg in frames:
                b64 = base64.b64encode(jpeg).decode("ascii")
                content.append(
                    {"type": "text", "text": f"视觉帧 t={t:.2f}s:"}
                )
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}"
                        },
                    }
                )
            messages[1] = {"role": "user", "content": content}
        return messages

    def plan(
        self,
        instruction: str,
        obs: dict,
        *,
        image_jpeg: bytes | None = None,
        context: str | None = None,
        image_frames: list[tuple[float, bytes]] | None = None,
    ) -> Plan:
        """阻塞式规划：返回完整 Plan（内部复用流式解析）。"""
        plan = Plan(instruction=instruction)
        plan.init_stream()
        self.plan_into(
            plan,
            instruction,
            obs,
            image_jpeg=image_jpeg,
            context=context,
            image_frames=image_frames,
        )
        return plan

    def plan_into(
        self,
        plan: Plan,
        instruction: str,
        obs: dict,
        *,
        image_jpeg: bytes | None = None,
        context: str | None = None,
        image_frames: list[tuple[float, bytes]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Plan:
        """流式规划：边接收边把合法 op push 进 plan（执行器可立即消费）。"""
        if not plan.streaming or plan._op_queue is None:
            plan.init_stream()
        messages = self._build_messages(
            instruction,
            obs,
            image_jpeg,
            context,
            image_frames,
            system=self.system,
        )
        last_err: Exception | None = None
        t_total = time.perf_counter()
        tokens = self.max_tokens
        try:
            for attempt in range(self.max_attempts):
                extractor = ChunkOpExtractor()

                def on_piece(content_so_far: str, _ex=extractor) -> None:
                    for raw_op in _ex.feed(content_so_far):
                        idx = len(plan.ops)
                        if idx >= 20:
                            raise PlanError(
                                f"chunk 过长 ({idx + 1} > 20)"
                            )
                        plan.push_op(
                            validate_op(raw_op, idx, spec=self.spec)
                        )

                try:
                    res = self.client.chat_json_stream(
                        messages,
                        max_tokens=tokens,
                        cancel_event=cancel_event,
                        on_content=on_piece,
                    )
                except EmptyContentError as e:
                    last_err = e
                    if plan.ops:
                        raise
                    if tokens < 8192:
                        # reasoning 吃光 token：先翻倍预算
                        tokens = 8192
                        continue
                    if attempt + 1 < self.max_attempts:
                        # 已达上限：提醒模型停止过度思考再试一次
                        messages = messages + [
                            {
                                "role": "user",
                                "content": (
                                    "请停止过度思考，直接输出简短的 JSON "
                                    "动作分块；只使用已有 op，无法精确完成的"
                                    "子目标用现有 op 近似，不要继续推演物理细节。"
                                ),
                            }
                        ]
                        continue
                    continue
                except PlanError as e:
                    # 增量校验失败（尚未产生可执行 op 时允许重试）
                    last_err = e
                    if plan.ops:
                        raise
                    if attempt + 1 < self.max_attempts:
                        messages = messages + [
                            {
                                "role": "user",
                                "content": (
                                    f"上一次输出未通过校验: {e}。"
                                    "请严格按 schema 只输出合法 JSON 对象。"
                                ),
                            }
                        ]
                        continue
                    raise

                try:
                    data = parse_json_content(res.content)
                    full = validate_plan(
                        data, instruction, spec=self.spec
                    )
                    if plan.ops:
                        if list(plan.ops) != list(full.ops):
                            raise PlanError(
                                "流式 op 解析与完整校验结果不一致"
                            )
                    else:
                        plan.ops = list(full.ops)
                except (PlanError, json.JSONDecodeError) as e:
                    last_err = e
                    if plan.ops:
                        raise
                    if attempt + 1 < self.max_attempts:
                        messages = messages + [
                            {"role": "assistant", "content": res.content},
                            {
                                "role": "user",
                                "content": (
                                    f"上面的输出无效: {e}。"
                                    "请严格按 schema 只输出合法 JSON 对象。"
                                ),
                            },
                        ]
                        continue
                    raise

                plan.plan = full.plan
                plan.status = full.status
                plan.raw = full.raw
                plan.latency = time.perf_counter() - t_total
                plan.reasoning = res.reasoning
                plan.usage = res.usage
                plan.source = "llm"
                plan.finish_stream()
                return plan
            if isinstance(last_err, DeepSeekError):
                raise last_err
            raise PlanError(f"规划失败: {last_err}")
        except BaseException as e:
            if not plan.done_event.is_set():
                plan.finish_stream(error=e)
            raise
