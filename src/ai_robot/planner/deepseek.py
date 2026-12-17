"""DeepSeek 决策层（OpenAI 兼容 API，支持可选图像输入、多轮闭环规划）。"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .schema import Plan, PlanError, validate_plan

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
- objects.red_block.pos: 红色方块（边长 4cm）中心坐标
- objects.blue_bin.center / rim_z / inner_half: 蓝色开口箱中心、箱沿高度、内部半宽
- table_z: 桌面高度（0.22）

## 可用 op（chunk 内按顺序执行）
- {"op":"pick"} 自动走到红方块当前位置（桌面或箱内均可）、夹起并抬升 10cm
- {"op":"place"} 把当前夹持的方块放进蓝箱子
- {"op":"pick_and_place"} 自动完成抓取红方块并放入蓝箱子
- {"op":"home"} 回到初始位姿并张开夹爪
- {"op":"flip"} 抓起方块（若未夹持）并抬到搬运高度，原地平滑旋转 180° 完成"翻面/转向"；完成后仍夹持方块，可接 move_to 放下；自带抓取，不要先 pick 再 flip
- {"op":"move_to","pos":[x,y,z],"quat":"top_down"或"keep","gripper":0..1}
    quat 可省略（默认 top_down，夹爪竖直向下）；"keep"=保持当前朝向；gripper 省略=保持当前开合
- {"op":"set_gripper","open":0..1}
- {"op":"wait","seconds":0.1..3}

## 多轮闭环规划（重要）
- 任务可能很长（如多次搬运/巡检多个位置）。每次只输出接下来的一小段动作，chunk 建议 ≤ 8 个 op（硬上限 20）
- status 表示本轮 chunk 执行完后整个任务是否完成：
  - "in_progress"：还需继续，系统执行完本轮后会带上新观测和历史让你规划下一轮
  - "done"：本轮动作执行完，整个任务就全部完成
- 本轮 chunk 会被完整执行；若任务已全部完成或无需动作，输出 status="done" 且 chunk=[]
- 如果本轮 chunk 已经能完成用户指令的全部剩余目标，必须把 status 设为 "done"，不要为“确认”多留一轮空 chunk
- 用历史记录跟踪已完成进度，不要重复已完成的目标；需要重抓时用 pick（会自动找方块当前位置）
- 在桌面/箱子外放置：先 move_to 到目标上方（z≥0.40），再下降到释放高度（桌面释放约 z≈table_z+0.035，箱子释放约 z≈0.31），set_gripper open=1.0，wait 0.3，再抬起
- 围绕箱子外侧桌面放置（如前后左右）：方块中心距 blue_bin.center 建议约 0.13m（例如前方 (bin_x, bin_y-0.13)、后方 (bin_x, bin_y+0.13)、左侧 (bin_x-0.135, bin_y)、右侧 (bin_x+0.135, bin_y)）；太近会导致张开的夹爪碰箱壁，后方过远会超出臂展
- 松开夹爪后若要再次移动方块，必须重新抓取（pick 或 move_to 下降 + set_gripper open=0.0 + 抬起）
- 遇到"翻面/翻转/转个面"用 flip 完成（无标记对称立方体以原地旋转 180° 近似）；flip 后若要保持旋转后的朝向，后续 move_to 用 quat="keep"
- 思考保持简洁，直接给出可执行计划；若某子目标现有 op 无法精确完成（如抛掷），用现有 op 做合理近似并在 plan 中说明，不要反复推演物理细节
- 放回"起点"等位置时参考上下文中给出的任务开始时红方块位置

## 约束
- 只输出 JSON 对象：{"plan":"简短计划","status":"in_progress"或"done","chunk":[op, ...]}
- 工作空间: x∈[0.28,0.82], y∈[-0.42,0.42], z∈[0.23,0.72]
- 抓取方块时 tcp 下到方块中心高度 z≈red_block.pos[2]；下降前确保夹爪张开
- 搬运时保持 z≥0.40，避免碰到箱沿 rim_z≈0.27
- 简单抓放优先用 pick / place / pick_and_place；自定义位置用 move_to/set_gripper 组合
- 只使用观测中存在的物体；不要编造传感器数据
"""


class DeepSeekError(RuntimeError):
    pass


class EmptyContentError(DeepSeekError):
    """模型 content 为空（通常是 reasoning 用尽了 max_tokens）。"""

    def __init__(self, message: str, reasoning: str | None = None):
        super().__init__(message)
        self.reasoning = reasoning


@dataclass
class LLMResult:
    content: str
    latency: float
    reasoning: str | None = None
    usage: dict | None = None


def load_deepseek_config() -> tuple[str | None, str, str]:
    """按 环境变量 -> ~/.pi/agent/models.json 读取 (api_key, base_url, model)。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "")
    model = os.environ.get("DEEPSEEK_MODEL", "")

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
        if not self.api_key:
            raise DeepSeekError(
                "未找到 DeepSeek apiKey（设置 DEEPSEEK_API_KEY 或配置 ~/.pi/agent/models.json）"
            )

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
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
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


class DeepSeekPlanner:
    """把观测 + 指令 + 历史上下文变成经过安全校验的 Plan。"""

    def __init__(
        self,
        client: DeepSeekClient | None = None,
        *,
        max_tokens: int = 4000,
        max_attempts: int = 3,
    ):
        self.client = client or DeepSeekClient()
        self.max_tokens = int(max_tokens)
        self.max_attempts = max(1, int(max_attempts))

    def plan(
        self,
        instruction: str,
        obs: dict,
        *,
        image_jpeg: bytes | None = None,
        context: str | None = None,
    ) -> Plan:
        parts = [f"用户指令: {instruction}"]
        if context:
            parts.append(context)
        parts.append(
            f"当前观测 (JSON):\n{json.dumps(obs, ensure_ascii=False)}"
        )
        parts.append("请输出本轮动作分块 (chunk) 的 JSON。")
        user_text = "\n\n".join(parts)

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        if image_jpeg is not None:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            messages[1] = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}"
                        },
                    },
                ],
            }

        last_err: Exception | None = None
        t_total = time.perf_counter()
        tokens = self.max_tokens
        for attempt in range(self.max_attempts):
            try:
                res = self.client.chat_json(
                    messages, max_tokens=tokens
                )
            except EmptyContentError as e:
                last_err = e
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
            try:
                data = parse_json_content(res.content)
                plan = validate_plan(data, instruction)
                plan.latency = time.perf_counter() - t_total
                plan.reasoning = res.reasoning
                plan.usage = res.usage
                plan.source = "llm"
                return plan
            except (PlanError, json.JSONDecodeError) as e:
                last_err = e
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
        if isinstance(last_err, DeepSeekError):
            raise last_err
        raise PlanError(f"规划失败: {last_err}")
