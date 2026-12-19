"""L3 轻量交互意图识别（规则快速路径 + 必要时交给 LLM 对话）。

当前区分：
- resume：继续 / 接着做 / 重试（恢复失败或暂停的任务）
- control：停止 / 急停
- status：现在到哪了 / 进度 / 为什么停了（查看任务状态）
- help：你能做什么 / 帮助
- chat：关于当前状态/历史/画面的提问或追问（不触发动作，交给 Agent 回答）
- command：明确的动作指令，交给 L2 规划

规则只做低延迟路由；真正的状态问答由 PlannerAgent 结合真实观测和对话历史生成。
"""

from __future__ import annotations

import json
import re

_RESUME_RE = re.compile(
    r"^(请|麻烦)?\s*"
    r"(继续|继续执行|继续做|接着|接着做|接着来|重试|再试|再试一次|"
    r"重试一下|continue|resume|retry|go\s+on)"
    r"[\s。.!！?？,，]*$",
    re.IGNORECASE,
)

_CONTROL_RE = re.compile(
    r"^(请|先|快|赶紧)?\s*"
    r"(停止|停下|停一下|停手|停|暂停|急停|取消当前任务|取消|终止|"
    r"别动了|别动|不要动了|不用做了|别做了|不做了|stop|abort|pause)"
    r"(吧|啊|呀|嘛|了|一下)?[\s。.!！]*$",
    re.IGNORECASE,
)

_STATUS_RE = re.compile(
    r"(现在到哪|到哪了|进度|当前状态|什么状态|状态如何|在做什么|"
    r"在干嘛|为什么停|怎么停|完成了吗|做到哪|卡住了|怎么回事|"
    r"\bstatus\b|\bprogress\b|what.*doing)",
    re.IGNORECASE,
)

_HELP_RE = re.compile(
    r"(你能做什么|能做什么|你会什么|帮助|怎么用|使用说明|"
    r"\bhelp\b|what can you do)",
    re.IGNORECASE,
)

# 明确的动作词：出现时优先认为是任务指令（包括“你能把方块放进箱子吗？”）
_ACTION_RE = re.compile(
    r"(把|抓起|拿起|举起|举起|夹起|夹住|松开|放下|放到|放进|放回|"
    r"抓取|移动|移到|推到|旋转|翻转|回原点|回到原点|开始|执行|"
    r"放到|别让它掉|别掉)"
)

# 对已完成动作的质疑/事实核对（即使包含“放到/拿起”等词也属于对话）
_FACT_CHECK_RE = re.compile(
    r"(并没有|没有把|没有放|没有拿|没把|没放|还没|不是.*(放|拿|抓|举|移)|怎么还|为什么还|难道|确定.*[吗吧]|对吗)"
)

# 提问/追问线索（配合“无动作词”判定为 chat）
_QUESTION_RE = re.compile(
    r"([?？]|吗|呢|吧|什么|怎么|为什么|哪|谁|是否|是不是|有没有|"
    r"看看|发现|确定|真的|现在|刚才|任务|状态|掉了|掉下去|"
    r"在干嘛|在做什么|怎么了|然后呢|现在呢|"
    r"\b(what|why|how|where|which|did|does|is|are|can you see)\b)",
    re.IGNORECASE,
)


INTENTS = ("command", "control", "resume", "status", "help", "chat")

INTENT_SYSTEM_PROMPT = """你是 AI 机器人控制台的意图分类器。请阅读用户消息，判断它属于哪一类，并只输出一个 JSON 对象：{"intent":"..."}，不要输出解释。

可选 intent：
- command：要求机器人执行或改变物理动作/任务（抓取、放置、移动、举起、旋转、回原点等），即使语气是请求或疑问句（如“你能把方块放进箱子吗？”）；用户输入可能重复粘贴或包含口语噪声，只要核心要求是动作就归为 command。
- control：明确要求立即停止、取消、暂停当前动作（如“停”“停止”“停下”“别动了”“暂停”“不做了”）。
- resume：明确要求继续、接着做、重试之前未完成的任务（如“继续”“请继续”“再试一次”）。
- status：询问当前任务进度、状态、机器人/方块位置、为什么停了（如“现在到哪了”“进度如何”“方块在哪”）。
- help：询问机器人能做什么、怎么使用（如“你能做什么”“帮助”）。
- chat：对已完成动作的质疑、事实核对、纠错、闲聊、追问，不要求执行新动作（如“你并没有放到桌角吧”“确定方块的放进去了吗”“刚才为什么掉了”）。

注意：
- 含明确动作目标（把/抓/放/移动到某处）优先 command；对已经发生动作的质疑/确认优先 chat。
- 单字或很短的口语也要按语义判断，例如“停”是 control，“继续”是 resume。
- 只输出 JSON，intent 必须是 command/control/resume/status/help/chat 之一。"""


def parse_intent_output(raw: str) -> str | None:
    """从模型输出中解析 intent；无法解析时返回 None。"""
    s = str(raw or "").strip()
    if not s:
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            v = str(obj.get("intent", "")).strip().lower()
            if v in INTENTS:
                return v
    except (TypeError, ValueError):
        pass
    m = re.search(
        r'"intent"\s*:\s*"(command|control|resume|status|help|chat)"',
        s,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).lower()
    # 模型偶尔只回复分类词
    low = s.strip(" .。{}[]\"'\n\t").lower()
    if low in INTENTS:
        return low
    return None


def normalize(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def classify_intent(text: str) -> str:
    """规则兜底：当大模型不可用/输出无法解析时使用。"""
    """返回 resume / control / status / help / chat / command。"""
    t = normalize(text)
    if not t:
        return "command"
    if _RESUME_RE.match(t):
        return "resume"
    if _CONTROL_RE.match(t):
        return "control"
    if _HELP_RE.search(t):
        return "help"
    if _STATUS_RE.search(t) and len(t) <= 40:
        return "status"
    # 对已完成动作的质问/纠正（如“你并没有放到桌角吧”）优先当作对话
    if _FACT_CHECK_RE.search(t):
        return "chat"
    # 有明显动作词 -> 指令（“你能把方块放进箱子吗？”属于指令）
    if _ACTION_RE.search(t):
        return "command"
    # 没有动作词且有提问/状态线索 -> 交给 Agent 结合真实状态回答
    if _QUESTION_RE.search(t):
        return "chat"
    return "command"
