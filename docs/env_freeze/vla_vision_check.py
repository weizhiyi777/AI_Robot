"""用 DeepSeek 视觉分析 spatial task0 的失败帧."""
import base64
import sys
from pathlib import Path

sys.path.insert(0, "/Users/weizhiyi/Code/AI_Robot/src")
from ai_robot.planner.deepseek import DeepSeekClient

client = DeepSeekClient()


def img_msg(path: str) -> dict:
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


# t=010（开局）与 t=080（死锁后）的 agentview + wrist
user_content = [
    {
        "type": "text",
        "text": (
            "图1=开局第10步的俯视相机(agentview)，图2=同刻手腕相机，"
            "图3=第80步俯视，图4=第80步手腕。"
            "请回答：1) 每张图里能看到什么物体、黑碗在画面什么方位；"
            "2) 手腕相机的画面是否正常（有没有黑屏/花屏/全白）；"
            "3) 机器人第80步停的位置离黑碗有多远、朝向对不对；"
            "4) 你判断机器人为什么停下来不动了。"
        ),
    },
    img_msg("/tmp/spatial_t010_agent.png"),
    img_msg("/tmp/spatial_t010_wrist.png"),
    img_msg("/tmp/spatial_t080_agent.png"),
    img_msg("/tmp/spatial_t080_wrist.png"),
]

msgs = [
    {
        "role": "system",
        "content": (
            "你是机器人操作分析专家。这是 LIBERO 仿真里一个抓取任务的相机画面。"
            "任务指令：Pick the akita black bowl between the plate and the ramekin and place it on the plate."
            "已知场景真值：黑碗在工作空间 y=+0.20（远处），白色盘子在 y=+0.20 偏 x+，"
            "机器人夹爪当前停在 y=-0.05（近处空地）且压在桌面上、张开着。"
        ),
    },
    {"role": "user", "content": user_content},
]

result = client.chat_text(msgs, max_tokens=1200, temperature=0.2)
print(result.content)
print("usage:", result.usage)
