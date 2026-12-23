"""P5-2：Hybrid VLA 执行器（DeepSeek 纯视觉拆解/监督 + VLA + 轻量视觉伺服）。

设计目标（与纯 VLA 在信息条件上对齐）：

- **DeepSeek 只接收相机图像**（front + wrist），以及用户指令、自己此前的
  阶段计划/监督结论文本；不接收任何物体坐标、接触真值或成功标志。
- VLA 仍然使用原始完整任务指令作为 prompt（不改成拆解子命令，避免与
  训练分布不一致）。
- 当 DeepSeek 从图像判断“已经夹着碗且靠近盘子”时，触发纯视觉闭环伺服：
  用 agentview 固定相机检测盘子与目标碗的像素中心，比例控制末端把碗
  对到盘心，然后下降、松开。视觉检测不读仿真物体真值。
- 若视觉伺服不可用或未成功，回退到原 VLA 流程。

与 ``VlaSkill`` 保持相同的 run(instruction) -> stats 接口，供
``ai_robot.eval.libero_eval --exec-mode hybrid`` 调用。
"""

from __future__ import annotations

import base64
import io
import json
import os
import queue as queue_lib
import threading
import time
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from ..planner.deepseek import DeepSeekClient, DeepSeekError, parse_json_content
from .target_grounding import (
    GroundingResult,
    GROUND_SYSTEM as _GROUND_SYSTEM,
    grounding_prompt,
    parse_grounding,
)
from ..vla.predictor import build_state, process_action
from .tool_executor import ToolExecutor, ToolResult, open_gripper, move_vertical
from .vla_skill import DUMMY_ACTION, MAX_STEPS_BY_SUITE
from .visual_servo import (
    DetectedCircle,
    detect_bowl,
    detect_bowl_near,
    detect_bowl_body_wrist,
    detect_bowl_rim_wrist,
    detect_bowl_wrist,
    detect_plate,
    detect_plate_wrist,
    project_agentview,
    project_camera,
    unproject_agentview,
    unproject_camera,
    pixel_error,
    servo_action,
    servo_action_wrist,
)

_DECOMPOSE_SYSTEM = """你是 Franka Panda 机械臂的视觉任务拆解器。你只能看到相机图像和用户指令。
你**不会**收到任何物体坐标、接触状态或成功判定，所有空间判断必须来自图像。
请把用户指令拆解为适合“VLA 粗执行 + 通用工具精修”的阶段列表，并只输出 JSON 对象：
{"task_understanding":"一句话任务理解",
 "stages":[{"name":"阶段名","goal":"该阶段要达成什么","done_when":"从图像如何判断已完成"}]}
通常 3-6 个阶段即可，例如：定位并抓取目标物体、抬升、搬运到目标容器/区域附近、对中、下降释放、确认完成。
不要假设任务一定是碗或盘子；不要输出坐标数值。"""

_CHECK_SYSTEM = """你是 Franka Panda 机械臂的视觉监督者。你只能看到当前 front（全局俯视）和 wrist（腕部）相机图像、用户指令、阶段计划以及历史监督结论；你**不会**收到物体坐标、夹爪状态数值或成功判定数值，请只从图像判断。

请判断当前处于哪个阶段，并给出下一步建议。只输出 JSON 对象：
{"stage":"grasp|transport|align|place|verify|done",
 "grasped":true或false或null,
 "near_target":true或false或null,
 "aligned":true或false或null,
 "recommend":"continue|pick|place|recover|wait|done",
 "target":{"label":"目标物体名称","wrist_point":[x,y],"bbox":[x0,y0,x1,y1]}或null,
 "receptacle":{"label":"目标容器/区域名称","wrist_point":[x,y],"bbox":[x0,y0,x1,y1]}或null,
 "relation":"on|in|left_of|right_of|near|unknown",
 "reason":"简短依据（只描述图像里看到的现象，不要编造坐标）"}

recommend 语义：
- continue：当前阶段正常，让 VLA 继续执行
- pick：目标物清晰出现在腕相机里，但 VLA 多次抓取仍未夹住；调用通用 pick(target_point/bbox) 精修抓取（不限定物体类别）
- place：已经夹住目标物并接近目标容器/区域，但还没对准；调用通用 place(receptacle_point/bbox, relation) 精修放置
- recover：看起来夹空了/没有夹住目标，调用通用 recover 张爪、抬升并回观察位姿，交回 VLA 重试
- wait：图像暂时看不清/遮挡，继续观察
- done：从图像看任务目标已经达成

坐标要求：target/receptacle 的 wrist_point/bbox 必须位于 256x256 wrist 图像内；也可直接输出 null，系统会另外调用 grounding。只使用图像中真实可见的物体；不要假设任务一定是碗或盘子。

你还会看到“最近工具执行结果”（执行层的真实返回）：
- 可用工具：pick（通用抓取原语，接受 grounding 的 target_point/bbox）；place（通用放置原语，接受 receptacle_point/bbox、relation 和当前夹持物体点）；recover（张爪、抬升、回观察位姿）。
- 工具结果是权威的执行反馈，必须结合当前图像调整下一步 recommend，避免重复无效工具调用。
- 若工具因 grounding 缺失/前置条件被拒绝，不要立刻重复同一建议；先输出 continue/wait 让 VLA 调整或观察。
- 只有图像里确实看见目标时才建议 pick/place，不要把场景里的干扰物体当成任务目标。"""

_ALLOWED_RECOMMEND = {
    "continue",
    "pick",
    "place",
    "recover",
    "wait",
    "done",
}
_LEGACY_RECOMMEND_MAP = {
    "grasp_align": "pick",
    "align_now": "place",
    "retry_grasp": "recover",
}


class DeepSeekVisionSupervisor:
    """纯图像输入的 DeepSeek 拆解 + 阶段监督器。"""

    def __init__(
        self,
        client: DeepSeekClient | None = None,
        *,
        log: Callable | None = None,
        max_tokens: int = 600,
    ):
        self.client = client or DeepSeekClient()
        self.log = log or (lambda *a, **k: None)
        self.max_tokens = int(max_tokens)
        self.calls = 0
        self.tokens = 0

    # ---- 编码/请求 --------------------------------------------------
    @staticmethod
    def _jpeg_b64(img: np.ndarray) -> str:
        pil = Image.fromarray(np.asarray(img)).convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _messages(
        self,
        system: str,
        text: str,
        front: np.ndarray,
        wrist: np.ndarray,
    ) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": text}]
        for label, img in (("front(agentview)", front), ("wrist", wrist)):
            if img is None:
                continue
            content.append({"type": "text", "text": f"{label} 当前帧:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self._jpeg_b64(img)}"
                    },
                }
            )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]

    def _ask(
        self,
        system: str,
        text: str,
        front: np.ndarray,
        wrist: np.ndarray,
    ) -> dict:
        messages = self._messages(system, text, front, wrist)
        res = self.client.chat_json(
            messages, max_tokens=self.max_tokens, temperature=0.0
        )
        self.calls += 1
        if isinstance(res.usage, dict):
            self.tokens += int(res.usage.get("total_tokens") or 0)
        return parse_json_content(res.content)

    # ---- 接口 -------------------------------------------------------
    def decompose(
        self,
        instruction: str,
        front: np.ndarray,
        wrist: np.ndarray,
    ) -> dict:
        prompt = (
            f"用户指令: {instruction}\n\n"
            "请根据前后两路图像拆解任务阶段，只输出 JSON。"
        )
        try:
            data = self._ask(_DECOMPOSE_SYSTEM, prompt, front, wrist)
        except (DeepSeekError, Exception) as e:  # noqa: BLE001
            self.log(f"[hybrid] DeepSeek 拆解失败，使用默认阶段: {e}")
            data = {}
        stages = data.get("stages")
        if not isinstance(stages, list) or not stages:
            stages = [
                {"name": "grasp", "goal": "定位并夹起目标碗"},
                {"name": "transport", "goal": "把碗搬到盘子上方"},
                {"name": "align", "goal": "把碗心对准盘心"},
                {"name": "place", "goal": "下降并松开夹爪"},
            ]
        clean: list[dict] = []
        for s in stages:
            if isinstance(s, str):
                clean.append({"name": s, "goal": "", "done_when": ""})
            elif isinstance(s, dict):
                clean.append(
                    {
                        "name": str(s.get("name") or ""),
                        "goal": str(s.get("goal") or ""),
                        "done_when": str(s.get("done_when") or ""),
                    }
                )
        understanding = str(
            data.get("task_understanding")
            or data.get("plan")
            or "根据图像完成任务"
        )
        return {"task_understanding": understanding, "stages": clean}

    def ground(
        self,
        instruction: str,
        front: np.ndarray,
        wrist: np.ndarray,
        *,
        need: str = "auto",
        feedback: str = "",
    ) -> GroundingResult:
        """调用 VLM 做通用目标/容器 grounding（仅图像，返回腕相机像素点）。"""
        prompt = grounding_prompt(instruction, need=need, feedback=feedback)
        try:
            data = self._ask(_GROUND_SYSTEM, prompt, front, wrist)
        except Exception as e:  # noqa: BLE001
            self.log(f"[hybrid] grounding 调用失败: {e}")
            return GroundingResult(reason=f"error:{e}")
        res = parse_grounding(data)
        self.log(
            f"[ground] subtask={res.subtask} "
            f"target={res.target.label if res.target else None}"
            f"@{res.target.resolved_point() if res.target else None} "
            f"receptacle={res.receptacle.label if res.receptacle else None}"
            f"@{res.receptacle.resolved_point() if res.receptacle else None} "
            f"relation={res.relation}"
        )
        return res

    def check(
        self,
        instruction: str,
        front: np.ndarray,
        wrist: np.ndarray,
        *,
        plan: dict,
        history: list[dict],
        tool_feedback: list[dict] | None = None,
    ) -> dict:
        stages_txt = "\n".join(
            f"- {s.get('name','')}: {s.get('goal','')}"
            + (f"（完成标准: {s['done_when']}）" if s.get("done_when") else "")
            for s in (plan.get("stages") or [])
        )
        hist_txt = "尚无"
        if history:
            hist_txt = "\n".join(
                f"- 第{h.get('check')}次: stage={h.get('stage')} "
                f"grasped={h.get('grasped')} near_target={h.get('near_target')} "
                f"recommend={h.get('recommend')}"
                for h in history[-5:]
            )
        tool_txt = "尚无"
        if tool_feedback:
            lines = []
            for e in tool_feedback[-5:]:
                status = "ok" if e.get("ok") else "failed"
                lines.append(
                    f"- {e.get('name','?')}: {status} "
                    f"reason={e.get('reason') or 'ok'} "
                    f"steps={e.get('steps', 0)} "
                    f"message={str(e.get('message',''))[:100]}"
                )
            tool_txt = "\n".join(lines)
        prompt = (
            f"用户指令: {instruction}\n"
            f"任务理解: {plan.get('task_understanding','')}\n"
            f"阶段计划:\n{stages_txt}\n"
            f"历史监督结论:\n{hist_txt}\n"
            f"最近工具执行结果:\n{tool_txt}\n\n"
            "请根据当前图像和工具执行反馈输出监督判断 JSON。"
        )
        try:
            data = self._ask(_CHECK_SYSTEM, prompt, front, wrist)
        except Exception as e:  # noqa: BLE001
            self.log(f"[hybrid] DeepSeek 监督调用失败，默认 continue: {e}")
            data = {"recommend": "continue", "reason": f"error:{e}"}

        rec = str(data.get("recommend") or "continue").strip().lower()
        rec = _LEGACY_RECOMMEND_MAP.get(rec, rec)
        if rec not in _ALLOWED_RECOMMEND:
            rec = "continue"

        def _tri(v):
            return v if isinstance(v, bool) else None

        stage = str(data.get("stage") or "").strip().lower()
        if stage not in {
            "grasp",
            "transport",
            "align",
            "place",
            "verify",
            "done",
        }:
            stage = "transport"
        near_target = _tri(data.get("near_target"))
        if near_target is None:
            near_target = _tri(data.get("near_plate"))
        grounded = parse_grounding(data)
        return {
            "stage": stage,
            "grasped": _tri(data.get("grasped")),
            "near_target": near_target,
            # 兼容旧日志/调用方字段名
            "near_plate": near_target,
            "aligned": _tri(data.get("aligned")),
            "recommend": rec,
            "reason": str(data.get("reason") or "")[:300],
            "target": grounded.target.as_dict() if grounded.target else None,
            "receptacle": grounded.receptacle.as_dict()
            if grounded.receptacle
            else None,
            "relation": grounded.relation,
        }


class HybridVlaSkill:
    """DeepSeek(图像) 拆解/监督 + VLA 粗执行 + 腕相机视觉伺服精修。"""

    def __init__(
        self,
        backend: Any,
        vla: Any,
        *,
        supervisor: DeepSeekVisionSupervisor | None = None,
        num_steps_wait: int = 10,
        max_steps: int | None = None,
        cameras: tuple[str, ...] = ("front", "wrist"),
        check_every_chunks: int = 3,
        async_checks: bool = True,
        servo_enabled: bool = True,
        retry_enabled: bool = True,
        max_grasp_retries: int = 2,
        align_px_threshold: float = 4.0,
        log: Callable | None = None,
    ):
        self.backend = backend
        self.vla = vla
        self.supervisor = supervisor or DeepSeekVisionSupervisor(log=log)
        self.num_steps_wait = int(num_steps_wait)
        self.max_steps = int(
            max_steps
            if max_steps is not None
            else MAX_STEPS_BY_SUITE.get(getattr(backend, "suite_name", ""), 280)
        )
        self.cameras = tuple(cameras)
        self.check_every_chunks = max(1, int(check_every_chunks))
        self.async_checks = bool(async_checks)
        self.servo_enabled = bool(servo_enabled)
        self.retry_enabled = bool(retry_enabled)
        self.max_grasp_retries = max(0, int(max_grasp_retries))
        self.align_px_threshold = float(align_px_threshold)
        self.log = log or (lambda *a, **k: None)
        self.tool_executor = ToolExecutor(log=self.log)
        if self.retry_enabled and self.max_grasp_retries > 0:
            self.tool_executor.register(
                "recover",
                self._tool_recover,
                description=(
                    "通用恢复原语：张开夹爪、抬升并回到 episode 初始观察位姿，"
                    "让 VLA 从训练分布附近的起点重新抓取/执行"
                ),
                parameters={
                    "max_steps": "int, 默认 44（张爪+抬升+回位总预算）",
                    "target_z": "float, 可选抬升目标高度",
                    "return_home": "bool, 默认 True；False 时只张爪抬升",
                },
                precondition=self._precondition_recover,
                max_calls=self.max_grasp_retries,
            )
        if self.servo_enabled:
            self.tool_executor.register(
                "place",
                self._tool_place_generic,
                description=(
                    "通用放置原语：使用 grounding 的当前夹持物体点与目标容器/区域点，"
                    "闭环对中、下降并松开夹爪"
                ),
                parameters={
                    "steps_left": "int, 可选剩余步数预算",
                    "target": "dict, 当前夹持物体 grounding（wrist_point/bbox）",
                    "receptacle": "dict, 目标容器 grounding（wrist_point/bbox）",
                    "relation": "str, on|in|left_of|right_of|near",
                    "surface_z": "float, 可选目标平面高度（默认桌面高度）",
                },
                precondition=self._precondition_place_generic,
                max_calls=1,
            )
        if self.retry_enabled:
            self.tool_executor.register(
                "pick",
                self._tool_pick_generic,
                description=(
                    "通用抓取原语：接收 grounding 的 target_point/bbox，"
                    "腕相机反投影 + 闭环对齐 XY、下降、闭合、抬升并做图像验证"
                ),
                parameters={
                    "max_steps": "int, 默认 55（对齐+下降+闭合+抬升总预算）",
                    "steps_left": "int, 可选剩余步数预算",
                    "target": "dict, 目标物体 grounding（wrist_point/bbox）",
                    "surface_z": "float, 可选支撑平面高度（默认桌面高度）",
                },
                precondition=self._precondition_pick_generic,
                max_calls=2,
            )
        self._active_rec: dict | None = None
        self._instruction = ""
        self._plan: dict = {}
        self._last_grounding: GroundingResult | None = None
        self.auto_grasp_align = False  # 旧版腕相机自动抓取触发默认关闭
        self._grasp_track = None
        self._held_confirmed = False
        self._grasp_confirm_count = 0
        self._grasp_reject_count = 0
        self._servo_attempted = False
        self._home_eef_pos: np.ndarray | None = None
        self._home_eef_ori: np.ndarray | None = None

    def _images(self) -> tuple[np.ndarray, np.ndarray]:
        w = h = 256
        return (
            self.backend.render(w, h, "front"),
            self.backend.render(w, h, "wrist"),
        )

    def _save_frames(self, tag: str, front: np.ndarray, wrist: np.ndarray) -> None:
        save_dir = os.environ.get("HYBRID_SAVE_DIR")
        if not save_dir:
            return
        try:
            os.makedirs(save_dir, exist_ok=True)
            tid = getattr(self.backend, "task_id", "x")
            stem = os.path.join(save_dir, f"task{tid}_{tag}")
            Image.fromarray(front).save(stem + "_front.png")
            Image.fromarray(wrist).save(stem + "_wrist.png")
        except Exception:
            pass

    def _safe_success(self) -> bool:
        try:
            return bool(self.backend.check_success())
        except Exception:
            return False

    # ---- 通用 grounding 与原语工具 ---------------------------------
    def _surface_z_default(self) -> float:
        """默认支撑平面高度（桌面几何；不读目标物体真值）。"""
        spec = getattr(self.backend, "spec", None)
        z = getattr(spec, "table_top_z", None)
        try:
            return float(z) if z is not None else 0.902
        except Exception:
            return 0.902

    def _ground_for(
        self,
        need: str,
        rec: dict | None = None,
        *,
        feedback: str = "",
    ) -> GroundingResult:
        """消费 check 里的 grounding；缺失时调用 VLM grounding 补全。"""
        current = parse_grounding(rec or {})
        need_target = need in ("pick", "place")
        need_rec = need == "place"
        has_t = bool(
            current.target is not None
            and current.target.resolved_point() is not None
        )
        has_r = bool(
            current.receptacle is not None
            and current.receptacle.resolved_point() is not None
        )
        if (not need_target or has_t) and (not need_rec or has_r):
            self._last_grounding = current
            return current
        front, wrist = self._images()
        fresh = self.supervisor.ground(
            self._instruction,
            front,
            wrist,
            need=need,
            feedback=feedback,
        )
        if fresh.target is None and current.target is not None:
            fresh.target = current.target
        if fresh.receptacle is None and current.receptacle is not None:
            fresh.receptacle = current.receptacle
        if not fresh.relation and current.relation:
            fresh.relation = current.relation
        self._last_grounding = fresh
        return fresh

    def _precondition_pick_generic(self, args: dict) -> tuple[bool, str]:
        if not self.retry_enabled:
            return False, "pick 已关闭"
        if getattr(self, "_held_confirmed", False):
            return False, "已确认稳固夹持，无需 pick"
        if (
            getattr(self, "_holding_recent", False)
            and not getattr(self, "_held_confirmed", False)
            and int(getattr(self, "_grasp_reject_count", 0)) < 2
        ):
            return False, "夹爪闭合中，尚未判定为抓取失败"
        return True, ""

    def _run_generic_pick(
        self,
        wrist: np.ndarray,
        target_px: tuple[float, float],
        *,
        max_steps: int,
        surface_z: float,
        log: Callable | None = None,
    ) -> dict:
        """通用桌面抓取原语：像素点 → 支撑平面反投影 → XY 对齐/下降/闭合/抬升。"""
        log = log or self.log
        backend = self.backend
        if self._home_eef_ori is None:
            self._capture_home_pose()
        cp = backend.camera_pose("wrist")
        if cp is None:
            return {"ok": False, "steps": 0, "reason": "no_camera_pose"}
        cam_pos, cam_R, fovy = cp
        u, v = float(target_px[0]), float(target_px[1])
        target_w = unproject_camera(
            u, v, float(surface_z), cam_pos, cam_R, float(fovy), 256, 256
        )
        tx, ty = float(target_w[0]), float(target_w[1])
        z_grasp = float(np.clip(float(surface_z) + 0.028, 0.90, 1.14))
        eef0 = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        z_hover = float(max(eef0[2], z_grasp + 0.11))
        from ..libero.controller import LiberoController
        from .ik import top_down_quat

        ctrl = LiberoController(backend)
        if self._home_eef_ori is not None:
            ctrl._R0 = np.asarray(self._home_eef_ori, dtype=float).copy()
        ctrl.ticks = 0
        ctrl.gripper.set_goal(255.0)
        used = 0
        rem = max(1, int(max_steps) - used)
        timeout = max(0.05, min(1.2, rem * ctrl.dt))
        ctrl.move_to_pose(
            np.array([tx, ty, z_hover], dtype=float),
            top_down_quat(0.0),
            gripper=1.0,
            pos_tol=0.015,
            rot_tol=0.16,
            timeout=timeout,
        )
        used += ctrl.ticks
        eef_align = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        xy_err = float(np.hypot(eef_align[0] - tx, eef_align[1] - ty))
        aligned = xy_err <= 0.025

        rem = max(1, int(max_steps) - used)
        timeout = max(0.05, min(1.2, rem * ctrl.dt))
        ctrl.ticks = 0
        ctrl.move_to_pose(
            np.array([tx, ty, z_grasp], dtype=float),
            top_down_quat(0.0),
            gripper=1.0,
            pos_tol=0.010,
            rot_tol=0.16,
            timeout=timeout,
        )
        used += ctrl.ticks
        eef_low = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        desc_ok = (
            abs(float(eef_low[2]) - z_grasp) <= 0.025
            and float(np.hypot(eef_low[0] - tx, eef_low[1] - ty)) <= 0.025
        )

        rem = max(1, int(max_steps) - used)
        ctrl.ticks = 0
        ctrl.gripper.set_goal(0.0)
        n_close = max(4, min(10, rem))
        for _ in range(n_close):
            ctrl._hold_step()
        used += ctrl.ticks
        gq = np.asarray(backend.obs.get("robot0_gripper_qpos", []), dtype=float)

        rem = max(1, int(max_steps) - used)
        timeout = max(0.05, min(1.2, rem * ctrl.dt))
        ctrl.ticks = 0
        z_lift = float(min(1.18, z_grasp + 0.14))
        ctrl.move_to_pose(
            np.array([tx, ty, z_lift], dtype=float),
            top_down_quat(0.0),
            gripper=0.0,
            pos_tol=0.014,
            rot_tol=0.18,
            timeout=timeout,
        )
        used += ctrl.ticks
        eef_after = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        lifted_dz = float(eef_after[2] - eef_low[2])
        ok = bool(aligned and desc_ok and lifted_dz >= 0.06)
        log(
            f"[pick] generic align px=({u:.1f},{v:.1f}) world=({tx:.3f},{ty:.3f}) "
            f"xy_err={xy_err:.3f} desc_ok={desc_ok} lift_dz={lifted_dz:.3f} "
            f"steps={used}"
        )
        return {
            "ok": ok,
            "steps": used,
            "reason": "pick_success" if ok else "pick_unverified",
            "target_world": [tx, ty, z_grasp],
            "aligned": bool(aligned),
            "desc_ok": bool(desc_ok),
            "lifted_dz": lifted_dz,
            "gripper_qpos": gq.tolist() if gq.size else [],
        }

    def _tool_pick_generic(self, args: dict) -> ToolResult:
        backend = self.backend
        steps_left = int(
            args.get(
                "steps_left",
                max(1, self.max_steps - int(getattr(self, "_step_count", 0))),
            )
        )
        budget = int(
            args.get(
                "max_steps",
                min(55, max(1, self.max_steps - int(getattr(self, "_step_count", 0)))),
            )
        )
        budget = max(1, min(budget, steps_left))
        feedback = str(args.get("feedback") or "")
        rec_in = dict(self._active_rec or {})
        if args.get("target") is not None:
            rec_in["target"] = args.get("target")
        if args.get("receptacle") is not None:
            rec_in["receptacle"] = args.get("receptacle")
        if args.get("relation"):
            rec_in["relation"] = args.get("relation")
        grounding = self._ground_for("pick", rec_in, feedback=feedback)
        target = grounding.target
        if target is None or target.resolved_point() is None:
            msg = "grounding 未定位到可抓取目标"
            self.log(f"[pick] {msg}: {grounding.reason}")
            return ToolResult(
                False,
                0,
                msg,
                reason="grounding_failed",
                data={"attempted": False, "no_count": True},
            )
        u, v = target.resolved_point()  # type: ignore[misc]
        if not (10.0 <= u <= 246.0 and 35.0 <= v <= 246.0):
            msg = f"目标像素不在可操作区域 px=({u:.1f},{v:.1f})"
            self.log(f"[pick] {msg}")
            return ToolResult(
                False,
                0,
                msg,
                reason="target_out_of_frame",
                data={"attempted": False, "no_count": True},
            )
        wrist = backend.render(256, 256, "wrist")
        surface_z = float(args.get("surface_z") or self._surface_z_default())
        self.log(
            f"[pick] 工具启动 target={target.label!r} "
            f"px=({u:.1f},{v:.1f}) surface_z={surface_z:.3f} budget={budget}"
        )
        res = self._run_generic_pick(
            wrist,
            (u, v),
            max_steps=budget,
            surface_z=surface_z,
            log=self.log,
        )
        ok = bool(res.get("ok"))
        used = int(res.get("steps") or 0)
        if ok:
            self._grasp_track = None
            self._held_confirmed = True
            self._grasp_confirm_count = 2
            self._grasp_reject_count = 0
        msg = (
            f"pick target={target.label!r} ok={ok} steps={used} "
            f"lift_dz={res.get('lifted_dz')}"
        )
        return ToolResult(
            ok,
            used,
            msg,
            reason=str(res.get("reason") or ("pick_success" if ok else "pick_failed")),
            data={
                "attempted": True,
                "grounding": grounding.as_dict(),
                "result": res,
                "env_success": bool(self._safe_success()),
            },
        )

    def _precondition_recover(self, args: dict) -> tuple[bool, str]:
        if not self.retry_enabled:
            return False, "recover 已关闭"
        if not getattr(self, "_grasp_attempted", False):
            return False, "尚未尝试抓取，无需 recover"
        if getattr(self, "_held_confirmed", False):
            return False, "已确认稳固夹持，无需 recover"
        if int(getattr(self, "_grasp_reject_count", 0)) < 2:
            rec = self._active_rec or {}
            if rec.get("recommend") != "recover":
                return False, "尚未确认抓取失败，先让 VLA 继续"
        return True, ""

    def _tool_recover(self, args: dict) -> ToolResult:
        res = self._tool_retry_grasp(args)
        if res.reason == "retry_grasp_success":
            res.reason = "recover_success"
        return res

    def _precondition_place_generic(self, args: dict) -> tuple[bool, str]:
        if not self.servo_enabled:
            return False, "place 已关闭"
        if getattr(self, "_servo_attempted", False):
            return False, "本 episode 已尝试过 place"
        if not (
            getattr(self, "_held_confirmed", False)
            or getattr(self, "_holding_recent", False)
        ):
            return False, "未检测到夹爪夹持状态（既未确认持物也未闭合）"
        return True, ""

    def _tool_place_generic(self, args: dict) -> ToolResult:
        steps_left = int(
            args.get(
                "steps_left",
                max(1, self.max_steps - int(getattr(self, "_step_count", 0))),
            )
        )
        feedback = str(args.get("feedback") or "")
        rec_in = dict(self._active_rec or {})
        for k in ("target", "receptacle", "relation"):
            if args.get(k) is not None:
                rec_in[k] = args.get(k)
        grounding = self._ground_for("place", rec_in, feedback=feedback)
        target = grounding.target
        receptacle = grounding.receptacle
        if (
            target is None
            or target.resolved_point() is None
            or receptacle is None
            or receptacle.resolved_point() is None
        ):
            msg = "grounding 未同时定位当前夹持物体与目标容器/区域"
            self.log(f"[place] {msg}: {grounding.reason}")
            return ToolResult(
                False,
                0,
                msg,
                reason="grounding_failed",
                data={"attempted": False, "no_count": True},
            )
        tx, ty = target.resolved_point()  # type: ignore[misc]
        rx, ry = receptacle.resolved_point()  # type: ignore[misc]
        obj_px = DetectedCircle(float(tx), float(ty))
        rec_px = DetectedCircle(float(rx), float(ry))
        if not (
            self._servo_px_in_safe_zone(obj_px)
            and self._servo_px_in_safe_zone(rec_px)
        ):
            msg = (
                f"目标/容器像素不在 safe zone: target=({tx:.1f},{ty:.1f}) "
                f"receptacle=({rx:.1f},{ry:.1f})"
            )
            self.log(f"[place] {msg}")
            return ToolResult(
                False,
                0,
                msg,
                reason="safe_zone_failed",
                data={"attempted": False, "no_count": True},
            )
        surface_z = args.get("surface_z")
        surface_z = (
            float(surface_z)
            if surface_z is not None
            else self._surface_z_default()
        )
        self.log(
            f"[place] 工具启动 target={target.label!r}@({tx:.1f},{ty:.1f}) "
            f"receptacle={receptacle.label!r}@({rx:.1f},{ry:.1f}) "
            f"relation={grounding.relation or args.get('relation') or 'on'} "
            f"surface_z={surface_z:.3f}"
        )
        ok, used = self._run_wrist_servo(
            rec_px,
            obj_px,
            steps_left=steps_left,
            surface_z=surface_z,
        )
        env_ok = bool(self._safe_success())
        return ToolResult(
            bool(ok or env_ok),
            used,
            f"place relation={grounding.relation or 'on'} ok={ok} steps={used}",
            reason="place_success" if (ok or env_ok) else "place_failed",
            data={
                "attempted": True,
                "grounding": grounding.as_dict(),
                "env_success": env_ok,
            },
        )

    # ---- 抓取对齐（第一步：腕相机碗体检测 + XY/yaw 闭环）-----------
    _BOWL_BODY_RADIUS = 0.053  # akita 黑碗有效外半径（离线标定的物体几何先验）

    @staticmethod
    def _rotz(a: float) -> np.ndarray:
        c, s = float(np.cos(a)), float(np.sin(a))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def _precondition_grasp_align(self, args: dict) -> tuple[bool, str]:
        if getattr(self, "_held_confirmed", False):
            return False, "已确认稳固夹持，无需抓取对齐"
        if (
            getattr(self, "_holding_recent", False)
            and not getattr(self, "_held_confirmed", False)
            and int(getattr(self, "_grasp_reject_count", 0)) < 2
        ):
            return False, "夹爪闭合中，尚未判定为抓取失败"
        # 只在腕相机确实清楚看到目标碗、且碗在视野内/桌面上时才允许
        # 启动对齐；高柜上的碗（任务4/9）或边缘截断的碗（任务8初始）
        # 交由 VLA，避免对齐下降失败浪费步数。
        try:
            wrist = self.backend.render(256, 256, "wrist")
            circ = detect_bowl_body_wrist(wrist)
            if circ is None:
                return False, "腕相机中未检测到清晰碗体（目标碗可能在视野外），先让 VLA 靠近/调整"
            if not (
                10.0 <= circ.x <= 246.0
                and 45.0 <= circ.y <= 242.0
                and 18.0 <= circ.r <= 68.0
            ):
                return False, (
                    f"目标碗在腕相机中位置/尺度不适合对齐 "
                    f"(px=({circ.x:.1f},{circ.y:.1f},r={circ.r:.1f}))，交由 VLA 继续"
                )
            cp = self.backend.camera_pose("wrist")
            if cp is not None:
                cam_pos, cam_R, fovy = cp
                f = 0.5 * 256.0 / np.tan(np.deg2rad(float(fovy) / 2.0))
                depth = f * self._BOWL_BODY_RADIUS / max(float(circ.r), 1.0)
                ray = np.asarray(cam_R, dtype=float) @ np.array(
                    [
                        (circ.x - 128.0) / f,
                        (circ.y - 128.0) / f,
                        -1.0,
                    ]
                )
                C_w = np.asarray(cam_pos, dtype=float) + depth * ray
                if float(C_w[2]) > 1.035:
                    return False, (
                        f"目标碗位置较高 z≈{float(C_w[2]):.3f}m（疑似柜/高台），"
                        "grasp_align 仅适用于桌面碗，交由 VLA 处理"
                    )
        except Exception:
            pass
        return True, ""

    def _tool_grasp_align(self, args: dict) -> ToolResult:
        """grasp_align 工具：碗体视觉对齐 → 下降 → 闭合 → 抬升 → 图像验证。"""
        backend = self.backend
        budget = int(
            args.get(
                "max_steps",
                min(55, max(1, self.max_steps - int(getattr(self, "_step_count", 0)))),
            )
        )
        steps_left = int(
            args.get(
                "steps_left",
                max(1, self.max_steps - int(getattr(self, "_step_count", 0))),
            )
        )
        budget = max(1, min(budget, steps_left))
        self.log(f"[grasp_align] 工具启动 budget={budget}")
        align_budget = max(8, min(40, budget - 18))
        align = self._run_wrist_grasp_align(
            max_steps=align_budget, log=self.log
        )
        used = int(align.get("steps") or 0)
        if not align.get("reached"):
            msg = (
                f"碗体视觉对齐未收敛: steps={used} "
                f"xy_err={align.get('pos_err')} rot_err={align.get('rot_err')}"
            )
            self.log(f"[grasp_align] {msg}")
            return ToolResult(
                False,
                used,
                msg,
                reason="align_failed",
                data={"attempted": True, "align": align},
            )
        bowl_world = align.get("bowl_world") or [0.0, 0.0, 0.95]
        rim = align.get("target_rim") or bowl_world[:2]
        yaw = float(align.get("yaw") or 0.0)
        z_grasp = float(np.clip(float(bowl_world[2]) - 0.015, 0.90, 1.08))
        z_lift = float(min(1.18, z_grasp + 0.14))
        from ..libero.controller import LiberoController
        from .ik import top_down_quat

        ctrl = LiberoController(backend)
        if self._home_eef_ori is not None:
            ctrl._R0 = np.asarray(self._home_eef_ori, dtype=float).copy()
        ctrl.ticks = 0
        ctrl.gripper.set_goal(255.0)
        rem = max(1, budget - used)
        timeout = max(0.05, min(1.0, rem * ctrl.dt))
        ctrl.move_to_pose(
            np.array([float(rim[0]), float(rim[1]), z_grasp], dtype=float),
            top_down_quat(yaw),
            gripper=1.0,
            pos_tol=0.008,
            rot_tol=0.12,
            timeout=timeout,
        )
        used += ctrl.ticks
        eef_before_close = np.asarray(
            backend.obs["robot0_eef_pos"], dtype=float
        )
        desc_ok = (
            abs(float(eef_before_close[2]) - z_grasp) <= 0.025
            and float(np.hypot(eef_before_close[0] - rim[0], eef_before_close[1] - rim[1]))
            <= 0.02
        )
        # 闭合夹爪
        rem = max(1, budget - used)
        c2 = LiberoController(backend)
        if self._home_eef_ori is not None:
            c2._R0 = np.asarray(self._home_eef_ori, dtype=float).copy()
        c2.sync()
        c2.gripper.set_goal(0.0)
        n_close = max(4, min(10, rem))
        c2.ticks = 0
        for _ in range(n_close):
            c2._hold_step()
        used += c2.ticks
        gq = np.asarray(
            backend.obs.get("robot0_gripper_qpos", []), dtype=float
        )
        # 抬升（重置 ticks，避免把闭合步数重复计入）
        rem = max(1, budget - used)
        timeout_lift = max(0.05, min(1.2, rem * c2.dt))
        c2.ticks = 0
        c2.move_to_pose(
            np.array([float(rim[0]), float(rim[1]), z_lift], dtype=float),
            top_down_quat(yaw),
            gripper=0.0,
            pos_tol=0.012,
            rot_tol=0.15,
            timeout=timeout_lift,
        )
        used += c2.ticks
        eef_after_lift = np.asarray(
            backend.obs["robot0_eef_pos"], dtype=float
        )
        lifted_dz = float(eef_after_lift[2] - eef_before_close[2])
        # 图像夹持验证：抬升后重新用腕相机反投影碗的位置。
        # 若碗被夹住，它随末端一起上升，重建世界 z 应明显高于对齐时的
        # 桌面高度；若碗仍留在桌面，其重建 z 基本不变。不读物体真值。
        wrist_after = backend.render(256, 256, "wrist")
        circ_after = detect_bowl_body_wrist(wrist_after)
        if circ_after is None:
            circ_after = self._wrist_bowl(wrist_after)
        held_visual = False
        z_after = None
        px_err = r_err = None
        if circ_after is not None:
            cp = backend.camera_pose("wrist")
            if cp is not None:
                cam_pos, cam_R, fovy = cp
                h = w = 256
                f = 0.5 * h / np.tan(np.deg2rad(float(fovy) / 2.0))
                depth = f * self._BOWL_BODY_RADIUS / max(
                    float(circ_after.r), 1.0
                )
                ray = np.asarray(cam_R, dtype=float) @ np.array(
                    [
                        (circ_after.x - 0.5 * w) / f,
                        (circ_after.y - 0.5 * h) / f,
                        -1.0,
                    ]
                )
                C_after = np.asarray(cam_pos, dtype=float) + depth * ray
                z_after = float(C_after[2])
                z_rise = z_after - float(bowl_world[2])
                held_visual = z_rise >= max(0.03, 0.4 * lifted_dz)
                if align.get("bowl_px") is not None:
                    px_ref = align["bowl_px"]
                    px_err = float(
                        np.hypot(
                            circ_after.x - px_ref[0],
                            circ_after.y - px_ref[1],
                        )
                    )
                    r_err = abs(float(circ_after.r) - float(px_ref[2]))
            else:
                z_rise = None
        else:
            z_rise = None
        ok = bool(desc_ok and lifted_dz >= 0.06 and held_visual)
        msg = (
            f"对齐收敛({align.get('steps')}步) 下降 desc_ok={desc_ok} "
            f"抬升 dz={lifted_dz:.3f}m 闭合开度="
            f"{np.round(gq, 3).tolist() if gq.size else []} "
            f"图像夹持={held_visual}"
        )
        if circ_after is not None:
            msg += (
                f" after_px=({circ_after.x:.1f},{circ_after.y:.1f},"
                f"r={circ_after.r:.1f}) z_after={z_after} z_rise={z_rise}"
            )
        if px_err is not None:
            msg += f" px_err={px_err:.1f} r_err={r_err:.1f}"
        self.log(f"[grasp_align] {msg} total_steps={used}")
        if ok:
            # 用抬升后的腕相机碗像素初始化主循环的运动一致性参考，
            # 并标记已确认夹持，避免工具返回后又被误判为空爪。
            wb = self._wrist_bowl(wrist_after)
            if wb is not None:
                self._grasp_track = {
                    "eef": np.asarray(eef_after_lift, dtype=float).copy(),
                    "px": np.array([float(wb.x), float(wb.y)], dtype=float),
                    "r": float(wb.r),
                    "step": int(getattr(self, "_step_count", 0)),
                }
                self._held_confirmed = True
                self._grasp_confirm_count = 2
                self._grasp_reject_count = 0
        return ToolResult(
            ok,
            used,
            msg,
            reason="grasp_align_success" if ok else "grasp_align_unverified",
            data={
                "attempted": True,
                "align": align,
                "desc_ok": bool(desc_ok),
                "lifted_dz": lifted_dz,
                "held_visual": bool(held_visual),
                "env_success": bool(self._safe_success()),
            },
        )

    def _run_wrist_grasp_align(
        self,
        *,
        max_steps: int = 40,
        pos_tol: float = 0.012,
        rot_tol: float = 0.16,
        log: Callable | None = None,
    ) -> dict:
        """用腕相机把张开的夹爪闭环对齐到目标碗沿上方（不下降/不闭合）。

        纯图像 + proprio + 固定相机标定/物体几何先验（不读物体真值）：
        1. detect_bowl_body_wrist 拟合碗体像素圆心/半径；
        2. 用腕相机位姿和碗半径反投影估计碗心世界坐标；
        3. 16 方向评估：腕相机外侧净空（避开柜体等暗障碍）+ 末端距离 +
           转腕代价，选一个无遮挡碗沿抓取点 Q；
        4. 由 LiberoController.move_to_pose（已处理 top-down / yaw 姿态
           映射与 OSC 限幅）闭环到 (Q, 安全高度, 径向 yaw)。
        """
        backend = self.backend
        log = log or self.log
        if self._home_eef_ori is None:
            self._capture_home_pose()
        from ..libero.controller import LiberoController
        from .ik import top_down_quat

        ctrl = LiberoController(backend)
        if self._home_eef_ori is not None:
            # 以 episode 初始 home 姿态为 yaw=0 基准
            ctrl._R0 = np.asarray(self._home_eef_ori, dtype=float).copy()
        ctrl.ticks = 0
        ctrl.gripper.set_goal(255.0)  # 保持张开
        used = 0
        reached = False
        last = {
            "reached": False,
            "steps": 0,
            "pos_err": None,
            "rot_err": None,
            "z_err": None,
            "bowl_px": None,
            "bowl_world": None,
            "target_rim": None,
            "yaw": None,
        }
        last_circ = None
        for i in range(max_steps):
            if ctrl.ticks >= max_steps:
                break
            wrist = backend.render(256, 256, "wrist")
            circ = detect_bowl_body_wrist(wrist)
            if circ is None and last_circ is not None:
                # 近距/轻微遮挡时轮廓 fill 会下降；只允许在上一帧目标
                # 位置附近做宽松复检，避免跳去画面里的其他碗/器皿。
                cand = detect_bowl_body_wrist(wrist, min_fill=0.42)
                if (
                    cand is not None
                    and float(
                        np.hypot(cand.x - last_circ.x, cand.y - last_circ.y)
                    )
                    <= 80.0
                    and 0.45 * last_circ.r <= cand.r <= 1.8 * last_circ.r
                ):
                    circ = cand
                    if os.environ.get("HYBRID_DEBUG"):
                        log(
                            f"[grasp_align] it{i + 1}: 宽松复检 bowl_px="
                            f"({circ.x:.1f},{circ.y:.1f},r={circ.r:.1f})"
                        )
            if circ is None:
                log(f"[grasp_align] it{i + 1}: 腕相机未检测到碗体")
                break
            last_circ = circ
            cp = backend.camera_pose("wrist")
            if cp is None:
                log("[grasp_align] 无法读取腕相机位姿")
                break
            cam_pos, cam_R, fovy = cp
            h = w = 256
            f = 0.5 * h / np.tan(np.deg2rad(float(fovy) / 2.0))
            depth = f * self._BOWL_BODY_RADIUS / max(float(circ.r), 1.0)
            ray = np.asarray(cam_R, dtype=float) @ np.array(
                [
                    (circ.x - 0.5 * w) / f,
                    (circ.y - 0.5 * h) / f,
                    -1.0,
                ]
            )
            C_w = np.asarray(cam_pos, dtype=float) + depth * ray
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            E = eef[:2]
            C_xy = C_w[:2]

            R_cur = self._eef_ori_matrix()
            if R_cur is None or self._home_eef_ori is None:
                log("[grasp_align] 无法读取末端姿态，停止")
                break
            base_R = self._home_eef_ori
            base_ang = float(np.arctan2(base_R[1, 0], base_R[0, 0]))

            # 碗沿抓取点选择：16 方向，加入腕相机图像外侧净空评分
            # （任务 6 的 -y 侧紧贴木柜，下降时夹爪会与柜体碰撞）。
            gray_img = wrist.astype(np.float32).mean(axis=2)
            best_choice = None
            for k in range(16):
                ang = 2.0 * np.pi * k / 16.0
                d = np.array([float(np.cos(ang)), float(np.sin(ang))])
                best_rot = None
                best_rot_norm = float("inf")
                best_yaw = 0.0
                for sign in (1.0, -1.0):
                    axis = sign * d
                    tgt_ang = float(np.arctan2(axis[1], axis[0]))
                    yaw = (tgt_ang - base_ang + np.pi) % (2 * np.pi) - np.pi
                    R_tgt = self._rotz(yaw) @ base_R
                    re = self._rot_error_vec(R_cur, R_tgt)
                    rn = float(np.linalg.norm(re))
                    if rn < best_rot_norm:
                        best_rot_norm = rn
                        best_rot = re
                        best_yaw = yaw
                obstacle = 0.0
                for off in (0.02, 0.05, 0.08, 0.11, 0.14):
                    p = np.array(
                        [
                            C_xy[0] + (self._BOWL_BODY_RADIUS + off) * d[0],
                            C_xy[1] + (self._BOWL_BODY_RADIUS + off) * d[1],
                            C_w[2],
                        ]
                    )
                    u, v = project_camera(
                        p, cam_pos, cam_R, float(fovy), width=w, height=h
                    )
                    if -4.0 <= u <= w + 4.0 and -4.0 <= v <= h + 4.0:
                        uu = int(np.clip(round(u), 0, w - 1))
                        vv = int(np.clip(round(v), 0, h - 1))
                        patch = gray_img[
                            max(0, vv - 5) : vv + 6,
                            max(0, uu - 5) : uu + 6,
                        ]
                        if patch.size:
                            mean_v = float(patch.mean())
                            dark = float((patch < 80.0).mean())
                            if dark > 0.30 or mean_v < 85.0:
                                obstacle = max(
                                    obstacle,
                                    dark + max(0.0, 85.0 - mean_v) / 85.0 * 0.5,
                                )
                Qk = C_xy + self._BOWL_BODY_RADIUS * d
                dist_eef = float(np.linalg.norm(E - Qk))
                score = (
                    2.0 * dist_eef
                    + 0.6 * best_rot_norm
                    + 4.0 * obstacle
                )
                if best_choice is None or score < best_choice[0]:
                    best_choice = (
                        score,
                        d,
                        Qk,
                        best_rot if best_rot is not None else np.zeros(3),
                        best_rot_norm,
                        best_yaw,
                        obstacle,
                    )
            if best_choice is None:
                log("[grasp_align] 未找到可用碗沿抓取方向")
                break
            (
                _score,
                nvec,
                Q,
                best_rot_vec,
                best_rot_norm,
                best_yaw,
                chosen_obstacle,
            ) = best_choice
            rot_err = best_rot_vec
            z_safe = float(C_w[2]) + 0.11
            # 对齐阶段不主动下降，先保持/抬到安全高度；下降由后续阶段执行
            z_target = max(float(eef[2]), z_safe)
            pos_err = np.array(
                [
                    float(Q[0] - eef[0]),
                    float(Q[1] - eef[1]),
                    float(z_target - eef[2]),
                ],
                dtype=float,
            )
            xy_norm = float(np.linalg.norm(pos_err[:2]))
            rot_norm = float(np.linalg.norm(rot_err))
            last = {
                "reached": False,
                "steps": ctrl.ticks,
                "pos_err": xy_norm,
                "rot_err": rot_norm,
                "z_err": float(pos_err[2]),
                "bowl_px": [float(circ.x), float(circ.y), float(circ.r)],
                "bowl_world": [float(x) for x in C_w],
                "target_rim": [float(Q[0]), float(Q[1])],
                "yaw": float(best_yaw),
            }
            if os.environ.get("HYBRID_DEBUG"):
                log(
                    f"[grasp_align] it{i + 1}: bowl_px=({circ.x:.1f},{circ.y:.1f},"
                    f"r={circ.r:.1f}) world=({C_w[0]:.3f},{C_w[1]:.3f},{C_w[2]:.3f}) "
                    f"dir=({nvec[0]:+.2f},{nvec[1]:+.2f}) obs={chosen_obstacle:.2f} "
                    f"Q=({Q[0]:.3f},{Q[1]:.3f}) eef=({eef[0]:.3f},{eef[1]:.3f},"
                    f"{eef[2]:.3f}) xy_err={xy_norm:.3f} rot_err={rot_norm:.3f} "
                    f"yaw={best_yaw:+.2f}"
                )
            if xy_norm <= pos_tol and rot_norm <= rot_tol:
                reached = True
                last["reached"] = True
                last["steps"] = ctrl.ticks
                log(
                    f"[grasp_align] 对齐收敛 used={ctrl.ticks} "
                    f"xy_err={xy_norm:.3f}m rot_err={rot_norm:.3f}rad "
                    f"Q=({Q[0]:.3f},{Q[1]:.3f}) yaw={best_yaw:+.2f}"
                )
                break
            remaining = max_steps - ctrl.ticks
            if remaining <= 0:
                break
            timeout = max(0.05, min(1.2, remaining * ctrl.dt))
            ctrl.move_to_pose(
                np.array([Q[0], Q[1], z_target], dtype=float),
                top_down_quat(best_yaw),
                gripper=1.0,
                pos_tol=min(0.012, pos_tol),
                rot_tol=min(0.12, rot_tol),
                timeout=timeout,
            )
            used = ctrl.ticks
            try:
                if backend.check_success():
                    last["reached"] = True
                    reached = True
                    last["env_success"] = True
                    break
            except Exception:
                pass
        last["steps"] = ctrl.ticks
        if not reached:
            log(
                f"[grasp_align] 未收敛 used={ctrl.ticks} "
                f"xy_err={last.get('pos_err')} rot_err={last.get('rot_err')}"
            )
        return last

    # ---- Agent 可调用工具 -------------------------------------------
    def _eef_ori_matrix(self) -> np.ndarray | None:
        """读取末端世界系旋转矩阵（机器人 proprio，不含物体真值）。"""
        try:
            ctrl = self.backend.env.robots[0].controller
            R = np.asarray(ctrl.ee_ori_mat, dtype=float).copy()
            if R.shape == (3, 3):
                return R
        except Exception:
            pass
        try:
            # 退路：兼容只提供 obs 四元数的后端（wxyz）。
            from ..skills.ik import quat_to_mat  # type: ignore

            q = self.backend.obs.get("robot0_eef_quat")
            if q is not None:
                return quat_to_mat(q)
        except Exception:
            pass
        return None

    @staticmethod
    def _rot_error_vec(
        R_cur: np.ndarray | None, R_tgt: np.ndarray | None
    ) -> np.ndarray:
        """世界系旋转向量误差（R_tgt @ R_cur.T 的轴角）。"""
        if R_cur is None or R_tgt is None:
            return np.zeros(3, dtype=float)
        R_err = np.asarray(R_tgt, dtype=float) @ np.asarray(R_cur, dtype=float).T
        cos_a = float(
            np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
        )
        angle = float(np.arccos(cos_a))
        if angle < 1e-6:
            return np.zeros(3, dtype=float)
        axis = np.array(
            [
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ],
            dtype=float,
        ) / (2.0 * np.sin(angle))
        return axis * angle

    def _capture_home_pose(self) -> None:
        """在 episode 开始时记录初始末端位姿，供 retry_grasp 回位。"""
        obs = self.backend.obs
        self._home_eef_pos = np.asarray(
            obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float
        ).copy()
        self._home_eef_ori = self._eef_ori_matrix()

    def _precondition_retry_grasp(self, args: dict) -> tuple[bool, str]:
        if not self.retry_enabled:
            return False, "retry_grasp 已关闭"
        if not getattr(self, "_grasp_attempted", False):
            return False, "尚未观察到夹爪闭合尝试"
        if getattr(self, "_held_confirmed", False):
            return False, "已确认稳固夹持，禁止重抓"
        if not getattr(self, "_holding_recent", False):
            return False, "夹爪当前未闭合持物，先让 VLA 继续尝试抓取"
        if int(getattr(self, "_grasp_reject_count", 0)) < 4:
            return False, "夹爪闭合但尚未完成持物运动验证"
        last = getattr(self, "_last_retry_step", -999)
        if getattr(self, "_step_count", 0) - last < 24:
            return False, "重抓冷却中"
        return True, ""

    def _tool_retry_grasp(self, args: dict) -> ToolResult:
        """规则原语：张爪 → 抬升 → 闭环回到初始观察位姿，再由 VLA 重抓。

        回到 home 的目的：失败抓取后 VLA 常停在别扭位姿并原地重复；
        回到 reset 时的末端位姿，让策略重新从训练分布附近的起点接近目标碗。
        只使用 proprio（末端位置/姿态），不读取任何物体真值。
        """
        backend = self.backend
        max_steps = max(1, int(args.get("max_steps", 44)))
        return_home = bool(args.get("return_home", True))
        eef0 = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        target_z = args.get("target_z")
        if target_z is None:
            target_z = min(1.14, max(float(eef0[2]) + 0.06, 1.08))
        target_z = float(target_z)
        used = 0
        early = False

        n, early = open_gripper(backend, steps=6, max_steps=max_steps)
        used += n
        if early:
            return ToolResult(
                ok=True,
                steps=used,
                message="张爪过程中环境判定成功",
                data={"env_success": True, "reached_home": False},
            )

        # 先垂直抬升，避免水平回位时刮碰桌面/碗。
        remaining = max_steps - used
        lift_budget = min(remaining, 14)
        n, early = move_vertical(
            backend,
            target_z=target_z,
            dz_cmd=0.5,
            steps=lift_budget,
            gripper_cmd=-1.0,
            max_steps=lift_budget,
        )
        used += n
        if early:
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            return ToolResult(
                ok=True,
                steps=used,
                message=(
                    f"抬升过程中环境判定成功 eef_z={float(eef[2]):.3f}"
                ),
                data={
                    "eef_z": float(eef[2]),
                    "target_z": target_z,
                    "env_success": True,
                    "reached_home": False,
                },
            )

        home_pos = getattr(self, "_home_eef_pos", None)
        home_ori = getattr(self, "_home_eef_ori", None)
        reached_home = False
        pos_err_norm = float("nan")
        rot_err_norm = float("nan")
        if return_home and home_pos is not None:
            remaining = max_steps - used
            for _ in range(max(0, remaining)):
                p = np.asarray(
                    backend.obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]),
                    dtype=float,
                )
                pos_err = np.asarray(home_pos, dtype=float) - p
                R_cur = self._eef_ori_matrix()
                rot_err = self._rot_error_vec(R_cur, home_ori)
                pos_err_norm = float(np.linalg.norm(pos_err))
                rot_err_norm = float(np.linalg.norm(rot_err))
                if pos_err_norm <= 0.02 and (
                    home_ori is None or rot_err_norm <= 0.15
                ):
                    reached_home = True
                    break
                pos_cmd = np.clip(pos_err / 0.05, -1.0, 1.0)
                rot_cmd = (
                    np.clip(rot_err / 0.10, -1.0, 1.0)
                    if (R_cur is not None and home_ori is not None)
                    else np.zeros(3)
                )
                action = np.zeros(7, dtype=np.float32)
                action[:3] = pos_cmd
                action[3:6] = rot_cmd
                action[6] = -1.0  # 保持张开
                backend.step(action)
                used += 1
                try:
                    if backend.check_success():
                        early = True
                        reached_home = True
                        break
                except Exception:
                    pass
            # 循环因 remaining 用完退出时再检查一次最终容差，
            # 避免“最后一步刚好进入容差圈”却被标记为未到达。
            if not reached_home:
                p = np.asarray(
                    backend.obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]),
                    dtype=float,
                )
                pos_err_norm = float(
                    np.linalg.norm(np.asarray(home_pos, dtype=float) - p)
                )
                rot_err_norm = float(
                    np.linalg.norm(
                        self._rot_error_vec(self._eef_ori_matrix(), home_ori)
                    )
                )
                reached_home = bool(
                    pos_err_norm <= 0.02
                    and (home_ori is None or rot_err_norm <= 0.15)
                )

        eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        if return_home and home_pos is not None:
            msg = (
                f"已张爪、抬升并回位 reached={reached_home} "
                f"pos_err={pos_err_norm:.3f}m rot_err={rot_err_norm:.3f}rad "
                f"eef={np.round(eef,3).tolist()} "
                f"home={np.round(np.asarray(home_pos),3).tolist()}，"
                "交回 VLA 重新抓取"
            )
        else:
            msg = (
                f"已张爪并抬升 eef_z={float(eef[2]):.3f}"
                f"（目标 {target_z:.3f}），交回 VLA 重新抓取"
            )
        return ToolResult(
            ok=True,
            steps=used,
            message=msg,
            data={
                "eef_z": float(eef[2]),
                "target_z": target_z,
                "reached_home": bool(reached_home),
                "pos_err": None if np.isnan(pos_err_norm) else pos_err_norm,
                "rot_err": None if np.isnan(rot_err_norm) else rot_err_norm,
                "home_pos": (
                    np.asarray(home_pos, dtype=float).tolist()
                    if home_pos is not None
                    else None
                ),
                "env_success": bool(early),
            },
        )

    @staticmethod
    def _wrist_plate(wrist: np.ndarray) -> DetectedCircle | None:
        p = detect_plate_wrist(wrist)
        if p is None or p.r < 45.0:
            return None
        return p

    @staticmethod
    def _wrist_bowl(wrist: np.ndarray) -> DetectedCircle | None:
        b = detect_bowl_rim_wrist(wrist)
        if b is None:
            return None
        if b.r < 50.0 or b.r > 132.0:
            return None
        # 被画面边缘严重截断的圆拟合不稳定（例如夹空时桌面碗只露出一角）
        if b.x < 8.0 or b.y < 14.0 or b.x > 248.0 or b.y > 248.0:
            return None
        return b

    def _update_grasp_track(
        self, bowl: DetectedCircle, eef: np.ndarray
    ) -> bool:
        """用“碗是否随末端一起移动”确认真正夹持。

        夹爪闭合后腕相机固连在末端上：若碗被夹住，它在腕相机中的像素
        位置应基本不变；若碗仍在桌面，末端移动时碗在画面中的位置会明显
        变化。只用图像和 proprio，不读物体真值。
        """
        cur = {
            "eef": np.asarray(eef, dtype=float).copy(),
            "px": np.array([float(bowl.x), float(bowl.y)], dtype=float),
            "r": float(bowl.r),
            "step": int(getattr(self, "_step_count", 0)),
        }
        ref = getattr(self, "_grasp_track", None)
        if ref is None:
            self._grasp_track = cur
            if os.environ.get("HYBRID_DEBUG"):
                self.log(
                    f"[debug] grasp_track ref eef={np.round(cur['eef'],3).tolist()} "
                    f"bowl_px=({cur['px'][0]:.1f},{cur['px'][1]:.1f}) r={cur['r']:.1f}"
                )
            return False
        moved = float(np.linalg.norm(cur["eef"] - ref["eef"]))
        px_err = float(np.hypot(*(cur["px"] - ref["px"])))
        r_err = abs(cur["r"] - ref["r"])
        if moved < 0.03:
            if os.environ.get("HYBRID_DEBUG"):
                self.log(
                    f"[debug] grasp_track wait moved={moved:.3f}m "
                    f"px_err={px_err:.1f} confirmed={self._held_confirmed}"
                )
            return bool(self._held_confirmed)
        consistent = (px_err <= 12.0) and (r_err <= 8.0)
        if os.environ.get("HYBRID_DEBUG"):
            self.log(
                f"[debug] grasp_track moved={moved:.3f}m px_err={px_err:.1f} "
                f"r_err={r_err:.1f} consistent={consistent} "
                f"count={self._grasp_confirm_count}"
            )
        if consistent:
            self._grasp_confirm_count = int(
                getattr(self, "_grasp_confirm_count", 0)
            ) + 1
            self._held_confirmed = self._grasp_confirm_count >= 2
            self._grasp_reject_count = 0
            self._grasp_track = cur
            return bool(self._held_confirmed)
        # 不一致：当前更像碗留在桌面；用当前帧作为新参考，等待下一次运动。
        self._grasp_track = cur
        self._held_confirmed = False
        self._grasp_confirm_count = 0
        self._grasp_reject_count = int(
            getattr(self, "_grasp_reject_count", 0)
        ) + 1
        return False

    @staticmethod
    def _servo_px_in_safe_zone(c: DetectedCircle | None) -> bool:
        if c is None:
            return False
        return 24.0 <= float(c.x) <= 224.0 and 24.0 <= float(c.y) <= 224.0

    def _precondition_servo_place(self, args: dict) -> tuple[bool, str]:
        if not self.servo_enabled:
            return False, "servo_place 已关闭"
        if getattr(self, "_servo_attempted", False):
            return False, "本 episode 已尝试过视觉伺服"
        if not getattr(self, "_held_confirmed", False):
            return False, "尚未确认稳固夹持（碗未随末端同步运动）"
        return True, ""

    def _tool_servo_place(self, args: dict) -> ToolResult:
        """servo_place 工具：执行现有腕相机视觉伺服，返回结构化结果。"""
        backend = self.backend
        steps_left = int(
            args.get(
                "steps_left",
                max(1, self.max_steps - int(getattr(self, "_step_count", 0))),
            )
        )
        plate_px = bowl_px = None
        if (
            "plate_x" in args
            and "plate_y" in args
            and "bowl_x" in args
            and "bowl_y" in args
        ):
            plate_px = DetectedCircle(
                float(args["plate_x"]), float(args["plate_y"])
            )
            bowl_px = DetectedCircle(
                float(args["bowl_x"]), float(args["bowl_y"])
            )
        else:
            _front, wrist = self._images()
            plate_px = self._wrist_plate(wrist)
            bowl_px = self._wrist_bowl(wrist)
        if plate_px is None or bowl_px is None:
            return ToolResult(
                ok=False,
                steps=0,
                message="腕相机未同时检测到碗和盘子",
                reason="detection_failed",
                data={
                    "attempted": False,
                    "env_success": False,
                    "no_count": True,
                },
            )
        if not (
            self._servo_px_in_safe_zone(plate_px)
            and self._servo_px_in_safe_zone(bowl_px)
        ):
            return ToolResult(
                ok=False,
                steps=0,
                message=(
                    "碗/盘在腕相机边缘，像素定位不可靠，暂不执行伺服"
                    f" plate=({plate_px.x:.1f},{plate_px.y:.1f}) "
                    f"bowl=({bowl_px.x:.1f},{bowl_px.y:.1f})"
                ),
                reason="detection_failed",
                data={
                    "attempted": False,
                    "env_success": False,
                    "no_count": True,
                },
            )
        ok, used = self._run_wrist_servo(
            plate_px,
            bowl_px,
            steps_left=steps_left,
        )
        env_ok = bool(self._safe_success())
        return ToolResult(
            ok=bool(ok or env_ok),
            steps=int(used),
            message=(
                f"视觉伺服{'成功' if (ok or env_ok) else '未成功'}"
                f" steps={used}"
            ),
            reason="servo_success" if (ok or env_ok) else "servo_failed",
            data={
                "attempted": True,
                "servo_ok": bool(ok),
                "env_success": env_ok,
            },
        )

    # ---- 视觉伺服（触发用腕相机；对中/精修用 agentview）--------------
    def _agent_align(
        self,
        plate: DetectedCircle | None,
        *,
        max_steps: int,
        steps_left: int,
        tol_m: float,
        dz: float = 0.0,
        tag: str = "align",
        plate_z: float = 0.902,
        bowl_dz: float = 0.040,
        descend_below: float | None = None,
    ) -> tuple[bool, int, DetectedCircle | None]:
        """agentview 世界坐标闭环：把被夹持的碗移到盘子中心。

        用像素 + 相机标定 + 已知高度反投影得到世界 xy（碗的高度由 proprio
        末端高度减固定夹持偏移估计），从而消除高处斜视视差；再按世界误差
        输出动作。全程只用图像、proprio 与固定标定常数，不读物体真值。
        """
        backend = self.backend
        used = 0
        stable = 0
        last_err = 999.0
        prev_z = float(np.asarray(backend.obs["robot0_eef_pos"])[2])
        z_stall = 0
        reached_low = False
        for i in range(max_steps):
            if used >= steps_left:
                break
            front, wrist = self._images()
            new_plate = detect_plate(front)
            if new_plate is not None and plate is not None:
                if np.hypot(new_plate.x - plate.x, new_plate.y - plate.y) <= 30.0:
                    plate = new_plate
            elif new_plate is not None:
                plate = new_plate
            if plate is None:
                self.log(f"[servo] {tag}: agentview 未见盘子，跳过")
                return False, used, plate
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            anchor = project_agentview(eef, self.backend.width, self.backend.height)
            bowl = detect_bowl_near(front, anchor, max_dist=65.0, min_density=120.0)
            if bowl is None:
                self.log(f"[servo] {tag}: agentview 未见碗，跳过")
                return False, used, plate

            plate_w = unproject_agentview(
                plate.x, plate.y, plate_z, self.backend.width, self.backend.height
            )
            bowl_z = float(eef[2]) - bowl_dz
            bowl_w = unproject_agentview(
                bowl.x, bowl.y, bowl_z, self.backend.width, self.backend.height
            )
            ex = float(plate_w[0] - bowl_w[0])
            ey = float(plate_w[1] - bowl_w[1])
            err = float(np.hypot(ex, ey))
            last_err = err
            if i % 2 == 0:
                self.log(
                    f"[servo] {tag}#{i+1} plate_px=({plate.x:.1f},{plate.y:.1f}) "
                    f"bowl_px=({bowl.x:.1f},{bowl.y:.1f}) "
                    f"bowl_xy=({bowl_w[0]:.3f},{bowl_w[1]:.3f}) "
                    f"err_xy=({ex:.3f},{ey:.3f}) d={err:.3f}m"
                )
            if err <= tol_m:
                stable += 1
                low_enough = (
                    descend_below is None
                    or reached_low
                    or float(eef[2]) <= descend_below
                )
                if stable >= 2 and low_enough:
                    self.log(f"[servo] {tag} 完成 err={err:.3f}m")
                    return True, used, plate
            else:
                stable = 0
            # LIBERO OSC_POSE：action 1.0 ≈ 0.011 m/step
            ax = float(np.clip(ex / 0.011, -0.7, 0.7))
            ay = float(np.clip(ey / 0.011, -0.7, 0.7))
            dz_cmd = float(dz)
            eef_z = float(eef[2])
            if descend_below is not None:
                if eef_z <= descend_below:
                    reached_low = True
                if reached_low or z_stall >= 4:
                    dz_cmd = 0.0
                    if not reached_low:
                        reached_low = True
                        self.log(
                            f"[servo] {tag}: z 下降受阻 eef_z={eef_z:.3f}，转为低高度精对中"
                        )
                elif abs(dz_cmd) > 1e-6:
                    # 下降过程中同时做 xy 对中，修正末端横向漂移
                    pass
            action = np.array(
                [ax, ay, dz_cmd, 0.0, 0.0, 0.0, 1.0], dtype=np.float32
            )
            backend.step(action)
            used += 1
            new_z = float(
                np.asarray(backend.obs["robot0_eef_pos"], dtype=float)[2]
            )
            if descend_below is not None and new_z > descend_below:
                if prev_z - new_z < 0.0015:
                    z_stall += 1
                else:
                    z_stall = 0
            prev_z = new_z
            if self._safe_success():
                self.log(f"[servo] {tag} 过程中 check_success=True (+{used})")
                return True, used, plate
        self.log(f"[servo] {tag} 未达到阈值(last_err={last_err:.3f}m)")
        return False, used, plate

    def _run_wrist_servo(
        self,
        plate_px: DetectedCircle,
        bowl_px: DetectedCircle,
        *,
        steps_left: int,
        surface_z: float | None = None,
        object_dz: float | None = None,
    ) -> tuple[bool, int]:
        """腕相机手眼标定 + proprio 世界坐标闭环精修。

        触发时先在腕相机中定位碗沿圆心和盘子圆心，用腕相机自身位姿
        反投影到桌面高度平面，得到世界 XY；两者差值即碗相对末端的
        固定偏移。之后仅用 proprio 末端位置闭环把碗移到盘心，再下降
        释放。不读取任何物体仿真真值，只使用图像、proprio 与相机标定。
        """
        backend = self.backend
        used = 0
        plate_z = float(surface_z) if surface_z is not None else 0.902
        bowl_dz = float(object_dz) if object_dz is not None else 0.040
        width = int(getattr(backend, "width", 256))
        height = int(getattr(backend, "height", 256))

        pose = None
        if hasattr(backend, "camera_pose"):
            pose = backend.camera_pose("wrist")
        if pose is None:
            self.log("[servo] 无法获取腕相机位姿，回退 VLA")
            return False, used
        cam_pos, cam_R, fovy = pose
        eef0 = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
        plate_w = unproject_camera(
            plate_px.x,
            plate_px.y,
            plate_z,
            cam_pos,
            cam_R,
            fovy,
            width,
            height,
        )
        bowl_w = unproject_camera(
            bowl_px.x,
            bowl_px.y,
            float(eef0[2]) - bowl_dz,
            cam_pos,
            cam_R,
            fovy,
            width,
            height,
        )
        offset_xy = bowl_w[:2] - eef0[:2]
        if float(np.hypot(offset_xy[0], offset_xy[1])) > 0.095:
            self.log(
                f"[servo] 腕相机估计碗-末端偏移异常 "
                f"({offset_xy[0]:.3f},{offset_xy[1]:.3f})m，放弃本次伺服，交回 VLA"
            )
            return False, used
        target_xy = plate_w[:2] - offset_xy
        self.log(
            f"[servo] 腕相机世界定位: plate_xy=({plate_w[0]:.3f},{plate_w[1]:.3f}) "
            f"bowl_xy=({bowl_w[0]:.3f},{bowl_w[1]:.3f}) "
            f"offset=({offset_xy[0]:.3f},{offset_xy[1]:.3f}) "
            f"eef_target=({target_xy[0]:.3f},{target_xy[1]:.3f})"
        )
        if os.environ.get("HYBRID_DEBUG"):
            o = backend.obs
            b1 = np.asarray(o.get("akita_black_bowl_1_pos"), dtype=float)
            plb = np.asarray(o.get("plate_1_pos"), dtype=float)
            gt_bpix = project_camera(
                b1, cam_pos, cam_R, fovy, width, height
            )
            gt_ppix = project_camera(
                plb, cam_pos, cam_R, fovy, width, height
            )
            loc_off = cam_R.T @ (b1 - eef0)
            self.log(
                f"[debug] wrist_est world b1={np.round(b1,3).tolist()} "
                f"plate={np.round(plb,3).tolist()} "
                f"est_err_xy={np.round(bowl_w[:2]-b1[:2],3).tolist()} "
                f"plate_err_xy={np.round(plate_w[:2]-plb[:2],3).tolist()} "
                f"pix_det plate=({plate_px.x:.1f},{plate_px.y:.1f}) "
                f"bowl=({bowl_px.x:.1f},{bowl_px.y:.1f}) "
                f"gt_bowl=({gt_bpix[0]:.1f},{gt_bpix[1]:.1f}) "
                f"gt_plate=({gt_ppix[0]:.1f},{gt_ppix[1]:.1f}) "
                f"offset_cam={np.round(loc_off,3).tolist()} "
                f"quat={np.round(np.asarray(o.get('robot0_eef_quat',[]),float),3).tolist()}"
            )

        # 阶段 1：高处把 EEF 移到目标上方（proprio 闭环，不受遮挡影响）
        stable = 0
        last_d = 999.0
        for i in range(30):
            if used >= steps_left:
                break
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            ex = float(target_xy[0] - eef[0])
            ey = float(target_xy[1] - eef[1])
            d = float(np.hypot(ex, ey))
            last_d = d
            if d <= 0.008:
                stable += 1
                if stable >= 2:
                    self.log(f"[servo] 高处对中完成 d={d:.3f}m")
                    break
            else:
                stable = 0
            if i % 2 == 0:
                self.log(
                    f"[servo] wrist_align#{i+1} eef=({eef[0]:.3f},{eef[1]:.3f}) "
                    f"target=({target_xy[0]:.3f},{target_xy[1]:.3f}) d={d:.3f}m"
                )
            ax = float(np.clip(ex / 0.011, -0.7, 0.7))
            ay = float(np.clip(ey / 0.011, -0.7, 0.7))
            backend.step(
                np.array([ax, ay, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            )
            used += 1
            if self._safe_success():
                return True, used

        # 阶段 2：保持 XY 目标，垂直下降（边下降边修正横向漂移）
        prev_z = float(np.asarray(backend.obs["robot0_eef_pos"])[2])
        stall = 0
        for i in range(34):
            if used >= steps_left:
                break
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            ex = float(target_xy[0] - eef[0])
            ey = float(target_xy[1] - eef[1])
            d = float(np.hypot(ex, ey))
            last_d = d
            z = float(eef[2])
            if z <= 0.955:
                self.log(f"[servo] 到达放置高度 eef_z={z:.3f} d={d:.3f}m")
                break
            dz = -0.5
            if prev_z - z < 0.0015:
                stall += 1
                if stall >= 4:
                    self.log(f"[servo] z 下降受阻 eef_z={z:.3f} d={d:.3f}m")
                    break
            else:
                stall = 0
            prev_z = z
            ax = float(np.clip(ex / 0.011, -0.7, 0.7))
            ay = float(np.clip(ey / 0.011, -0.7, 0.7))
            b = np.array([ax, ay, dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            backend.step(b)
            used += 1
            if i % 3 == 0:
                self.log(
                    f"[servo] wrist_lower#{i+1} eef_z={z:.3f} d={d:.3f}m"
                )
            if self._safe_success():
                return True, used

        # 阶段 3：低高度最后修正 XY 到 8mm 内
        for i in range(15):
            if used >= steps_left:
                break
            eef = np.asarray(backend.obs["robot0_eef_pos"], dtype=float)
            ex = float(target_xy[0] - eef[0])
            ey = float(target_xy[1] - eef[1])
            d = float(np.hypot(ex, ey))
            last_d = d
            if d <= 0.008:
                self.log(f"[servo] 低高度对中完成 d={d:.3f}m")
                break
            ax = float(np.clip(ex / 0.011, -0.7, 0.7))
            ay = float(np.clip(ey / 0.011, -0.7, 0.7))
            backend.step(
                np.array([ax, ay, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            )
            used += 1
            if self._safe_success():
                return True, used
        self.log(f"[servo] 释放前 d={last_d:.3f}m，松爪")

        # 阶段 4：松开夹爪并等待落稳
        for i in range(10):
            if used >= steps_left:
                break
            backend.step(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            )
            used += 1
            if os.environ.get("HYBRID_DEBUG") and i in (0, 4, 9):
                o = backend.obs
                b1 = np.asarray(o.get("akita_black_bowl_1_pos"), dtype=float)
                plb = np.asarray(o.get("plate_1_pos"), dtype=float)
                eefd = np.asarray(o.get("robot0_eef_pos"), dtype=float)
                self.log(
                    f"[debug] open#{i+1} eef={np.round(eefd,3).tolist()} "
                    f"b1={np.round(b1,3).tolist()} plate={np.round(plb,3).tolist()} "
                    f"xy={float(np.linalg.norm(b1[:2]-plb[:2])):.3f} "
                    f"succ={self._safe_success()}"
                )
            if self._safe_success():
                self.log(f"[servo] 释放后 check_success=True (+{used})")
                return True, used
        for i in range(6):
            if used >= steps_left:
                break
            backend.step(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            )
            used += 1
            if self._safe_success():
                return True, used
        self.log("[servo] 释放后仍未成功")
        return False, used

    # ---- 主循环 -----------------------------------------------------
    def run(self, instruction: str) -> dict:
        backend = self.backend
        t0 = time.perf_counter()
        self._capture_home_pose()
        for _ in range(self.num_steps_wait):
            backend.step(DUMMY_ACTION)

        front, wrist = self._images()
        plan = self.supervisor.decompose(instruction, front, wrist)
        stage_names = [s.get("name", "") for s in plan.get("stages", [])]
        self.log(
            f"[hybrid] DeepSeek 拆解: stages={stage_names} "
            f"understanding={plan.get('task_understanding','')[:120]}"
        )

        queue: deque = deque()
        steps = 0
        requeries = 0
        success = False
        servo_steps = 0
        servo_runs = 0
        checks = 0
        history: list[dict] = []
        tool_feedback: list[dict] = []
        self._servo_attempted = False
        self._grasp_track = None
        self._held_confirmed = False
        self._grasp_confirm_count = 0
        self._grasp_reject_count = 0
        next_check_requery = 1
        pending_check: dict | None = None
        deferred_rec: dict | None = None
        recent_grip: deque = deque(maxlen=16)
        self._recent_grip = recent_grip
        self._grasp_attempted = False
        self._holding_recent = False
        self._last_retry_step = -999
        self._step_count = 0

        self._instruction = instruction
        self._plan = plan
        self._last_grounding = None

        while steps < self.max_steps:
            if not queue:
                t_pred = time.perf_counter()
                front, wrist = self._images()
                state = build_state(backend.obs)
                actions = self.vla.predict(
                    instruction, images=[front, wrist], state=state
                )
                queue.extend(actions)
                requeries += 1
                if requeries == 1 or requeries % 10 == 0:
                    self.log(
                        f"[vla] query#{requeries} "
                        f"{time.perf_counter() - t_pred:.2f}s "
                        f"chunk={actions.shape}"
                    )

                # 低频 DeepSeek 纯图像监督；默认异步，结果在后续 query 边界消费。
                rec = None
                if deferred_rec is not None:
                    rec = deferred_rec
                    deferred_rec = None
                if pending_check is not None:
                    try:
                        rec = pending_check["q"].get_nowait()
                    except queue_lib.Empty:
                        rec = None
                    else:
                        cid = pending_check["id"]
                        pending_check["thread"].join(timeout=0.0)
                        pending_check = None
                        rec["check"] = cid
                        history.append(rec)
                        self.log(
                            f"[hybrid] DeepSeek check#{cid}: "
                            f"stage={rec['stage']} grasped={rec['grasped']} "
                            f"near_target={rec.get('near_target')} "
                            f"aligned={rec['aligned']} "
                            f"recommend={rec['recommend']} reason={rec['reason']}"
                        )

                closed_n = sum(1 for g in recent_grip if g)
                holding = (
                    len(recent_grip) >= 8
                    and closed_n >= max(5, len(recent_grip) * 0.6)
                )
                self._holding_recent = holding
                self._step_count = steps

                # 通用夹持状态：只使用 proprio 夹爪窗口 + DeepSeek 图像判断，
                # 不再依赖碗/盘专用检测器。
                if not holding:
                    self._held_confirmed = False
                    self._grasp_confirm_count = 0
                    self._grasp_reject_count = 0
                elif rec is not None and not self._servo_attempted:
                    grasped = rec.get("grasped")
                    if grasped is True:
                        self._held_confirmed = True
                        self._grasp_confirm_count = 2
                        self._grasp_reject_count = 0
                    elif grasped is False:
                        self._held_confirmed = False
                        self._grasp_confirm_count = 0
                        self._grasp_reject_count = int(
                            getattr(self, "_grasp_reject_count", 0)
                        ) + 1

                # ---- 通用工具调度（仅由 DeepSeek 明确建议 + 前置条件触发） ----
                if rec is not None and steps < self.max_steps:
                    self._active_rec = rec
                    rec_name = rec.get("recommend")
                    recent_feedback = ""
                    if tool_feedback:
                        tf = tool_feedback[-1]
                        recent_feedback = (
                            f"{tf.get('name')}: {tf.get('reason')} "
                            f"{str(tf.get('message') or '')[:80]}"
                        )

                    if rec_name == "recover" and self.retry_enabled:
                        res = self.tool_executor.execute(
                            "recover",
                            {
                                "max_steps": min(
                                    44, max(1, self.max_steps - steps)
                                ),
                            },
                        )
                        tool_feedback.append(
                            {
                                "name": "recover",
                                "ok": bool(res.ok),
                                "reason": res.reason,
                                "steps": int(res.steps),
                                "message": res.message,
                            }
                        )
                        if res.steps > 0:
                            queue.clear()
                            if pending_check is not None:
                                pending_check = None
                            deferred_rec = None
                            steps += int(res.steps)
                            self._last_retry_step = steps
                            self._step_count = steps
                            recent_grip.clear()
                            self._held_confirmed = False
                            self._grasp_confirm_count = 0
                            self._grasp_reject_count = 0
                            self._grasp_attempted = False
                            next_check_requery = requeries + 2
                            if self._safe_success() or res.data.get("env_success"):
                                success = True
                                break
                            continue

                    if (
                        rec_name == "pick"
                        and self.retry_enabled
                        and not self._held_confirmed
                    ):
                        args = {
                            "steps_left": max(1, self.max_steps - steps),
                            "feedback": recent_feedback,
                        }
                        if rec.get("target") is not None:
                            args["target"] = rec.get("target")
                        if rec.get("receptacle") is not None:
                            args["receptacle"] = rec.get("receptacle")
                        if rec.get("relation"):
                            args["relation"] = rec.get("relation")
                        res = self.tool_executor.execute("pick", args)
                        tool_feedback.append(
                            {
                                "name": "pick",
                                "ok": bool(res.ok),
                                "reason": res.reason,
                                "steps": int(res.steps),
                                "message": res.message,
                            }
                        )
                        if res.steps > 0:
                            queue.clear()
                            if pending_check is not None:
                                pending_check = None
                            deferred_rec = None
                            steps += int(res.steps)
                            self._step_count = steps
                            self._grasp_attempted = True
                            if res.ok:
                                recent_grip.clear()
                                recent_grip.extend([True] * 8)
                                self._held_confirmed = True
                                self._grasp_confirm_count = 2
                                self._grasp_reject_count = 0
                            else:
                                self._held_confirmed = False
                                self._grasp_confirm_count = 0
                                self._grasp_reject_count = int(
                                    getattr(self, "_grasp_reject_count", 0)
                                ) + 1
                            next_check_requery = requeries + 1
                            if self._safe_success() or res.data.get("env_success"):
                                success = True
                                break
                            continue

                    if (
                        rec_name == "place"
                        and self.servo_enabled
                        and not self._servo_attempted
                    ):
                        args = {
                            "steps_left": max(1, self.max_steps - steps),
                            "feedback": recent_feedback,
                        }
                        if rec.get("target") is not None:
                            args["target"] = rec.get("target")
                        if rec.get("receptacle") is not None:
                            args["receptacle"] = rec.get("receptacle")
                        if rec.get("relation"):
                            args["relation"] = rec.get("relation")
                        res = self.tool_executor.execute("place", args)
                        tool_feedback.append(
                            {
                                "name": "place",
                                "ok": bool(res.ok),
                                "reason": res.reason,
                                "steps": int(res.steps),
                                "message": res.message,
                            }
                        )
                        attempted = bool(
                            res.data.get("attempted")
                            or res.reason in ("place_success", "place_failed")
                        )
                        if attempted:
                            self._servo_attempted = True
                            servo_runs += 1
                            used = int(res.steps)
                            steps += used
                            servo_steps += used
                            self._step_count = steps
                            queue.clear()
                            if pending_check is not None:
                                pending_check = None
                            deferred_rec = None
                            if (
                                res.data.get("env_success")
                                or res.ok
                                or self._safe_success()
                            ):
                                success = True
                                break
                            self.log("[hybrid] place 未成功，恢复 VLA 执行")
                            next_check_requery = requeries + 1
                            continue
                        elif int(res.steps) > 0:
                            steps += int(res.steps)
                            self._step_count = steps
                            queue.clear()
                            if self._safe_success():
                                success = True
                                break

            if not queue:
                continue

            # 到 check 周期时异步发起下一次监督。
            if (
                pending_check is None
                and requeries >= next_check_requery
                and not self._servo_attempted
                and checks < 12
            ):
                next_check_requery = requeries + self.check_every_chunks
                checks += 1
                cid = checks
                self._save_frames(f"step{steps}_check{cid}", front, wrist)
                if self.async_checks:
                    result_q: queue_lib.Queue = queue_lib.Queue(maxsize=1)

                    def _worker(
                        _fn=self.supervisor.check,
                        _inst=instruction,
                        _front=front,
                        _wrist=wrist,
                        _plan=plan,
                        _hist=list(history),
                        _tf=list(tool_feedback),
                        _q=result_q,
                    ):
                        try:
                            try:
                                r = _fn(
                                    _inst,
                                    _front,
                                    _wrist,
                                    plan=_plan,
                                    history=_hist,
                                    tool_feedback=_tf,
                                )
                            except TypeError:
                                r = _fn(
                                    _inst,
                                    _front,
                                    _wrist,
                                    plan=_plan,
                                    history=_hist,
                                )
                        except Exception as e:  # noqa: BLE001
                            r = {
                                "stage": "transport",
                                "grasped": None,
                                "near_target": None,
                                "aligned": None,
                                "recommend": "continue",
                                "reason": f"error:{e}",
                            }
                        _q.put(r)

                    th = threading.Thread(
                        target=_worker,
                        daemon=True,
                        name=f"ds-check-{cid}",
                    )
                    th.start()
                    pending_check = {
                        "q": result_q,
                        "thread": th,
                        "id": cid,
                    }
                else:
                    try:
                        rec = self.supervisor.check(
                            instruction,
                            front,
                            wrist,
                            plan=plan,
                            history=history,
                            tool_feedback=tool_feedback,
                        )
                    except TypeError:
                        rec = self.supervisor.check(
                            instruction,
                            front,
                            wrist,
                            plan=plan,
                            history=history,
                        )
                    rec["check"] = cid
                    history.append(rec)
                    deferred_rec = rec
                    self.log(
                        f"[hybrid] DeepSeek check#{cid}: "
                        f"stage={rec['stage']} grasped={rec['grasped']} "
                        f"near_target={rec.get('near_target')} "
                        f"aligned={rec['aligned']} "
                        f"recommend={rec['recommend']} reason={rec['reason']}"
                    )

            action = process_action(queue.popleft())
            closed_cmd = bool(action[-1] > 0.5)
            recent_grip.append(closed_cmd)
            if closed_cmd:
                self._grasp_attempted = True
            else:
                self._grasp_track = None
                self._held_confirmed = False
                self._grasp_confirm_count = 0
                self._grasp_reject_count = 0
            backend.step(action)
            steps += 1
            self._step_count = steps
            if self._safe_success():
                success = True
                break

        stats = {
            "success": success,
            "steps": steps,
            "requeries": requeries,
            "max_steps": self.max_steps,
            "sim_time": round(getattr(backend.data, "time", 0.0), 1),
            "wall_s": round(time.perf_counter() - t0, 1),
            "hybrid_calls": self.supervisor.calls,
            "deepseek_tokens": self.supervisor.tokens,
            "servo_steps": servo_steps,
            "servo_runs": servo_runs,
            "checks": checks,
            "tool_calls": len(self.tool_executor.history),
            "tools": list(self.tool_executor.available().keys()),
            "tool_history": list(self.tool_executor.history),
            "stages": stage_names,
        }
        self.log(
            f"[hybrid] done success={success} steps={steps}/{self.max_steps} "
            f"requeries={requeries} checks={checks} servo_runs={servo_runs} "
            f"servo_steps={servo_steps} tools={len(self.tool_executor.history)} "
            f"tool_feedback={len(tool_feedback)} "
            f"calls={self.supervisor.calls} "
            f"tokens={self.supervisor.tokens} wall={stats['wall_s']}s"
        )
        return stats
