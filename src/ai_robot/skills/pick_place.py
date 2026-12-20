"""M2 抓放技能：pick / place / pick_and_place，以及命令行入口。

用法:
    python -m ai_robot.skills.pick_place --cmd "把方块放进箱子"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ..sim.env import PROJECT_ROOT, PandaSim
from ..sim.scene import (
    BIN_HALF,
    BIN_WALL,
    BIN_SPECS,
    BLOCK_SPECS,
    DEFAULT_BIN,
    DEFAULT_BLOCK,
    DEFAULT_SPEC,
    TABLE_TOP_Z,
    bin_center_xy,
    block_body_name,
    build_task_model,
    resolve_bin_name,
    resolve_block_name,
)
from ..sim.spec import SceneSpec
from .controller import SkillController
from .ik import mat_to_quat, top_down_quat

# 几何常量
LIFT_Z = TABLE_TOP_Z + 0.20   # 搬运高度（TCP z ≈ 0.42）
PLACE_Z = TABLE_TOP_Z + 0.09  # 释放高度（TCP z ≈ 0.31，略高于箱沿）
APPROACH_DZ = 0.10            # 抓取前在方块上方 10cm
# 路点连续通过（blend）：进入容差圈后不等待完全停稳，直接切下一目标
BLEND_TOL = 0.018
BLEND_ROT_TOL = 0.05
PICK_SETTLE_WAIT = 0.15       # 夹爪闭合后让接触稳定的短暂等待
PLACE_RELEASE_WAIT = 0.25     # 松开后等待手指离开方块，随后边抬升边继续张开


def cube_in_bin(
    sim: PandaSim,
    block: str = DEFAULT_BLOCK,
    bin_name: str = DEFAULT_BIN,
    *,
    spec: SceneSpec | None = None,
) -> bool:
    """判断指定物体是否落在指定目标内/上（默认红方块 / 蓝箱）。"""
    spec = spec or DEFAULT_SPEC
    block = spec.resolve_object(block)
    bin_name = spec.resolve_receptacle(bin_name)
    cube = sim.get_body_pos(spec.object_body(block))
    return spec.object_in_receptacle(cube, bin_name)


def block_bin_name(
    sim: PandaSim, block: str = DEFAULT_BLOCK, *, spec: SceneSpec | None = None
) -> str | None:
    """返回物体当前所在的目标名；不在任何目标内返回 None。"""
    spec = spec or DEFAULT_SPEC
    for bin_name in spec.receptacles:
        if cube_in_bin(sim, block=block, bin_name=bin_name, spec=spec):
            return bin_name
    return None


class PickPlaceSkill:
    """抓放技能序列（每个阶段都是平滑运动，可被新目标打断重规划）。"""

    def __init__(
        self,
        controller: SkillController,
        *,
        spec: SceneSpec | None = None,
        on_event=None,
    ):
        self.c = controller
        # 优先用显式传入的 spec，其次用 controller 携带的（LIBERO 后端），
        # 最后回落到原 M2 场景 —— 保证不传时行为与重构前一致。
        self.spec = spec or getattr(controller, "spec", None) or DEFAULT_SPEC
        # 最近阶段/失败原因：executor 抛错时带给模型定位（A：失败信息带阶段）
        self.last_stage = "idle"
        self.last_error = ""
        _cb = on_event or (lambda phase: None)

        def _track(phase: str) -> None:
            self.last_stage = phase
            _cb(phase)

        self.on_event = _track
        # 抓取时的撚取偏移（世界系 xy 向量）：宽物体挂在 TCP 一侧，
        # 放置时需反向补偿，否则落点偏离目标中心（LIBERO 的 On 要求 <0.03m）。
        self._held_offset = np.zeros(2)

    # ---- 抓取 -----------------------------------------------------
    def _pick_attempt(
        self, yaw: float, lift: bool, block: str = DEFAULT_BLOCK
    ) -> bool:
        c = self.c
        spec = self.spec
        self.last_error = ""
        block = spec.resolve_object(block)
        obj_spec = spec.object_spec(block)
        cube = c.sim.get_body_pos(spec.object_body(block))
        quat = top_down_quat(yaw)
        # 宽物体（如碗、盘）比夹爪开口宽，需沿手指分离轴偏移做“边缘捏取”：
        # 一指伸进腔内、一指在外壁。yaw=0 时手指分离轴 = 世界 y。
        off = float(getattr(obj_spec, "grasp_offset", 0.0) or 0.0)
        if off:
            dir_finger = np.array([-np.sin(yaw), np.cos(yaw)])
            grasp_xy = cube[:2] + off * dir_finger
        else:
            grasp_xy = np.asarray(cube[:2], dtype=float)
        self._last_grasp_offset = grasp_xy - np.asarray(cube[:2], dtype=float)
        grasp_z = spec.grasp_z(block)
        above_cube = np.array([grasp_xy[0], grasp_xy[1], spec.approach_z(block)])
        target = np.array([grasp_xy[0], grasp_xy[1], grasp_z])

        # 若刚在同一个物体处松开（例如连续搬运到 4 个方位），
        # 夹爪已经包围物体：直接闭合重抓，跳过“抬到上方再下降”。
        tcp, _ = c.tcp_pose()
        near_xy = float(np.linalg.norm(tcp[:2] - grasp_xy)) < 0.03
        near_z = grasp_z - 0.015 <= float(tcp[2]) <= grasp_z + 0.05
        gripper_open = float(c.gripper.value) / 255.0
        already_at_cube = bool(
            near_xy and near_z and gripper_open > 0.35
        )

        if not already_at_cube:
            # 上方 -> 下降 连续通过，避免在“正上方”完全停一次
            if not c.move_to_pose(
                above_cube,
                quat,
                gripper=1.0,
                blend_tol=0.012,
                blend_rot_tol=BLEND_ROT_TOL,
            ):
                self.last_error = (
                    "move_to(物体上方)未达容差（目标点可能不可达/运动受限）"
                )
                return False
            self.on_event("pick_above_cube")
            if getattr(obj_spec, "grasp_z", None) is not None:
                # 地面场景（物体带绝对 grasp_z）：approach 是 blend 进圈即返
                # （带残速），直接下降会 xy 漂移刮到物体顶；停稳再降。
                # 桌面路径（grasp_z=None）不进此分支，行为逐字不变。
                c.wait(0.2)
            if not c.move_to_pose(target, quat) and not c.move_to_pose(
                target, quat, rot_tol=0.12, pos_tol=0.02
            ):
                # 下降受阻（碰壁/贴地）：若卡住的位置手指已覆盖物体
                # 高度范围，就继续闭合（真夹不住会被下方 cube_z 校验拦住），
                # 否则报不可达。
                tcp, _ = c.tcp_pose()
                finger_mid = float(tcp[2]) - 0.02
                if abs(finger_mid - float(cube[2])) > 0.045:
                    self.last_error = (
                        "move_to(抓取点下降)未达容差（可能碰撞/限位/贴地）"
                    )
                    return False
        self.on_event("pick_descend")
        c.set_gripper(0.0)
        c.wait(PICK_SETTLE_WAIT)
        self.on_event("pick_close")

        if lift:
            # 提前退出抬升，若后面还有搬运/放置，速度直接衔接到下一目标；
            # 若没有后续动作，smoother 的目标仍是 above_cube，会继续平滑升到位。
            if not c.move_to_pose(
                above_cube,
                quat,
                blend_tol=BLEND_TOL,
                blend_rot_tol=BLEND_ROT_TOL,
            ):
                self.last_error = "move_to(抬升)未达容差"
                return False
            self.on_event("pick_lift")
            cube_now = c.sim.get_body_pos(spec.object_body(block))
            if cube_now[2] < cube[2] + 0.03:
                print(
                    f"[warn] 抓取 {block} 可能失败: cube_z={cube_now[2]:.3f} "
                    f"(期望 > {cube[2] + 0.03:.3f})"
                )
                self.last_error = "夹取后物体未随夹爪抬升（可能没抓稳/滑落）"
                return False
        return True

    def pick(
        self,
        *,
        yaw: float = 0.0,
        lift: bool = True,
        block: str = DEFAULT_BLOCK,
    ) -> bool:
        block = self.spec.resolve_object(block)
        try:
            if self._pick_attempt(yaw, lift, block):
                self._held_offset = np.asarray(
                    getattr(self, "_last_grasp_offset", np.zeros(2)), dtype=float
                ).copy()
                return True
        except RuntimeError as e:
            print(f"[warn] pick {block} 尝试失败: {e}")
        # 回退：回到安全 home 位姿后旋转 90° 再抓
        # （避免张开的夹爪与箱壁干涉，也避免 IK 陷入局部极小）
        alt = yaw + float(np.pi) / 2.0
        print(f"[warn] pick {block} 失败，回 home 后旋转 90° 重试 (yaw={alt:.2f})")
        self.c.go_home()
        try:
            if self._pick_attempt(alt, lift, block):
                return True
        except RuntimeError as e:
            print(f"[warn] pick {block} 旋转重试失败: {e}")
        return False

    # ---- 放置 -----------------------------------------------------
    def place(
        self, *, yaw: float = 0.0, bin: str = DEFAULT_BIN
    ) -> bool:
        c = self.c
        spec = self.spec
        self.last_error = ""
        bin = spec.resolve_receptacle(bin)
        bx, by = spec.receptacle_center(bin)
        # 反向补偿撚取偏移：物体中心 ≈ TCP - offset
        bx = bx + float(self._held_offset[0])
        by = by + float(self._held_offset[1])
        quat = top_down_quat(yaw)
        above_bin = np.array([bx, by, spec.lift_z()])
        # 地面场景：夹持的长物体垂在手指下方，按普通 place_z 释放会
        # 物体底先撞地/撞篮沿（实测卡在 z=0.14）；抬高 10cm 再松手。
        rel_z = spec.place_z(bin) + (0.10 if getattr(spec, "ground", False) else 0.0)
        release = np.array([bx, by, rel_z])

        # 箱上方 -> 释放点 连续通过（进入容差圈即开始下降/释放）
        if not c.move_to_pose(
            above_bin,
            quat,
            blend_tol=BLEND_TOL,
            blend_rot_tol=BLEND_ROT_TOL,
        ):
            self.last_error = (
                "move_to(目标上方)未达容差（目标点可能不可达，"
                "如贴近机器人本体/超出运动范围）"
            )
            return False
        self.on_event("place_above_bin")
        if getattr(spec, "ground", False):
            # 上方点是 blend 进圈即返（带残速）：停稳再下降，
            # 否则手指水平漂移碰飞轻篮（实测 basket 被推 5~11cm）
            c.wait(0.2)
        if not c.move_to_pose(release, quat) and not c.move_to_pose(
            release, quat, rot_tol=0.12, pos_tol=0.02
        ):
            # 低矮释放点（如地面场景）同贴地抓取：放宽容差重试一次
            self.last_error = "move_to(释放点下降)未达容差（可能碰撞/限位）"
            return False
        self.on_event("place_descend")
        if getattr(spec, "ground", False):
            # 下降是进圈即返（带残速）：停稳再松手，保证落点精度
            #（LIBERO 的 In region 水平容差仅 ~1cm）
            c.wait(0.2)
        # 先让夹爪开始张开，短暂等待方块脱离后立刻抬升，
        # 手指继续张开与抬升同时进行（不再等完整张开 + 0.45s）。
        c.set_gripper(1.0, wait=False)
        c.wait(PLACE_RELEASE_WAIT)
        self.on_event("place_open")
        self._held_offset = np.zeros(2)  # 已释放，后续 place 视为无偏移
        if not c.move_to_pose(
            above_bin,
            quat,
            blend_tol=BLEND_TOL,
            blend_rot_tol=BLEND_ROT_TOL,
        ):
            self.last_error = "move_to(撤离抬升)未达容差"
            return False
        self.on_event("place_retreat")
        return True

    # ---- 翻面 / 原地旋转 180° -------------------------------------
    def flip(
        self, *, yaw: float = 0.0, block: str = DEFAULT_BLOCK
    ) -> bool:
        """抓起方块并抬到搬运高度，原地平滑旋转 180°；完成后仍夹持方块。

        若方块已在夹爪中则跳过抓取直接旋转（兼容先 pick 再 flip）。
        对无标记对称立方体，这相当于翻面/转向。
        """
        c = self.c
        spec = self.spec
        block = spec.resolve_object(block)
        cube = c.sim.get_body_pos(spec.object_body(block))
        tcp, R = c.tcp_pose()
        holding = bool(
            np.linalg.norm(cube - tcp) < 0.06
            and float(cube[2]) > spec.table_top_z + 0.06
        )
        if not holding:
            if not self.pick(yaw=yaw, block=block):
                return False
            tcp, R = c.tcp_pose()

        z = max(float(tcp[2]), spec.lift_z())
        pos = np.array([float(tcp[0]), float(tcp[1]), z])
        q_keep = mat_to_quat(R)
        Rz180 = np.diag([-1.0, -1.0, 1.0])
        q_flip = mat_to_quat(Rz180 @ R)

        if not c.move_to_pose(pos, q_keep):
            return False
        self.on_event("flip_lift")
        if not c.move_to_pose(pos, q_flip):
            return False
        cube_now = c.sim.get_body_pos(spec.object_body(block))
        if float(cube_now[2]) < z - 0.08:
            print(
                f"[warn] 翻面后 {block} 未保持夹持: cube_z={cube_now[2]:.3f} "
                f"(tcp_z={z:.3f})"
            )
            return False
        self.on_event("flip_done")
        return True

    # ---- 完整抓放 -------------------------------------------------
    def pick_and_place(
        self,
        *,
        yaw: float = 0.0,
        block: str = DEFAULT_BLOCK,
        bin: str = DEFAULT_BIN,
    ) -> bool:
        block = self.spec.resolve_object(block)
        bin = self.spec.resolve_receptacle(bin)
        if not self.pick(yaw=yaw, block=block):
            return False
        return self.place(yaw=yaw, bin=bin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI_Robot M2: pick & place skill"
    )
    parser.add_argument(
        "--cmd", default="把方块放进箱子", help="自然语言指令（规则解析）"
    )
    parser.add_argument(
        "--skill",
        choices=["auto", "pick_place", "pick", "home"],
        default="auto",
    )
    parser.add_argument(
        "--object",
        default=DEFAULT_BLOCK,
        help="要抓取的方块（默认 red_block）",
    )
    parser.add_argument(
        "--bin",
        default=DEFAULT_BIN,
        help="放置目标箱（默认 blue_bin）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "m2_run",
    )
    parser.add_argument("--no-snapshots", action="store_true")
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="录成 MP4 的路径，如 artifacts/m2_pick_place.mp4",
    )
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument(
        "--video-view",
        choices=["both", "front", "wrist"],
        default="both",
    )
    args = parser.parse_args()

    from ..planner.commands import parse_command

    command = parse_command(args.cmd)
    skill = args.skill if args.skill != "auto" else command.kind
    object_name = resolve_block_name(args.object)
    bin_name = resolve_bin_name(args.bin)
    print(
        f"指令: {args.cmd!r} -> 技能: {skill} | "
        f"object={object_name} bin={bin_name}"
    )

    model = build_task_model()
    with PandaSim(model=model) as sim:
        ctrl = SkillController(sim)
        phase_name = ["start"]
        recorder = None

        if args.video:
            from ..sim.video import VideoRecorder, annotate, side_by_side

            recorder = VideoRecorder(args.video, fps=args.video_fps)

            def capture() -> None:
                caption = (
                    f"{phase_name[0]} | t={sim.data.time:.2f}s"
                )
                if args.video_view == "both":
                    frame = side_by_side(
                        sim.render(width=640, height=480, camera="front"),
                        sim.render(width=640, height=480, camera="wrist"),
                        caption,
                    )
                elif args.video_view == "front":
                    frame = annotate(
                        sim.render(width=640, height=480, camera="front"),
                        caption=caption,
                    )
                else:
                    frame = annotate(
                        sim.render(width=640, height=480, camera="wrist"),
                        caption=caption,
                    )
                recorder.write(frame)

            next_t = [1.0 / args.video_fps]

            def on_tick(_ctrl) -> None:
                if sim.data.time + 1e-9 >= next_t[0]:
                    capture()
                    next_t[0] += 1.0 / args.video_fps

            ctrl.on_tick = on_tick
            capture()  # t=0 初始帧

        def on_event(phase: str) -> None:
            phase_name[0] = phase
            print(
                f"  [{phase}] t={sim.data.time:.2f}s "
                f"tcp={ctrl.tcp_pose()[0].round(3).tolist()}"
            )
            if args.no_snapshots:
                return
            img = sim.render(width=640, height=480, camera="front")
            args.out_dir.mkdir(parents=True, exist_ok=True)
            path = args.out_dir / f"{phase}.png"
            Image.fromarray(img).save(path)

        runner = PickPlaceSkill(ctrl, on_event=on_event)
        if skill == "home":
            ok = ctrl.go_home()
        elif skill == "pick":
            ok = runner.pick(block=object_name)
        else:
            ok = runner.pick_and_place(block=object_name, bin=bin_name)

        ctrl.wait(0.3)
        if recorder is not None:
            recorder.write(
                side_by_side(
                    sim.render(width=640, height=480, camera="front"),
                    sim.render(width=640, height=480, camera="wrist"),
                    f"done | t={sim.data.time:.2f}s",
                )
                if args.video_view == "both"
                else annotate(
                    sim.render(
                        width=640,
                        height=480,
                        camera="front" if args.video_view == "front" else "wrist",
                    ),
                    caption=f"done | t={sim.data.time:.2f}s",
                )
            )
            recorder.close()
        state = sim.get_state()
        inside = cube_in_bin(sim, block=object_name, bin_name=bin_name)
        if skill == "pick_place":
            final_ok = bool(ok and inside)
        else:
            final_ok = bool(ok)

        print(
            f"结果: ok={final_ok} | cube_in_bin={inside} | "
            f"sim_time={state['time']:.2f}s | "
            f"cube_pos={state['cube_pos'].round(4).tolist()}"
        )
        if recorder is not None:
            print(
                f"视频: {recorder.path} | frames={recorder.frames} "
                f"| {recorder.fps}fps | 时长≈{state['time']:.2f}s"
            )
        if not final_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
