"""脚本化 runner（P1）：不接 LLM，用现有技能层验证 op -> LIBERO 动作映射。

用法::

    .venv-libero/bin/python -m ai_robot.libero.scripted --suite libero_spatial --task 0
    .venv-libero/bin/python -m ai_robot.libero.scripted \\
        --suite libero_spatial --task 0 --episode 1 \\
        --object akita_black_bowl_1 --target plate_1 \\
        --video artifacts/libero_p1.mp4

成功判定用 LIBERO 官方 ``check_success()``。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..skills.pick_place import PickPlaceSkill
from .backend import LiberoBackend
from .controller import LiberoController


def main() -> int:
    ap = argparse.ArgumentParser(description="LIBERO 脚本化抓放（P1）")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--episode", type=int, default=0, help="初始状态索引")
    ap.add_argument("--object", default=None, help="默认取 bddl 的 goal 物体")
    ap.add_argument("--target", default=None, help="默认取 bddl 的 goal 目标")
    ap.add_argument("--yaw", type=float, default=0.0, help="抓取偏航角（弧度）")
    ap.add_argument("--settle", type=float, default=1.0, help="放置后稳定秒数")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/libero_p1"))
    ap.add_argument("--no-snapshots", action="store_true")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--video-fps", type=int, default=10)
    ap.add_argument("--video-view", choices=["both", "front", "wrist"], default="both")
    args = ap.parse_args()

    backend = LiberoBackend(args.suite, args.task, args.episode)
    ctrl = LiberoController(backend)
    spec = backend.spec
    assert spec is not None

    obj = args.object or backend.bddl.goal_object
    tgt = args.target or backend.bddl.goal_target
    print(f"[task] {backend.name}")
    print(f"[goal] {backend.instruction}")
    print(f"[spec] table_z={spec.table_top_z:.3f} objects={list(spec.objects)}")
    print(f"       receptacles={list(spec.receptacles)}")
    print(f"[plan] pick {obj!r} -> place on {tgt!r} (yaw={args.yaw})")

    # 初始真值
    body = spec.object_body(obj)
    pos0 = backend.get_body_pos(body)
    print(f"[init] {body} pos={np.round(pos0, 3).tolist()} "
          f"success={backend.check_success()}")

    # 录像
    recorder = None
    next_frame = [0.0]
    if args.video:
        from ..sim.video import VideoRecorder, annotate, side_by_side

        recorder = VideoRecorder(args.video, fps=args.video_fps)

        def capture(phase: str) -> None:
            caption = f"{phase} | t={backend.data.time:.2f}s"
            front = backend.render(width=640, height=480, camera="front")
            wrist = backend.render(width=640, height=480, camera="wrist")
            if args.video_view == "both":
                frame = side_by_side(front, wrist, caption)
            elif args.video_view == "front":
                frame = annotate(front, caption=caption)
            else:
                frame = annotate(wrist, caption=caption)
            recorder.write(frame)

        def on_tick(_ctrl) -> None:
            if backend.data.time + 1e-9 >= next_frame[0]:
                capture(phase_name[0])
                next_frame[0] += 1.0 / args.video_fps

        ctrl.on_tick = on_tick
        capture("start")
    else:
        def on_tick(_ctrl) -> None:
            pass

        ctrl.on_tick = on_tick

    phase_name = ["start"]

    def on_event(phase: str) -> None:
        phase_name[0] = phase
        tcp, _ = ctrl.tcp_pose()
        z = backend.get_body_pos(body)[2]
        print(f"  [{phase}] t={backend.data.time:.2f}s "
              f"tcp={np.round(tcp, 3).tolist()} obj_z={z:.3f} "
              f"grip={ctrl.gripper.value:.0f}")

    skill = PickPlaceSkill(ctrl, spec=spec, on_event=on_event)

    t_wall = time.perf_counter()
    ok = skill.pick_and_place(yaw=args.yaw, block=obj, bin=tgt)
    skill_ok = bool(ok)

    # 放置后稳定一下再判定
    ctrl.set_gripper(1.0, wait=False)
    ctrl.run_for(args.settle)
    wall = time.perf_counter() - t_wall

    pos1 = backend.get_body_pos(body)
    success = backend.check_success()
    in_target = spec.object_in_receptacle(pos1, tgt)

    if recorder is not None:
        capture("done")
        recorder.close()

    print("\n=== 结果 ===")
    print(f"  技能返回 ok      : {skill_ok}")
    print(f"  LIBERO check_success: {success}")
    print(f"  几何判定 in_target : {in_target}")
    print(f"  物体 {body}:")
    print(f"    起点 {np.round(pos0, 3).tolist()}")
    print(f"    终点 {np.round(pos1, 3).tolist()}")
    print(f"  仿真时间 {backend.data.time:.2f}s | 墙钟 {wall:.2f}s "
          f"| 控制步 {ctrl.ticks}")
    if recorder is not None:
        print(f"  视频: {recorder.path} | frames={recorder.frames}")

    backend.close()
    return 0 if (skill_ok and success) else 1


if __name__ == "__main__":
    raise SystemExit(main())
