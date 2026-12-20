"""LIBERO 探针 4：抓取参数扫描（高度 × 水平偏移），找出生碗的可行抓法。"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.abspath("src"))

import numpy as np  # noqa: E402

from ai_robot.libero.backend import LiberoBackend  # noqa: E402
from ai_robot.libero.controller import LiberoController  # noqa: E402
from ai_robot.skills.ik import top_down_quat  # noqa: E402

OBJ = "akita_black_bowl_1_main"
ZS = [0.905, 0.915, 0.925, 0.935]
OFFS = [(0.0, 0.0), (0.0, 0.045), (0.045, 0.0), (0.0, -0.045)]

backend = LiberoBackend("libero_spatial", 0, 0)
ctrl = LiberoController(backend)
spec = backend.spec

print(f"{'z':>6} {'offset':>14} | {'reach':>6} {'grip':>6} {'lift_ok':>8} {'bowl_z':>8}")
for z in ZS:
    for dx, dy in OFFS:
        backend.reset(0)
        ctrl.reset()
        body = spec.object_body("akita_black_bowl_1")
        c = backend.get_body_pos(body)
        tgt = np.array([c[0] + dx, c[1] + dy, z])
        # 1) 下压
        reach = ctrl.move_to_pose(
            [tgt[0], tgt[1], z + 0.10], top_down_quat(0.0), gripper=1.0, timeout=6.0
        )
        reach = reach and ctrl.move_to_pose(tgt, top_down_quat(0.0), timeout=5.0)
        p, _ = ctrl.tcp_pose()
        # 2) 闭合
        ctrl.set_gripper(0.0, timeout=1.5)
        grip = ctrl.gripper.value
        # 3) 抬升
        ctrl.move_to_pose(
            [tgt[0], tgt[1], 1.06], top_down_quat(0.0), timeout=5.0, pos_tol=0.03
        )
        bowl = backend.get_body_pos(body)
        lift_ok = bowl[2] > c[2] + 0.03
        print(
            f"{z:6.3f} ({dx:+.3f},{dy:+.3f}) | {str(reach):>6} {grip:6.0f} "
            f"{str(lift_ok):>8} {bowl[2]:8.3f}"
            f"   tcp_z={p[2]:.3f}"
        )
        if lift_ok:
            print("    ^ 可行！")

backend.close()
print("SWEEP DONE")
