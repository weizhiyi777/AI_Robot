"""跟踪 EEF/目标物/gripper 全程轨迹，定位失败阶段."""
import sys
sys.path.insert(0, "/root/Code/AI_Robot/src")
import numpy as np
from collections import deque

from ai_robot.libero import compat
compat.bootstrap_gl(); compat.ensure_torch()
from ai_robot.libero.backend import LiberoBackend
from ai_robot.vla import OpenVLAOFT
from ai_robot.vla.predictor import build_state, process_action
from ai_robot.skills.vla_skill import DUMMY_ACTION

b = LiberoBackend("libero_spatial", 0, 0, width=256, height=256)
vla = OpenVLAOFT()
instr = b.instruction
print("goal:", instr, flush=True)
print("obs keys:", sorted(b.obs.keys()), flush=True)

for _ in range(10):
    b.step(DUMMY_ACTION)

eef0 = np.asarray(b.obs["robot0_eef_pos"]).copy()
q = deque()
close_events = 0
was_open = True
for i in range(220):
    if not q:
        imgs = [b.render(256, 256, c) for c in ("front", "wrist")]
        st = build_state(b.obs)
        q.extend(vla.predict(instr, imgs, st))
    a = process_action(q.popleft())
    b.step(a)
    g = np.asarray(b.obs["robot0_gripper_qpos"])
    is_open = g[0] > 0.03
    if was_open and not is_open:
        close_events += 1
        print("GRIP_CLOSE@step", i, "eef:", np.round(np.asarray(b.obs["robot0_eef_pos"]), 3), flush=True)
    was_open = is_open
    if i in (10, 40, 80, 150):
        from PIL import Image
        for cam, tag in (("front", "agent"), ("wrist", "wrist")):
            Image.fromarray(b.render(256, 256, cam)).save("/hy-tmp/spatial_t%03d_%s.png" % (i, tag))
    if i % 20 == 0 or i == 219:
        eef = np.asarray(b.obs["robot0_eef_pos"])
        succ = b.check_success()
        bowl = np.asarray(b.obs.get("akita_black_bowl_1_pos", [np.nan]*3))
        plate = np.asarray(b.obs.get("plate_1_pos", [np.nan]*3))
        print("t=%03d eef:" % i, np.round(eef, 3),
              "bowl:", np.round(bowl, 3),
              "plate:", np.round(plate, 3),
              "grip:", np.round(g, 3),
              "act0:", np.round(a, 3),
              "succ:", succ, flush=True)
        if succ:
            print("SUCCESS@", i, flush=True)
            break
print("CLOSE_EVENTS:", close_events, flush=True)
