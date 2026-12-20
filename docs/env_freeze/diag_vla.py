"""P5-1 诊断：VLA 动作是否生效 + EEF 轨迹 + 存帧."""
import sys, time
sys.path.insert(0, "/root/Code/AI_Robot/src")
import numpy as np
from PIL import Image

from ai_robot.libero import compat
compat.bootstrap_gl(); compat.ensure_torch()
from ai_robot.libero.backend import LiberoBackend
from ai_robot.vla import OpenVLAOFT
from ai_robot.vla.predictor import build_state, process_action, prepare_policy_image
from ai_robot.skills.vla_skill import DUMMY_ACTION
from collections import deque

b = LiberoBackend("libero_spatial", 0, 0, width=256, height=256)
vla = OpenVLAOFT()
instr = b.instruction
print("goal:", instr, flush=True)

for _ in range(10):
    b.step(DUMMY_ACTION)

eef0 = np.asarray(b.obs["robot0_eef_pos"]).copy()
print("eef_start:", np.round(eef0, 3), flush=True)

frames = []
q = deque()
for i in range(60):
    if not q:
        imgs = [b.render(256, 256, c) for c in ("front", "wrist")]
        st = build_state(b.obs)
        acts = vla.predict(instr, imgs, st)
        q.extend(acts)
        if len(frames) < 4:
            frames.append(imgs[0].copy())
    a = process_action(q.popleft())
    if i < 8:
        print("step%02d action:" % i, np.round(a, 3), flush=True)
    b.step(a)
    if i % 15 == 0 or i == 59:
        eef = np.asarray(b.obs["robot0_eef_pos"])
        g = np.asarray(b.obs["robot0_gripper_qpos"])
        print("t=%02d eef:" % i, np.round(eef, 3),
              "deef:", np.round(eef - eef0, 3),
              "grip:", np.round(g, 3),
              "succ:", b.check_success(), flush=True)

# 存帧：原图 vs 模型所见
for k, im in enumerate(frames):
    Image.fromarray(im).save("/hy-tmp/diag_vla_frame%d_raw.png" % k)
    prepare_policy_image(im).save("/hy-tmp/diag_vla_frame%d_policy.png" % k)
print("FRAMES_SAVED", flush=True)
