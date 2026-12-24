"""Evaluate SmolVLA on atomic subtasks from reconstructed mid-task starting states.

Three-step reconstruction (per source demo episode):
  1. reset env to the eval init state whose initial robot joints best match the
     source demo's initial joints;
  2. replay source expert actions up to the target atomic segment start,
     aligning the grasped object's xy with the current gripper at the source
     grasp-close frame (simulator-only setup; no GT is given to the policy);
  3. issue the atomic instruction (one of the 4 tasks from the atomic dataset)
     and run SmolVLA closed-loop.

Success checks:
  - pick:   target object lifted >0.08m above its rest height and held near the EEF;
  - place:  LIBERO predicate `in <object> basket_1_contain_region` is true.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from ai_robot.libero.backend import LiberoBackend
from build_atomic_subtasks import ATOMIC_TASKS, find_main_grasp_intervals, segment_episode


def quat2axisangle(quat):
    x, y, z, w = quat
    w = float(np.clip(w, -1, 1))
    den = np.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-10:
        return np.zeros(3)
    return np.array([x, y, z], dtype=float) / den * (2 * np.arccos(w))


def obs_state(obs):
    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
        quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
    ])


def to_t(img, flip):
    if flip == "ud":
        img = img[::-1]
    elif flip == "lr":
        img = img[:, ::-1]
    elif flip == "rot180":
        img = img[::-1, ::-1]
    elif flip == "none":
        pass
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


def make_raw(b, flip, instruction):
    return {
        "observation.images.image": to_t(b.render(256, 256, "front"), flip).unsqueeze(0),
        "observation.images.image2": to_t(b.render(256, 256, "wrist"), flip).unsqueeze(0),
        "observation.state": torch.from_numpy(obs_state(b.obs)).unsqueeze(0),
        "task": instruction,
    }


def parse_list(spec, default):
    if spec is None:
        return list(default)
    spec = spec.strip()
    if spec == "all":
        return list(default)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class SourceData:
    def __init__(self, root: Path):
        files = sorted((root / "data").glob("chunk-*/*.parquet"))
        if not files:
            raise FileNotFoundError(f"no source parquet under {root}")
        cols = ["episode_index", "frame_index", "action",
                "observation.state", "observation.state.joint"]
        dfs = [pq.read_table(f, columns=cols).to_pandas() for f in files]
        self.df = pd.concat(dfs, ignore_index=True)
        self.first = (self.df.sort_values(["episode_index", "frame_index"])
                      .groupby("episode_index").first())
        self._cache = {}

    def episode(self, ep: int):
        if ep not in self._cache:
            g = (self.df[self.df.episode_index == ep]
                 .sort_values("frame_index").reset_index(drop=True))
            actions = np.stack(g["action"].values).astype(float)
            states = np.stack(g["observation.state"].values).astype(float)
            main = find_main_grasp_intervals(actions[:, 6])
            if len(main) != 2:
                raise RuntimeError(f"source ep {ep}: expected 2 main grasps, got {main}")
            bounds = segment_episode(g)
            self._cache[ep] = {
                "actions": actions,
                "states": states,
                "main": main,  # (c0a,c1a),(c0b,c1b)
                "bounds": bounds,  # (start,end_excl,tid) 4 entries
                "n": len(g),
            }
        return self._cache[ep]


class AtomicEnvReconstructor:
    def __init__(self, suite="libero_10", task_id=1, width=256, height=256):
        self.b = LiberoBackend(suite, task_id, 0, width=width, height=height,
                               on_demand_render=True, settle_for_spec=False)
        self.batch_suite = suite
        self.model = self.b.env.sim.model
        self.init_states = np.asarray(self.b.suite.get_task_init_states(task_id))
        self.qa_c, self.qv_c = self._addr("cream_cheese_1_main")
        self.qa_b, self.qv_b = self._addr("butter_1_main")

    def _addr(self, body):
        j = [j for j in range(self.model.njnt)
             if self.model.jnt_bodyid[j] == self.b.body_id(body)][0]
        return int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])

    def best_init(self, source_joint0):
        # layout of LIBERO init states: indices 1:8 = robot joint qpos
        d = np.linalg.norm(self.init_states[:, 1:8] - np.asarray(source_joint0)[None, :], axis=1)
        return int(np.argmin(d)), float(np.min(d))

    def _teleport_xy(self, qa, qv, xy):
        self.b.env.sim.data.qpos[qa:qa + 2] = xy
        self.b.env.sim.data.qpos[qa + 3:qa + 7] = [0.0, 0.0, 0.0, 1.0]
        self.b.env.sim.data.qvel[qv:qv + 6] = 0.0
        self.b.env.sim.forward()

    def in_basket(self, obj_name: str) -> bool:
        return bool(self.b.env.env._eval_predicate(
            ["in", obj_name, "basket_1_contain_region"]))

    def held(self, body: str):
        pos = self.b.get_body_pos(body)
        eef = np.asarray(self.b.obs["robot0_eef_pos"], dtype=float)
        return float(pos[2]), float(np.linalg.norm(pos - eef))

    def prepare(self, src: dict, tid: int, source_joint0, episode: int):
        """Reset/replay to the start of atomic task tid (1..4)."""
        init_idx, init_d = self.best_init(source_joint0)
        self.b.reset(init_idx)
        actions = src["actions"]
        states = src["states"]
        (c0a, _c1a), (c0b, _c1b) = src["main"]
        bounds = src["bounds"]
        starts = [bounds[i][0] for i in range(4)]
        start_frame = starts[tid - 1]

        if tid == 1:
            # Rebuild a natural initial state close to source demo layout:
            # put cream cheese at its source initial grasp xy; open gripper 5 steps.
            self._teleport_xy(self.qa_c, self.qv_c, states[c0a, :2])
            for _ in range(5):
                self.b.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=float))
        else:
            if tid >= 3:
                # pick2/place2 source scenes have butter at its source initial xy.
                self._teleport_xy(self.qa_b, self.qv_b, states[c0b, :2])
            for i in range(start_frame):
                eef = np.asarray(self.b.obs["robot0_eef_pos"], dtype=float)
                if i == c0a:
                    self._teleport_xy(self.qa_c, self.qv_c, eef[:2])
                if i == c0b:
                    self._teleport_xy(self.qa_b, self.qv_b, eef[:2])
                self.b.step(actions[i])

        eef_src_err = float(np.linalg.norm(
            np.asarray(self.b.obs["robot0_eef_pos"], dtype=float) - states[start_frame, :3]))
        cz, hold_c = self.held("cream_cheese_1_main")
        bz, hold_b = self.held("butter_1_main")
        pre = {
            "start_frame": int(start_frame),
            "env_init": int(init_idx),
            "init_joint_dist": round(init_d, 4),
            "eef_src_err": round(eef_src_err, 4),
            "cheese_z": round(cz, 4),
            "butter_z": round(bz, 4),
            "cheese_hold_dist": round(hold_c, 4),
            "butter_hold_dist": round(hold_b, 4),
            "cheese_in_basket": self.in_basket("cream_cheese_1"),
            "butter_in_basket": self.in_basket("butter_1"),
        }
        if tid == 1:
            pre["ok"] = (cz > 0.40 and cz < 0.55)
        elif tid == 2:
            pre["ok"] = (cz > 0.56 and hold_c < 0.12 and not pre["cheese_in_basket"])
        elif tid == 3:
            pre["ok"] = (pre["cheese_in_basket"] and bz < 0.56 and not pre["butter_in_basket"])
        else:
            pre["ok"] = (pre["cheese_in_basket"] and bz > 0.56 and hold_b < 0.12
                         and not pre["butter_in_basket"])
        return pre


def make_success_fn(env_r: AtomicEnvReconstructor, tid: int, rest_z: float):
    if tid == 1:
        body, obj = "cream_cheese_1_main", "cream_cheese_1"
    elif tid == 2:
        body, obj = "cream_cheese_1_main", "cream_cheese_1"
    elif tid == 3:
        body, obj = "butter_1_main", "butter_1"
    else:
        body, obj = "butter_1_main", "butter_1"

    def check():
        if tid in (2, 4):
            return env_r.in_basket(obj)
        z, dist = env_r.held(body)
        return bool(z > rest_z + 0.08 and dist < 0.14)

    return check


def eval_one(policy, pre, post, env_r: AtomicEnvReconstructor, tid, instruction,
             src, source_joint0, episode, flip, max_steps, nact,
             save_images=False, out_dir=None, tag=""):
    b = env_r.b
    precheck = env_r.prepare(src, tid, source_joint0, episode)
    rest_z = float(b.get_body_pos(
        "cream_cheese_1_main" if tid in (1, 2) else "butter_1_main")[2])
    success_fn = make_success_fn(env_r, tid, rest_z)
    policy.reset()
    t_eval0 = time.time()
    succ = False
    step = 0
    infer_calls = 0
    timing = {"pre": 0.0, "infer": 0.0, "post": 0.0, "env": 0.0}
    while step < max_steps:
        t_pre = time.time()
        batch = pre(make_raw(b, flip, instruction))
        timing["pre"] += time.time() - t_pre
        t_inf = time.time()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch)[0, :nact]
        timing["infer"] += time.time() - t_inf
        infer_calls += 1
        for j in range(chunk.shape[0]):
            if step >= max_steps:
                break
            tp = time.time()
            a = post(chunk[j:j + 1]).detach().cpu().numpy().reshape(-1)
            timing["post"] += time.time() - tp
            te = time.time()
            b.step(a)
            timing["env"] += time.time() - te
            step += 1
            if success_fn():
                succ = True
                break
        if succ:
            break
    wall = round(time.time() - t_eval0, 1)
    timing = {k: round(v, 2) for k, v in timing.items()}
    img_paths = []
    if save_images and out_dir is not None:
        from PIL import Image
        img_dir = Path(out_dir) / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for cam in ("front", "wrist"):
            img = b.render(256, 256, cam)
            p = img_dir / f"{tag}_{cam}.png"
            Image.fromarray(img).save(p)
            img_paths.append(str(p))
    cz, hold_c = env_r.held("cream_cheese_1_main")
    bz, hold_b = env_r.held("butter_1_main")
    post_state = {
        "cheese_z": round(cz, 4), "butter_z": round(bz, 4),
        "cheese_hold_dist": round(hold_c, 4), "butter_hold_dist": round(hold_b, 4),
        "cheese_in_basket": env_r.in_basket("cream_cheese_1"),
        "butter_in_basket": env_r.in_basket("butter_1"),
    }
    return succ, step, infer_calls, wall, timing, precheck, post_state, img_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/hy-tmp/smol_atomic_ft1/checkpoints/005000/pretrained_model")
    ap.add_argument("--source-root", default="/hy-tmp/data/HuggingFaceVLA/smol-libero")
    ap.add_argument("--episodes", default="0,1,2,3,5", help="source demo episode indices")
    ap.add_argument("--tasks", default="1,2,3,4", help="atomic task ids 1..4")
    ap.add_argument("--flip", default="rot180")
    ap.add_argument("--nact", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--out", required=True, help="summary JSON path")
    ap.add_argument("--dry-run", action="store_true", help="only reconstruct/check preconditions")
    args = ap.parse_args()

    episodes = parse_list(args.episodes, range(50))
    tasks = parse_list(args.tasks, [1, 2, 3, 4])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".jsonl")

    src_data = SourceData(Path(args.source_root))
    env_r = AtomicEnvReconstructor()
    results = []

    policy = pre = post = None
    if not args.dry_run:
        t_load = time.time()
        policy = SmolVLAPolicy.from_pretrained(args.model)
        policy.config.n_action_steps = args.nact
        policy.eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=args.model)
        print(f"[load] model={args.model} nact={args.nact} flip={args.flip} "
              f"load_s={time.time()-t_load:.1f}", flush=True)

    def save_summary(partial=True):
        by_task = {}
        for tid, instr in zip(range(1, 5), ATOMIC_TASKS):
            rs = [r for r in results if r.get("atomic_task") == tid]
            by_task[str(tid)] = {
                "instruction": instr,
                "total": len(rs),
                "success": sum(int(r["success"]) for r in rs),
            }
        payload = {
            "config": vars(args),
            "partial": partial,
            "summary": {
                "total": len(results),
                "success": sum(int(r["success"]) for r in results),
                "tasks": by_task,
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    for ep in episodes:
        src = src_data.episode(ep)
        src_joint0 = src_data.first.loc[ep, "observation.state.joint"]
        for tid in tasks:
            instruction = ATOMIC_TASKS[tid - 1]
            tag = f"ep{ep}_t{tid}"
            try:
                if args.dry_run:
                    precheck = env_r.prepare(src, tid, src_joint0, ep)
                    print(f"[dry] ep={ep} tid={tid} pre={precheck}", flush=True)
                    continue
                succ, step, queries, wall, timing, precheck, post_state, imgs = eval_one(
                    policy, pre, post, env_r, tid, instruction,
                    src, src_joint0, ep,
                    args.flip, args.max_steps, args.nact,
                    save_images=args.save_images, out_dir=out_path.parent, tag=tag)
                err = None
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                succ, step, queries, wall, timing = False, 0, 0, 0.0, {}
                precheck, post_state, imgs = {}, {}, []
                err = str(e)
            r = {
                "suite": "libero_10", "task": 1, "episode": ep,
                "atomic_task": tid, "instruction": instruction,
                "success": bool(succ), "steps": step, "queries": queries,
                "wall": wall, "timing": timing,
                "precheck": precheck, "post_state": post_state,
                "images": imgs, "exec_mode": "chunk",
            }
            if err:
                r["error"] = err
            results.append(r)
            with jsonl_path.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            save_summary(partial=True)
            print(f"[result] ep={ep} tid={tid} success={int(succ)} steps={step} "
                  f"q={queries} wall={wall:.1f}s timing={timing} "
                  f"pre_ok={precheck.get('ok')} post={post_state} "
                  f"instr={instruction!r}", flush=True)
    if not args.dry_run:
        save_summary(partial=False)
        s = sum(int(r["success"]) for r in results)
        print(f"[done] total={s}/{len(results)} out={out_path}", flush=True)
    env_r.b.close()


if __name__ == "__main__":
    main()
