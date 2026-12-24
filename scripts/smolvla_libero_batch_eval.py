"""Batch evaluator for SmolVLA on LIBERO (loads policy once, reuses env per task).

Protocol (fixed from docs/smolvla-minimal.md):
  flip=rot180, SMOL_WARMUP_OPEN=5, nact=8, max_steps=520, control_freq=20Hz
Images fed to SmolVLA are rot180(env render); gripper warmup opens 5 steps before policy.reset().
Results are appended to JSONL after each episode so long runs can be resumed/audited.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from ai_robot.libero.backend import LiberoBackend

SUITE_TASKS = 10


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


def make_raw(b, flip):
    return {
        "observation.images.image": to_t(b.render(256, 256, "front"), flip).unsqueeze(0),
        "observation.images.image2": to_t(b.render(256, 256, "wrist"), flip).unsqueeze(0),
        "observation.state": torch.from_numpy(obs_state(b.obs)).unsqueeze(0),
        "task": b.instruction,
    }


def parse_int_spec(spec: str, total: int) -> list[int]:
    spec = spec.strip()
    if spec == "all":
        return list(range(total))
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


def eval_one(policy, pre, post, b, flip, max_steps, warmup_open, exec_mode="chunk", nact=8):
    """Run one episode.

    chunk mode: only render + preprocess at replan boundaries (every nact steps),
    then execute the predicted action chunk without redundant CPU render/preprocess.
    select mode: legacy loop calling policy.select_action every environment step
    (kept for protocol equivalence checks).
    """
    for _ in range(warmup_open):
        b.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=float))
    policy.reset()
    t0 = time.time()
    succ = False
    step = 0
    infer_calls = 0
    timing = {"pre": 0.0, "infer": 0.0, "post": 0.0, "env": 0.0}
    while step < max_steps:
        t_pre = time.time()
        raw = make_raw(b, flip)
        batch = pre(raw)
        timing["pre"] += time.time() - t_pre
        t_inf = time.time()
        with torch.inference_mode():
            if exec_mode == "chunk":
                chunk = policy.predict_action_chunk(batch)[0, :nact]
            else:
                act = policy.select_action(batch)
        timing["infer"] += time.time() - t_inf
        infer_calls += 1
        if exec_mode == "chunk":
            for j in range(chunk.shape[0]):
                if step >= max_steps:
                    break
                tp = time.time()
                a = post(chunk[j:j+1]).detach().cpu().numpy().reshape(-1)
                timing["post"] += time.time() - tp
                te = time.time()
                b.step(a)
                timing["env"] += time.time() - te
                step += 1
                if b.check_success():
                    succ = True
                    break
        else:
            tp = time.time()
            a = post(act).detach().cpu().numpy().reshape(-1)
            timing["post"] += time.time() - tp
            te = time.time()
            b.step(a)
            timing["env"] += time.time() - te
            step += 1
            if b.check_success():
                succ = True
        if succ:
            break
    wall = round(time.time() - t0, 1)
    timing = {k: round(v, 2) for k, v in timing.items()}
    return succ, step, infer_calls, wall, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/hy-tmp/smol_multi_ft2/checkpoints/015000/pretrained_model")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--tasks", default="all", help="all | 0-9 | 0,2,5")
    ap.add_argument("--episodes", default="0", help="0 | 0-9 | 0,2")
    ap.add_argument("--flip", default="rot180", choices=["none", "ud", "lr", "rot180"])
    ap.add_argument("--nact", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=520)
    ap.add_argument("--warmup-open", type=int, default=5)
    ap.add_argument("--exec-mode", default="chunk", choices=["chunk", "select"],
                    help="chunk: skip render/preprocess during cached action execution; select: legacy select_action loop")
    ap.add_argument("--out", required=True, help="summary JSON path")
    ap.add_argument("--jsonl", default="", help="incremental per-episode JSONL path (default: out + .jsonl)")
    args = ap.parse_args()

    tasks = parse_int_spec(args.tasks, SUITE_TASKS)
    episodes = parse_int_spec(args.episodes, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(args.jsonl) if args.jsonl else out_path.with_suffix(".jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    # truncate fresh log for this run
    jsonl_path.write_text("")

    t_load = time.time()
    policy = SmolVLAPolicy.from_pretrained(args.model)
    policy.config.n_action_steps = args.nact
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.model)
    print(f"[load] model={args.model} nact={args.nact} flip={args.flip} warmup={args.warmup_open} load_s={time.time()-t_load:.1f}", flush=True)

    results = []
    def save_summary(partial=True):
        suites = {}
        for r in results:
            s = suites.setdefault(r["suite"], {"total": 0, "success": 0, "tasks": {}})
            s["total"] += 1
            s["success"] += int(r["success"])
            tk = str(r["task"])
            t = s["tasks"].setdefault(tk, {"total": 0, "success": 0})
            t["total"] += 1
            t["success"] += int(r["success"])
        out_path.write_text(json.dumps({
            "config": vars(args), "partial": partial,
            "summary": {
                "total": len(results),
                "success": sum(int(r["success"]) for r in results),
                "suites": suites,
            },
            "results": results,
        }, indent=2, ensure_ascii=False))

    for task in tasks:
        b = None
        try:
            b = LiberoBackend(args.suite, task, episodes[0], width=256, height=256,
                              on_demand_render=True)
        except Exception as e:  # noqa: BLE001
            print(f"[error] construct suite={args.suite} task={task}: {e}", flush=True)
            for ep in episodes:
                r = {"suite": args.suite, "task": task, "episode": ep, "instruction": f"<construct-error: {e}>",
                     "success": False, "steps": 0, "queries": 0, "wall": 0.0, "error": str(e)}
                results.append(r)
                jsonl_path.open("a").write(json.dumps(r, ensure_ascii=False) + "\n")
            save_summary()
            continue
        for ep in episodes:
            try:
                b.reset(ep)
                instr = b.instruction
                succ, step, queries, wall, timing = eval_one(
                    policy, pre, post, b, args.flip, args.max_steps, args.warmup_open,
                    exec_mode=args.exec_mode, nact=args.nact)
                err = None
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                instr = getattr(b, "instruction", "")
                succ, step, queries, wall, timing, err = False, 0, 0, 0.0, {}, str(e)
            r = {"suite": args.suite, "task": task, "episode": ep, "instruction": instr,
                 "success": bool(succ), "steps": step, "queries": queries, "wall": wall,
                 "exec_mode": args.exec_mode, "timing": timing}
            if err:
                r["error"] = err
            results.append(r)
            with jsonl_path.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            save_summary()
            print(f"[result] suite={args.suite} task={task} ep={ep} success={int(succ)} steps={step} q={queries} wall={wall:.1f}s timing={timing} instr={instr!r}", flush=True)
        if b is not None:
            b.close()

    save_summary(partial=False)
    n = len(results)
    s = sum(int(r["success"]) for r in results)
    print(f"[done] {args.suite} tasks={tasks} eps={episodes} success={s}/{n} out={out_path}", flush=True)


if __name__ == "__main__":
    main()
