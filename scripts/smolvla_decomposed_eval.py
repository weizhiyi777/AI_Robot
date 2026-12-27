"""DeepSeek decomposition + SmolVLA atomic-subtask execution on LIBERO.

Pipeline per episode:
  1. reset env, run the fixed warmup-open steps (protocol parity with full-task eval);
  2. show the initial front/wrist images + full instruction to DeepSeek, which
     decomposes it into ordered atomic instructions ("pick up <obj>",
     "place <obj> in <receptacle>") matching the atomic SmolVLA training grammar;
  3. run the SmolVLA atomic checkpoint closed-loop on each subtask in order.

Subtask transition uses only deployable low-level observations:
  - pick:  gripper stays holding (finger width in [hold_min, hold_max]) for
           pick_hold_frames consecutive steps (matches the 30-frame lift horizon
           in the atomic training segments, measured from physical closure);
  - place: gripper stays open (width >= open_threshold) for place_open_frames
           consecutive steps (matches the 15-frame post-release retreat in the
           atomic training segments, measured from physical opening).
No object coordinates or success predicates are used for subtask switching.
The final success is always env.check_success() (LIBERO official predicate).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np
import torch
from PIL import Image

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from ai_robot.libero.backend import LiberoBackend
from ai_robot.planner.deepseek import DeepSeekClient, parse_json_content

from smolvla_libero_batch_eval import obs_state, parse_int_spec, to_t


def make_raw_from_images(obs, front, wrist, flip, instruction):
    return {
        "observation.images.image": to_t(front, flip).unsqueeze(0),
        "observation.images.image2": to_t(wrist, flip).unsqueeze(0),
        "observation.state": torch.from_numpy(obs_state(obs)).unsqueeze(0),
        "task": instruction,
    }


def _jpeg_b64(img: np.ndarray) -> str:
    pil = Image.fromarray(np.asarray(img)).convert("RGB")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


_DECOMPOSE_SYSTEM = """你是具身智能机器人的任务拆解器。你只看到用户指令和初始 front/wrist 相机图像，请把完整任务拆成按顺序执行的原子技能序列。
原子技能只有两类：pick（拿起一个物体）和 place（把该物体放到目标容器/区域）。
规则：
1. 对每个需要移动的物体，先输出 pick，再输出 place；按执行顺序排列，不遗漏、不重复、不合并。
2. 每条子任务的 instruction 必须使用与原子策略训练一致的简短英文句式：
   - pick: "pick up the <object>"
   - place: "place the <object> in the <receptacle>"
   其中 <object>/<receptacle> 使用用户指令中的简洁英文名词短语（保留原词），全部小写。
3. 不要输出坐标、步数或额外解释。
只输出 JSON 对象：
{"task_understanding":"一句话中文理解","subtasks":[{"kind":"pick","instruction":"pick up the ...","object":"..."},{"kind":"place","instruction":"place the ... in the ...","object":"...","receptacle":"..."}]}"""


class AtomicDecomposer:
    def __init__(self, client: DeepSeekClient | None = None, log=print):
        self.client = client or DeepSeekClient()
        self.log = log
        self.cache: dict[str, dict] = {}
        self.calls = 0
        self.tokens = 0
        self.latency_s = 0.0

    def decompose(self, instruction: str, front: np.ndarray, wrist: np.ndarray) -> dict:
        if instruction in self.cache:
            return self.cache[instruction]
        content = [
            {"type": "text", "text": f"用户指令: {instruction}\n\n请拆解并只输出 JSON。"},
            {"type": "text", "text": "front 相机:"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(front)}},
            {"type": "text", "text": "wrist 相机:"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(wrist)}},
        ]
        messages = [
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user", "content": content},
        ]
        last_err = None
        for attempt in range(1, 4):
            try:
                t0 = time.time()
                res = self.client.chat_json(messages, max_tokens=700, temperature=0.0)
                self.calls += 1
                self.latency_s += time.time() - t0
                if isinstance(res.usage, dict):
                    self.tokens += int(res.usage.get("total_tokens") or 0)
                data = parse_json_content(res.content)
                subs = []
                for i, s in enumerate(data.get("subtasks") or []):
                    if not isinstance(s, dict):
                        continue
                    kind = str(s.get("kind") or "").strip().lower()
                    text = str(s.get("instruction") or "").strip().rstrip(".")
                    if kind not in ("pick", "place") or not text:
                        raise ValueError(f"bad subtask #{i}: {s!r}")
                    item = {"kind": kind, "instruction": text}
                    for k in ("object", "receptacle"):
                        if s.get(k):
                            item[k] = str(s[k]).strip()
                    subs.append(item)
                if not subs:
                    raise ValueError("empty subtasks")
                out = {
                    "task_understanding": str(data.get("task_understanding") or ""),
                    "subtasks": subs,
                }
                self.cache[instruction] = out
                self.log(
                    f"[plan] understanding={out['task_understanding']!r} "
                    f"subtasks={[s['instruction'] for s in subs]}"
                )
                return out
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.log(f"[plan] attempt {attempt} failed: {type(e).__name__}: {e}")
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"DeepSeek decomposition failed: {last_err}")


def _grip_width(obs: dict) -> float:
    q = np.asarray(obs.get("robot0_gripper_qpos"), dtype=float)
    return float(np.mean(np.abs(q))) if q.size else 0.0


def _seed_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_episode(
    policy, pre, post, b, flip, nact, max_steps, warmup_open,
    decomposer: AtomicDecomposer, args, ep: int,
    save_dir: Path | None = None,
):
    b.reset(ep)
    instruction_full = b.instruction
    open_action = np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=float)
    for _ in range(warmup_open):
        b.step(open_action)

    t_ep0 = time.time()
    front0 = b.render(256, 256, "front")
    wrist0 = b.render(256, 256, "wrist")
    plan = decomposer.decompose(instruction_full, front0, wrist0)
    subtasks = plan["subtasks"]

    timing = {"pre": 0.0, "infer": 0.0, "post": 0.0, "env": 0.0}
    total_steps = 0
    total_queries = 0
    success = bool(b.check_success())
    success_stage = None
    stages = []
    saved_images = []

    if success:
        stages_reason = "already_success"
    else:
        stages_reason = None

    for si, sub in enumerate(subtasks):
        if success or total_steps >= max_steps:
            break
        kind = sub["kind"]
        sub_instr = sub["instruction"]
        max_attempts = (1 + max(0, int(args.pick_retries))) if kind == "pick" else 1
        start_total = total_steps
        eef_start = np.asarray(b.obs.get("robot0_eef_pos"), dtype=float).copy()
        grip_start = _grip_width(b.obs)
        min_z_stage = float(eef_start[2]) if eef_start.size >= 3 else float("inf")
        completed = False
        reason = "not_started"
        stage_step = 0
        stage_queries = 0
        attempts = []

        for attempt in range(max_attempts):
            if success or total_steps >= max_steps:
                break
            max_per = args.pick_max_steps if kind == "pick" else args.place_max_steps
            budget = min(int(max_per), int(max_steps) - total_steps)
            if budget <= 0:
                break
            policy.reset()
            att_step = 0
            att_queries = 0
            att_completed = False
            att_reason = "not_started"
            eef_a0 = np.asarray(b.obs.get("robot0_eef_pos"), dtype=float).copy()
            grip_a0 = _grip_width(b.obs)
            min_z = float(eef_a0[2]) if eef_a0.size >= 3 else float("inf")
            open_count = 0
            hold_count = 0

            while att_step < budget and total_steps < max_steps and not success:
                t_pre = time.time()
                front = b.render(256, 256, "front")
                wrist = b.render(256, 256, "wrist")
                batch = pre(make_raw_from_images(b.obs, front, wrist, flip, sub_instr))
                timing["pre"] += time.time() - t_pre
                t_inf = time.time()
                with torch.inference_mode():
                    chunk = policy.predict_action_chunk(batch)[0, :nact]
                timing["infer"] += time.time() - t_inf
                att_queries += 1
                stage_queries += 1
                total_queries += 1

                for j in range(chunk.shape[0]):
                    if att_step >= budget or total_steps >= max_steps:
                        break
                    tp = time.time()
                    a = post(chunk[j:j + 1]).detach().cpu().numpy().reshape(-1)
                    timing["post"] += time.time() - tp
                    te = time.time()
                    b.step(a)
                    timing["env"] += time.time() - te
                    att_step += 1
                    stage_step += 1
                    total_steps += 1

                    eef = np.asarray(b.obs.get("robot0_eef_pos"), dtype=float)
                    eef_z = float(eef[2]) if eef.size >= 3 else float("nan")
                    grip = _grip_width(b.obs)
                    if kind == "pick":
                        min_z = min(min_z, eef_z)
                        if args.hold_min <= grip <= args.hold_max:
                            hold_count += 1
                            if hold_count >= args.pick_hold_frames:
                                att_completed = True
                                att_reason = "holding_frames"
                                break
                        else:
                            hold_count = 0
                    else:
                        if grip >= args.open_threshold:
                            open_count += 1
                            if open_count >= args.place_open_frames:
                                att_completed = True
                                att_reason = "open_frames"
                                break
                        else:
                            open_count = 0

                    if b.check_success():
                        success = True
                        success_stage = si
                        att_reason = "env_success"
                        att_completed = True
                        break

                if att_completed or success:
                    break

            if not att_completed:
                att_reason = "timeout" if att_step >= budget else "stopped"
            eef_a1 = np.asarray(b.obs.get("robot0_eef_pos"), dtype=float).copy()
            grip_a1 = _grip_width(b.obs)
            min_z_stage = min(min_z_stage, min_z)
            attempts.append({
                "attempt": attempt,
                "steps": att_step,
                "queries": att_queries,
                "completed": bool(att_completed),
                "reason": att_reason,
                "min_z": round(float(min_z), 4),
                "eef_end": [round(float(x), 4) for x in eef_a1],
                "grip_end": round(float(grip_a1), 4),
            })
            if att_completed:
                completed = True
                reason = att_reason
                break
            if success:
                completed = True
                reason = "env_success"
                break
            if attempt < max_attempts - 1:
                print(
                    f"[retry] ep={ep} s{si} {kind} attempt={attempt} "
                    f"failed steps={att_step} reason={att_reason}; retry from current state",
                    flush=True,
                )

        if not completed:
            reason = attempts[-1]["reason"] if attempts else "not_started"
        eef_end = np.asarray(b.obs.get("robot0_eef_pos"), dtype=float).copy()
        grip_end = _grip_width(b.obs)
        st = {
            "index": si,
            "kind": kind,
            "instruction": sub_instr,
            "steps": stage_step,
            "queries": stage_queries,
            "start_total_step": start_total,
            "end_total_step": total_steps,
            "completed": bool(completed),
            "reason": reason,
            "min_z": round(float(min_z_stage), 4),
            "eef_start": [round(float(x), 4) for x in eef_start],
            "eef_end": [round(float(x), 4) for x in eef_end],
            "grip_start": round(float(grip_start), 4),
            "grip_end": round(float(grip_end), 4),
            "attempts": attempts,
        }
        if save_dir is not None:
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
                imgs = {}
                for cam in ("front", "wrist"):
                    img = b.render(256, 256, cam)
                    p = save_dir / f"ep{ep}_s{si}_{kind}_{cam}.png"
                    Image.fromarray(img).save(p)
                    imgs[cam] = str(p)
                    saved_images.append(str(p))
                st["images"] = imgs
            except Exception as e:  # noqa: BLE001
                st["image_error"] = str(e)
        stages.append(st)
        print(
            f"[stage] ep={ep} s{si} {kind} steps={stage_step} "
            f"queries={stage_queries} completed={int(completed)} reason={reason} "
            f"min_z={min_z:.3f} eef_end={np.round(eef_end, 3).tolist()} "
            f"grip={grip_start:.3f}->{grip_end:.3f} instr={sub_instr!r}",
            flush=True,
        )
        if success:
            break

    if not success:
        success = bool(b.check_success())
        if success and success_stage is None:
            success_stage = len(stages) - 1 if stages else None
    wall = round(time.time() - t_ep0, 1)
    timing = {k: round(v, 2) for k, v in timing.items()}
    return {
        "suite": args.suite,
        "task": args.task,
        "episode": ep,
        "instruction": instruction_full,
        "decomposition": plan,
        "stages": stages,
        "success": bool(success),
        "success_stage": success_stage,
        "steps": total_steps,
        "queries": total_queries,
        "warmup_open": warmup_open,
        "wall": wall,
        "timing": timing,
        "saved_images": saved_images,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/hy-tmp/smol_atomic_ft1/checkpoints/005000/pretrained_model")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task", type=int, default=1)
    ap.add_argument("--episodes", default="0-9")
    ap.add_argument("--flip", default="rot180", choices=["none", "ud", "lr", "rot180"])
    ap.add_argument("--nact", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=520)
    ap.add_argument("--warmup-open", type=int, default=5)
    ap.add_argument("--pick-max-steps", type=int, default=140)
    ap.add_argument("--place-max-steps", type=int, default=120)
    ap.add_argument("--pick-retries", type=int, default=0,
                    help="retry a failed pick stage from current state (policy.reset)")
    ap.add_argument("--pick-hold-frames", type=int, default=26)
    ap.add_argument("--place-open-frames", type=int, default=6)
    ap.add_argument("--hold-min", type=float, default=0.010)
    ap.add_argument("--hold-max", type=float, default=0.032)
    ap.add_argument("--open-threshold", type=float, default=0.034)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="optional RNG seed for reproducible SmolVLA flow sampling")
    ap.add_argument("--seed-per-episode", action="store_true",
                    help="derive deterministic per-episode RNG seed as seed*100000+ep "
                         "(makes results independent of worker sharding)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.seed is not None:
        _seed_rng(args.seed)
        print(f"[seed] {args.seed}", flush=True)

    episodes = parse_int_spec(args.episodes, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".jsonl")
    jsonl_path.write_text("")

    t_load = time.time()
    policy = SmolVLAPolicy.from_pretrained(args.model)
    policy.config.n_action_steps = args.nact
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.model)
    print(f"[load] model={args.model} nact={args.nact} flip={args.flip} "
          f"warmup={args.warmup_open} load_s={time.time()-t_load:.1f}", flush=True)

    decomposer = AtomicDecomposer(log=lambda *a, **k: print(*a, **k, flush=True))
    results = []

    def save_summary(partial=True):
        payload = {
            "config": vars(args),
            "partial": partial,
            "decomposer": {
                "calls": decomposer.calls,
                "tokens": decomposer.tokens,
                "latency_s": round(decomposer.latency_s, 2),
                "cache": decomposer.cache,
            },
            "summary": {
                "total": len(results),
                "success": sum(int(r["success"]) for r in results),
                "episodes": [
                    {"episode": r["episode"], "success": int(r["success"]),
                     "steps": r["steps"],
                     "stages": [(st["kind"], st["steps"], int(st["completed"]), st["reason"])
                                for st in r["stages"]]}
                    for r in results
                ],
            },
            "results": results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    b = LiberoBackend(args.suite, args.task, episodes[0], width=256, height=256,
                      on_demand_render=True)
    try:
        for ep in episodes:
            if args.seed is not None and args.seed_per_episode:
                ep_seed = int(args.seed) * 100000 + int(ep)
                _seed_rng(ep_seed)
                print(f"[seed] ep={ep} seed={ep_seed}", flush=True)
            try:
                r = run_episode(
                    policy, pre, post, b, args.flip, args.nact, args.max_steps,
                    args.warmup_open, decomposer, args, ep,
                    save_dir=(out_path.parent / "images") if args.save_images else None,
                )
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                r = {
                    "suite": args.suite, "task": args.task, "episode": ep,
                    "instruction": getattr(b, "instruction", ""),
                    "decomposition": None, "stages": [],
                    "success": False, "success_stage": None,
                    "steps": 0, "queries": 0, "warmup_open": args.warmup_open,
                    "wall": 0.0, "timing": {}, "error": f"{type(e).__name__}: {e}",
                }
            results.append(r)
            with jsonl_path.open("a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            save_summary(partial=True)
            print(
                f"[result] ep={ep} success={int(r['success'])} steps={r['steps']} "
                f"q={r['queries']} wall={r['wall']:.1f}s "
                f"stages={[(st['kind'], st['steps'], int(st['completed']), st['reason']) for st in r['stages']]} "
                f"err={r.get('error')}",
                flush=True,
            )
    finally:
        try:
            b.close()
        except Exception:  # noqa: BLE001
            pass
    save_summary(partial=False)
    s = sum(int(r["success"]) for r in results)
    print(f"[done] success={s}/{len(results)} out={out_path}", flush=True)


if __name__ == "__main__":
    main()
