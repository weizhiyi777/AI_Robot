"""Run decomposed SmolVLA evaluation with multiple worker processes.

Each worker runs ``scripts/smolvla_decomposed_eval.py`` on a disjoint subset of
episodes, so one worker's CPU rendering/preprocessing/env stepping overlaps
another worker's GPU inference (single-process small-batch SmolVLA eval leaves
the GPU mostly idle).  Workers load the policy and construct their own LIBERO
env, write separate JSON/JSONL shards, and this wrapper merges results into the
same schema as the single-process evaluator.

Memory note: each worker loads its own policy/env copy (~3-4 GB RSS).  Keep
``--workers 2`` in a 16 GB container; 4 workers hit the 16 GB OOM limit here.

Example:
  .venv-smol/bin/python -u scripts/smolvla_decomposed_parallel_eval.py \
    --model .../pretrained_model --suite libero_10 --task 1 --episodes 0-9 \
    --flip rot180 --nact 8 --max-steps 520 --warmup-open 5 \
    --pick-hold-frames 26 --place-open-frames 6 \
    --workers 4 --out /hy-tmp/eval/ck010000.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_int_spec(spec: str, total: int | None = None) -> list[int]:
    spec = spec.strip()
    if spec == "all":
        if total is None:
            raise ValueError("'all' requires a known total")
        return list(range(total))
    out: list[int] = []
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


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _merge_decomposer(payloads: list[dict]) -> dict:
    merged = {"calls": 0, "tokens": 0, "latency_s": 0.0, "cache": {}}
    for data in payloads:
        dec = data.get("decomposer") or {}
        merged["calls"] += int(dec.get("calls") or 0)
        merged["tokens"] += int(dec.get("tokens") or 0)
        merged["latency_s"] += float(dec.get("latency_s") or 0.0)
        cache = dec.get("cache") or {}
        if isinstance(cache, dict):
            merged["cache"].update(cache)
    merged["latency_s"] = round(merged["latency_s"], 2)
    return merged


def main() -> None:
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
    ap.add_argument("--pick-retries", type=int, default=0)
    ap.add_argument("--pick-hold-frames", type=int, default=26)
    ap.add_argument("--place-open-frames", type=int, default=6)
    ap.add_argument("--hold-min", type=float, default=0.010)
    ap.add_argument("--hold-max", type=float, default=0.032)
    ap.add_argument("--open-threshold", type=float, default=0.034)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="optional base RNG seed; workers reseed per episode with "
                         "seed*100000+ep for sharding-independent reproducibility")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--merge-existing", default="",
                    help="optional existing JSONL whose episodes are merged with new results")
    ap.add_argument("--log-dir", default="/hy-tmp/logs/parallel_eval",
                    help="directory for per-worker stdout/stderr logs")
    ap.add_argument("--out", required=True, help="merged summary JSON path")
    args = ap.parse_args()

    episodes = parse_int_spec(args.episodes)
    if not episodes:
        raise SystemExit("no episodes requested")
    workers = max(1, min(int(args.workers), len(episodes)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = out_path.stem
    eval_script = Path(__file__).resolve().with_name("smolvla_decomposed_eval.py")
    repo_root = eval_script.parent.parent

    shards: list[list[int]] = [episodes[i::workers] for i in range(workers)]
    shards = [s for s in shards if s]

    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "4")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    procs = []
    t0 = time.time()
    for i, shard_eps in enumerate(shards):
        shard_out = out_path.with_name(f"{tag}.worker{i}.json")
        shard_log = log_dir / f"{tag}.worker{i}.log"
        cmd = [
            sys.executable, "-u", str(eval_script),
            "--model", args.model,
            "--suite", args.suite,
            "--task", str(args.task),
            "--episodes", ",".join(str(e) for e in shard_eps),
            "--flip", args.flip,
            "--nact", str(args.nact),
            "--max-steps", str(args.max_steps),
            "--warmup-open", str(args.warmup_open),
            "--pick-max-steps", str(args.pick_max_steps),
            "--place-max-steps", str(args.place_max_steps),
            "--pick-retries", str(args.pick_retries),
            "--pick-hold-frames", str(args.pick_hold_frames),
            "--place-open-frames", str(args.place_open_frames),
            "--hold-min", str(args.hold_min),
            "--hold-max", str(args.hold_max),
            "--open-threshold", str(args.open_threshold),
            "--out", str(shard_out),
        ]
        if args.save_images:
            cmd.append("--save-images")
        if args.seed is not None:
            cmd.extend(["--seed", str(args.seed), "--seed-per-episode"])
        print(
            f"[launch] worker{i} episodes={shard_eps} out={shard_out} log={shard_log}",
            flush=True,
        )
        logf = shard_log.open("w")
        p = subprocess.Popen(
            cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(repo_root), env=env
        )
        procs.append({
            "worker": i,
            "episodes": shard_eps,
            "proc": p,
            "logf": logf,
            "log": shard_log,
            "out": shard_out,
        })

    shard_meta = []
    shard_results: list[dict] = []
    decomposer_payloads = []
    for info in procs:
        p = info["proc"]
        rc = p.wait()
        info["logf"].close()
        elapsed = time.time() - t0
        print(
            f"[worker{info['worker']}] done rc={rc} elapsed={elapsed:.1f}s "
            f"out={info['out']}",
            flush=True,
        )
        info["rc"] = rc
        found_eps: list[int] = []
        data = None
        if info["out"].exists():
            try:
                data = json.loads(info["out"].read_text())
                decomposer_payloads.append(data)
                results = data.get("results") or []
                shard_results.extend(results)
                found_eps = sorted(int(r.get("episode")) for r in results)
            except Exception as exc:  # noqa: BLE001
                print(f"[worker{info['worker']}] failed to parse JSON: {exc}", flush=True)
        if not found_eps:
            jsonl = info["out"].with_suffix(".jsonl")
            if jsonl.exists():
                results = _load_jsonl(jsonl)
                shard_results.extend(results)
                found_eps = sorted(int(r.get("episode")) for r in results)
        missing = sorted(set(info["episodes"]) - set(found_eps))
        if missing:
            print(f"[worker{info['worker']}] missing episodes={missing}", flush=True)
        if rc != 0:
            print(f"[worker{info['worker']}] FAILED rc={rc}; tail log:", flush=True)
            try:
                print(info["log"].read_text()[-2000:], flush=True)
            except Exception:  # noqa: BLE001
                pass
        shard_meta.append({
            "worker": info["worker"],
            "episodes": info["episodes"],
            "rc": rc,
            "elapsed_s": round(elapsed, 1),
            "out": str(info["out"]),
            "log": str(info["log"]),
            "found_episodes": found_eps,
            "missing_episodes": missing,
        })

    # Merge existing records (e.g. finished episodes of an interrupted run) and
    # prefer fresh results for duplicate (suite, task, episode) keys.
    by_key: dict[tuple, dict] = {}
    if args.merge_existing:
        existing_path = Path(args.merge_existing)
        for r in _load_jsonl(existing_path):
            if r.get("suite") != args.suite or int(r.get("task", -1)) != args.task:
                continue
            by_key[(r.get("suite"), int(r.get("task")), int(r.get("episode")))] = r
    for r in shard_results:
        by_key[(r.get("suite"), int(r.get("task")), int(r.get("episode")))] = r
    results = sorted(
        by_key.values(),
        key=lambda r: (str(r.get("suite")), int(r.get("task", -1)), int(r.get("episode", -1))),
    )

    requested = set(episodes)
    got = {int(r.get("episode")) for r in results}
    missing_overall = sorted(requested - got)
    merged_decomposer = _merge_decomposer(decomposer_payloads)
    partial = any(m["rc"] != 0 or m["missing_episodes"] for m in shard_meta) or bool(missing_overall)
    summary = {
        "config": {
            **{k: v for k, v in vars(args).items() if k != "workers_effective"},
            "workers_effective": len(shards),
        },
        "partial": partial,
        "merge_existing": args.merge_existing or None,
        "wall_total": round(time.time() - t0, 1),
        "workers": shard_meta,
        "decomposer": merged_decomposer,
        "summary": {
            "total": len(results),
            "success": sum(int(r.get("success", False)) for r in results),
            "episodes": [
                {
                    "episode": r.get("episode"),
                    "success": int(bool(r.get("success"))),
                    "steps": r.get("steps", 0),
                    "stages": [
                        (st.get("kind"), st.get("steps"), int(bool(st.get("completed"))), st.get("reason"))
                        for st in (r.get("stages") or [])
                    ],
                }
                for r in results
            ],
        },
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    jsonl_path = out_path.with_suffix(".jsonl")
    with jsonl_path.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = summary["summary"]["success"]
    print(
        f"[done] workers={len(shards)} episodes={episodes} "
        f"success={n_ok}/{len(results)} partial={partial} "
        f"wall_total={summary['wall_total']}s out={out_path}",
        flush=True,
    )
    if partial:
        if missing_overall:
            print(f"[done] missing requested episodes={missing_overall}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
