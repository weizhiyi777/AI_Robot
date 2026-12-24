"""Run SmolVLA batch evaluation with multiple worker processes.

Each worker loads the policy once and handles a round-robin subset of tasks.
Workers write separate JSONL/JSON files; this wrapper waits for all workers and
merges results into a single summary JSON.  Intended for GPU-idle/CPU-heavy
evaluation loops: 2 workers overlap one worker's CPU render/env/preprocess with
the other worker's GPU inference.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_tasks(spec: str):
    spec = spec.strip()
    if spec == "all":
        return list(range(10))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/hy-tmp/smol_multi_ft2/checkpoints/015000/pretrained_model")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="0")
    ap.add_argument("--flip", default="rot180")
    ap.add_argument("--nact", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=520)
    ap.add_argument("--warmup-open", type=int, default=5)
    ap.add_argument("--exec-mode", default="chunk", choices=["chunk", "select"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True, help="merged summary JSON path")
    ap.add_argument("--log-dir", default="/hy-tmp/logs/parallel_eval")
    args = ap.parse_args()

    tasks = parse_tasks(args.tasks)
    workers = min(args.workers, len(tasks))
    if workers <= 1:
        # just delegate to single-process script
        cmd = [
            sys.executable, "-u", "scripts/smolvla_libero_batch_eval.py",
            "--model", args.model, "--suite", args.suite,
            "--tasks", ",".join(map(str, tasks)), "--episodes", args.episodes,
            "--flip", args.flip, "--nact", str(args.nact),
            "--max-steps", str(args.max_steps), "--warmup-open", str(args.warmup_open),
            "--exec-mode", args.exec_mode, "--out", args.out,
        ]
        raise SystemExit(subprocess.call(cmd))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = out_path.stem
    procs = []
    shard_outputs = []
    t0 = time.time()
    for i in range(workers):
        shard_tasks = tasks[i::workers]
        shard_out = out_path.with_name(f"{tag}.worker{i}.json")
        shard_log = log_dir / f"{tag}.worker{i}.log"
        shard_outputs.append((i, shard_tasks, shard_out, shard_log))
        cmd = [
            sys.executable, "-u", "scripts/smolvla_libero_batch_eval.py",
            "--model", args.model, "--suite", args.suite,
            "--tasks", ",".join(map(str, shard_tasks)), "--episodes", args.episodes,
            "--flip", args.flip, "--nact", str(args.nact),
            "--max-steps", str(args.max_steps), "--warmup-open", str(args.warmup_open),
            "--exec-mode", args.exec_mode, "--out", str(shard_out),
        ]
        print(f"[launch] worker{i} tasks={shard_tasks} log={shard_log}", flush=True)
        logf = shard_log.open("w")
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        procs.append((i, p, logf, shard_log, shard_out))

    results = []
    shard_meta = []
    for i, p, logf, shard_log, shard_out in procs:
        rc = p.wait()
        logf.close()
        print(f"[worker{i}] done rc={rc} elapsed={time.time()-t0:.1f}s out={shard_out}", flush=True)
        shard_meta.append({"worker": i, "rc": rc, "out": str(shard_out), "log": str(shard_log)})
        if shard_out.exists():
            data = json.loads(shard_out.read_text())
            results.extend(data.get("results", []))
        if rc != 0:
            print(f"[worker{i}] FAILED rc={rc}; tail log:", flush=True)
            try:
                print(shard_log.read_text()[-2000:], flush=True)
            except Exception:
                pass

    results.sort(key=lambda r: (r.get("suite", ""), r.get("task", -1), r.get("episode", -1)))
    suites = {}
    for r in results:
        s = suites.setdefault(r["suite"], {"total": 0, "success": 0, "tasks": {}})
        s["total"] += 1
        s["success"] += int(r["success"])
        tk = str(r["task"])
        t = s["tasks"].setdefault(tk, {"total": 0, "success": 0})
        t["total"] += 1
        t["success"] += int(r["success"])
    summary = {
        "config": {**vars(args), "workers_effective": workers},
        "partial": False,
        "workers": shard_meta,
        "wall_total": round(time.time() - t0, 1),
        "summary": {
            "total": len(results),
            "success": sum(int(r["success"]) for r in results),
            "suites": suites,
        },
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] workers={workers} suite={args.suite} tasks={tasks} success={summary['summary']['success']}/{len(results)} wall_total={summary['wall_total']}s out={out_path}", flush=True)
    if any(m["rc"] != 0 for m in shard_meta):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
