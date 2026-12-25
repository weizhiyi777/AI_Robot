"""Build a diverse atomic-subtask LIBERO dataset from the full 40-task dataset.

Why: the first atomic pilot only used 50 task1 demos.  Real-env pick execution
was brittle on unseen layouts.  Here we add:
  - task1 (`put both the cream cheese box and the butter in the basket`, task 7)
    full-task + 4 atomic segments;
  - `libero_object` single-object basket tasks 20-29 (45 episodes each):
      * `cream cheese` -> canonical task1 atomic wording (`cream cheese box`)
      * `butter`       -> canonical task1 atomic wording (`butter`)
      * other 8 objects -> their own pick/place atomic instructions
This keeps the exact task1 objects/instructions but multiplies source layouts
from 50 to 95 (cheese) / 94 (butter) and adds 8 more objects/receptacles.

Source: /hy-tmp/data/HuggingFaceVLA/libero (LeRobot v3.0, 20Hz actions)
Output: /hy-tmp/data/HuggingFaceVLA/smol-libero-atomic-diverse
Segmentation uses only source action[:,6] gripper commands, no GT coordinates.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FPS = 20.0
MIN_CLOSED_LEN = 25
LIFT_FRAMES = 30
RETREAT_FRAMES = 15
FILE_TARGET_FRAMES = 2000

FULL_TASK = "put both the cream cheese box and the butter in the basket"
CORE_ATOMIC = [
    "pick up the cream cheese box",
    "place the cream cheese box in the basket",
    "pick up the butter",
    "place the butter in the basket",
]
# source task index -> object phrase in `libero_object` task instruction
EXTRA_OBJECT_TASKS = [
    (20, "orange juice"),
    (21, "ketchup"),
    (23, "bbq sauce"),
    (24, "alphabet soup"),
    (25, "milk"),
    (26, "salad dressing"),
    (28, "tomato sauce"),
    (29, "chocolate pudding"),
]


def build_task_list():
    tasks = [FULL_TASK] + list(CORE_ATOMIC)
    mapping = {}
    for src_tid, obj in EXTRA_OBJECT_TASKS:
        pick_i = len(tasks)
        tasks.append(f"pick up the {obj}")
        tasks.append(f"place the {obj} in the basket")
        mapping[src_tid] = (pick_i, pick_i + 1)
    return tasks, mapping


def find_main_grasp_intervals(ga: np.ndarray) -> list[tuple[int, int]]:
    closed = ga > 0.5
    intervals = []
    in_c = False
    st = 0
    for i, c in enumerate(closed):
        if c and not in_c:
            st = i
            in_c = True
        elif not c and in_c:
            intervals.append((st, i - 1))
            in_c = False
    if in_c:
        intervals.append((st, len(closed) - 1))
    return [iv for iv in intervals if iv[1] - iv[0] + 1 >= MIN_CLOSED_LEN]


def segment_episode(actions: np.ndarray, src_tid: int, obj_mapping: dict) -> list[tuple[int, int, int]]:
    """Return [(start, end_exclusive, output_task_index), ...]."""
    N = len(actions)
    main = find_main_grasp_intervals(actions[:, 6])
    if src_tid == 7:
        if len(main) != 2:
            raise ValueError(f"task7 expected 2 main grasps, got {main}")
        (c0a, c1a), (c0b, c1b) = main
        p1_end = min(c0a + LIFT_FRAMES, c1a)
        p2_start = min(c1a + 1 + RETREAT_FRAMES, N - 1)
        p2_end = min(c0b + LIFT_FRAMES, c1b)
        bounds = [
            (0, p1_end, 1),
            (p1_end, p2_start, 2),
            (p2_start, p2_end, 3),
            (p2_end, N, 4),
        ]
    else:
        if len(main) != 1:
            raise ValueError(f"task{src_tid} expected 1 main grasp, got {main}")
        (c0, c1) = main[0]
        p_end = min(c0 + LIFT_FRAMES, c1)
        if src_tid == 22:
            pick_tid, place_tid = 1, 2
        elif src_tid == 27:
            pick_tid, place_tid = 3, 4
        else:
            pick_tid, place_tid = obj_mapping[src_tid]
        bounds = [(0, p_end, pick_tid), (p_end, N, place_tid)]
    for a, b, _ in bounds:
        if b <= a:
            raise ValueError(f"empty segment {bounds} (N={N})")
    return bounds


def load_selected_episodes(root: Path, selected_src_tids: list[int]):
    tasks_df = pd.read_parquet(root / "meta/tasks.parquet")
    tid_to_name = {int(row.task_index): str(idx) for idx, row in tasks_df.iterrows()}
    name_to_tid = {v: k for k, v in tid_to_name.items()}
    ep_files = sorted((root / "meta/episodes").glob("chunk-*/*.parquet"))
    if not ep_files:
        raise FileNotFoundError("no meta/episodes parquet")
    ep_parts = []
    for f in ep_files:
        cols = ["episode_index", "length", "tasks", "dataset_from_index", "dataset_to_index"]
        ep_parts.append(pd.read_parquet(f, columns=cols))
    ep_meta = pd.concat(ep_parts, ignore_index=True)
    selected_names = {tid_to_name[t] for t in selected_src_tids}
    selected = []
    for _, row in ep_meta.iterrows():
        task_names = list(row["tasks"])
        if not task_names:
            continue
        name = str(task_names[0])
        if name not in selected_names:
            continue
        src_tid = name_to_tid[name]
        selected.append({
            "src_episode": int(row["episode_index"]),
            "src_task_id": int(src_tid),
            "src_task_name": name,
            "length": int(row["length"]),
            "dataset_from_index": int(row["dataset_from_index"]),
            "dataset_to_index": int(row["dataset_to_index"]),
        })
    # Map dataset global row offsets -> actual parquet shard (metadata file
    # indices are not reliable; LeRobot shards are ordered by global index).
    files = sorted((root / "data").glob("chunk-*/*.parquet"))
    offsets = []
    cursor = 0
    for f in files:
        n = int(pq.read_metadata(f).num_rows)
        offsets.append((cursor, cursor + n, f))
        cursor += n
    def find_file(a: int, b: int) -> Path:
        # binary search on offsets
        lo, hi = 0, len(offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            s0, s1, f = offsets[mid]
            if b <= s0:
                hi = mid - 1
            elif a >= s1:
                lo = mid + 1
            else:
                if a >= s0 and b <= s1:
                    return f
                raise ValueError(f"episode rows [{a},{b}) straddle shard {f} [{s0},{s1})")
        raise ValueError(f"no shard for rows [{a},{b})")
    for item in selected:
        item["file_path"] = str(find_file(item["dataset_from_index"], item["dataset_to_index"]))
    return tid_to_name, ep_meta, selected


def plan_segments(root: Path, selected: list[dict], obj_mapping: dict, max_per_task: int | None = None):
    """Read only action columns for selected files, plan output segments."""
    by_file = defaultdict(list)
    for item in selected:
        by_file[item["file_path"]].append(item)
    plans = []
    rejected = []
    for file_path, items in sorted(by_file.items()):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(path)
        t = pq.read_table(path, columns=["episode_index", "frame_index", "action"])
        ep_arr = t.column("episode_index").to_numpy()
        fr_arr = t.column("frame_index").to_numpy()
        act_col = t.column("action")
        for item in sorted(items, key=lambda x: x["src_episode"]):
            ep = item["src_episode"]
            idxs = np.where(ep_arr == ep)[0]
            if len(idxs) == 0:
                rejected.append({**item, "reason": "no rows in file"})
                continue
            if not np.all(np.diff(idxs) == 1):
                rejected.append({**item, "reason": "episode rows not contiguous"})
                continue
            order = np.argsort(fr_arr[idxs])
            idxs = idxs[order]
            actions = np.stack(act_col.take(idxs).to_pylist()).astype(np.float64)
            try:
                bounds = segment_episode(actions, item["src_task_id"], obj_mapping)
            except Exception as e:  # noqa: BLE001
                rejected.append({**item, "reason": str(e)})
                continue
            segs = [{"start": int(a), "length": int(b - a), "task_index": int(tid)}
                    for a, b, tid in bounds]
            if item["src_task_id"] == 7:
                segs = [{"start": 0, "length": len(actions), "task_index": 0}] + segs
            plans.append({**item, "rows": segs})

    # Cap per source task if requested, keeping deterministic first episodes.
    if max_per_task is not None:
        kept = []
        counts = defaultdict(int)
        for p in plans:
            tid = p["src_task_id"]
            if counts[tid] < max_per_task:
                kept.append(p)
                counts[tid] += 1
            else:
                rejected.append({**p, "reason": f"max_per_task={max_per_task}"})
        plans = kept
    return plans, rejected


def compute_numeric_stats(values: np.ndarray):
    return {
        "min": np.min(values, axis=0).astype(float).tolist(),
        "max": np.max(values, axis=0).astype(float).tolist(),
        "mean": np.mean(values, axis=0).astype(float).tolist(),
        "std": np.std(values, axis=0).astype(float).tolist(),
        "count": [int(values.shape[0])],
        "q01": np.quantile(values, 0.01, axis=0).astype(float).tolist(),
        "q10": np.quantile(values, 0.10, axis=0).astype(float).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).astype(float).tolist(),
        "q90": np.quantile(values, 0.90, axis=0).astype(float).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).astype(float).tolist(),
    }


def build(src: Path, out: Path, selected_src_tids: list[int], include_full: bool = True,
          max_per_task: int | None = None, dry_run: bool = False) -> dict:
    tasks, obj_mapping = build_task_list()
    tid_to_name, _, selected = load_selected_episodes(src, selected_src_tids)
    print(f"selected source episodes: {len(selected)} across tasks {selected_src_tids}", flush=True)
    for tid in selected_src_tids:
        n = sum(1 for x in selected if x["src_task_id"] == tid)
        print(f"  source task {tid}: {n} eps | {tid_to_name[tid]}", flush=True)

    plans, rejected = plan_segments(src, selected, obj_mapping, max_per_task=max_per_task)
    # optional drop full-task copies
    if not include_full:
        for p in plans:
            p["rows"] = [s for s in p["rows"] if s["task_index"] != 0]
        plans = [p for p in plans if p["rows"]]
    total_frames = sum(s["length"] for p in plans for s in p["rows"])
    total_eps = sum(len(p["rows"]) for p in plans)
    task_counts = defaultdict(lambda: {"episodes": 0, "frames": 0, "min_len": 10**9, "max_len": 0})
    src_task_counts = defaultdict(lambda: {"source_eps": 0, "segments": 0, "frames": 0})
    for p in plans:
        sc = src_task_counts[p["src_task_id"]]
        sc["source_eps"] += 1
        sc["segments"] += len(p["rows"])
        sc["frames"] += sum(s["length"] for s in p["rows"])
        for s in p["rows"]:
            c = task_counts[s["task_index"]]
            c["episodes"] += 1
            c["frames"] += s["length"]
            c["min_len"] = min(c["min_len"], s["length"])
            c["max_len"] = max(c["max_len"], s["length"])
    print(f"plan: source_eps={len(plans)} output_eps={total_eps} frames={total_frames} rejected={len(rejected)}", flush=True)
    for tid, c in sorted(task_counts.items()):
        print(f"  task{tid:2d} eps={c['episodes']:4d} frames={c['frames']:6d} len {c['min_len']}-{c['max_len']} | {tasks[tid]}", flush=True)
    if rejected:
        print(f"rejected: {len(rejected)}; first 5:", rejected[:5], flush=True)

    summary = {
        "source": str(src),
        "out": str(out),
        "fps": FPS,
        "min_closed_len": MIN_CLOSED_LEN,
        "lift_frames": LIFT_FRAMES,
        "retreat_frames": RETREAT_FRAMES,
        "include_full": bool(include_full),
        "selected_source_tasks": selected_src_tids,
        "source_task_names": {str(t): tid_to_name[t] for t in selected_src_tids},
        "tasks": tasks,
        "total_source_episodes": len(plans),
        "total_episodes": total_eps,
        "total_frames": total_frames,
        "task_counts": {str(k): {"instruction": tasks[k], **v} for k, v in sorted(task_counts.items())},
        "source_task_counts": {str(k): dict(v) for k, v in sorted(src_task_counts.items())},
        "rejected_count": len(rejected),
        "rejected": rejected,
        "episode_map": [],
    }
    if dry_run:
        return summary

    out.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "meta"):
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)

    # schema from first selected source file (libero schema, no joint column)
    first_path = sorted((src / "data").glob("chunk-*/*.parquet"))[0]
    src_schema = pq.read_schema(first_path)
    src_metadata = src_schema.metadata
    field_idx = {name: src_schema.get_field_index(name) for name in src_schema.names}

    def cast_col(name, values):
        return pa.array(values, type=src_schema.field(field_idx[name]).type)

    out_files = []
    buf_tables = []
    buf_count = 0
    file_idx = 0
    global_idx = 0
    ep_meta = []
    state_chunks = []
    action_chunks = []

    def flush_file():
        nonlocal buf_tables, buf_count, file_idx
        if not buf_tables:
            return
        t = pa.concat_tables(buf_tables)
        t = pa.Table.from_arrays(t.columns, schema=src_schema.with_metadata(src_metadata))
        p = out / f"data/chunk-000/file-{file_idx:03d}.parquet"
        pq.write_table(t, p, compression="snappy", use_dictionary=True)
        out_files.append((file_idx, t.num_rows))
        buf_tables = []
        buf_count = 0
        file_idx += 1

    # Group plans by source file to avoid re-reading the same file.
    plans_by_file = defaultdict(list)
    for p in plans:
        plans_by_file[p["file_path"]].append(p)

    for file_path, items in sorted(plans_by_file.items()):
        path = Path(file_path)
        table = pq.read_table(path)
        ep_arr = table.column("episode_index").to_numpy()
        for p in sorted(items, key=lambda x: x["src_episode"]):
            ep = p["src_episode"]
            idxs = np.where(ep_arr == ep)[0]
            if len(idxs) == 0:
                continue
            assert np.all(np.diff(idxs) == 1), f"episode {ep} rows not contiguous in {path}"
            base = int(idxs[0])
            for seg in p["rows"]:
                n = seg["length"]
                tid = seg["task_index"]
                new_ep = len(ep_meta)
                sl = table.slice(base + seg["start"], n)
                # Keep flush boundaries clean: start a new parquet file if a
                # segment would overflow the target, so data_file_index matches.
                if buf_tables and buf_count + n > FILE_TARGET_FRAMES:
                    flush_file()
                current_file_idx = file_idx
                cols = {}
                for name in src_schema.names:
                    ci = field_idx[name]
                    if name == "episode_index":
                        cols[name] = cast_col(name, [new_ep] * n)
                    elif name == "frame_index":
                        cols[name] = cast_col(name, np.arange(n, dtype=np.int64))
                    elif name == "index":
                        cols[name] = cast_col(name, np.arange(global_idx, global_idx + n, dtype=np.int64))
                    elif name == "task_index":
                        cols[name] = cast_col(name, [tid] * n)
                    elif name == "timestamp":
                        cols[name] = cast_col(name, (np.arange(n, dtype=np.float64) / FPS).tolist())
                    else:
                        cols[name] = sl.column(ci)
                nt = pa.Table.from_arrays([cols[name] for name in src_schema.names], schema=src_schema)
                buf_tables.append(nt)
                buf_count += n

                # collect numeric stats from original source rows
                st = np.stack(sl.column("observation.state").to_pylist()).astype(np.float64)
                ac = np.stack(sl.column("action").to_pylist()).astype(np.float64)
                state_chunks.append(st)
                action_chunks.append(ac)

                ep_meta.append({
                    "episode_index": new_ep,
                    "data_chunk_index": 0,
                    "data_file_index": current_file_idx,
                    "dataset_from_index": global_idx,
                    "dataset_to_index": global_idx + n,
                    "tasks": [tasks[tid]],
                    "length": n,
                    "src_episode": ep,
                    "src_task_id": p["src_task_id"],
                    "task_index": tid,
                })
                summary["episode_map"].append({
                    "episode_index": new_ep,
                    "src_episode": ep,
                    "src_task_id": p["src_task_id"],
                    "task_index": tid,
                    "instruction": tasks[tid],
                    "src_start": int(seg["start"]),
                    "length": int(n),
                })
                global_idx += n
    flush_file()

    tasks_df = pd.DataFrame({"task_index": list(range(len(tasks)))}, index=tasks)
    tasks_df.to_parquet(out / "meta/tasks.parquet")

    ep_dict = {
        "episode_index": [e["episode_index"] for e in ep_meta],
        "data/chunk_index": [e["data_chunk_index"] for e in ep_meta],
        "data/file_index": [e["data_file_index"] for e in ep_meta],
        "dataset_from_index": [e["dataset_from_index"] for e in ep_meta],
        "dataset_to_index": [e["dataset_to_index"] for e in ep_meta],
        "tasks": [e["tasks"] for e in ep_meta],
        "length": [e["length"] for e in ep_meta],
        "meta/episodes/chunk_index": [0 for _ in ep_meta],
        "meta/episodes/file_index": [0 for _ in ep_meta],
    }
    ep_table = pa.Table.from_pydict(ep_dict, schema=pa.schema([
        ("episode_index", pa.int64()),
        ("data/chunk_index", pa.int64()),
        ("data/file_index", pa.int64()),
        ("dataset_from_index", pa.int64()),
        ("dataset_to_index", pa.int64()),
        ("tasks", pa.list_(pa.string())),
        ("length", pa.int64()),
        ("meta/episodes/chunk_index", pa.int64()),
        ("meta/episodes/file_index", pa.int64()),
    ]))
    pq.write_table(ep_table, out / "meta/episodes/chunk-000/file-000.parquet")

    info = json.loads((src / "meta/info.json").read_text())
    info["total_episodes"] = len(ep_meta)
    info["total_frames"] = total_frames
    info["total_tasks"] = len(tasks)
    info["splits"] = {"train": f"0:{len(ep_meta)}"}
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))

    # Stats: recompute state/action precisely; copy image/other stats with
    # updated counts (images are IDENTITY-normalized by SmolVLA).
    stats = json.loads((src / "meta/stats.json").read_text())
    all_states = np.concatenate(state_chunks, axis=0)
    all_actions = np.concatenate(action_chunks, axis=0)
    stats["observation.state"] = compute_numeric_stats(all_states)
    stats["action"] = compute_numeric_stats(all_actions)
    for k, v in stats.items():
        if isinstance(v, dict) and "count" in v and isinstance(v["count"], list):
            v["count"] = [int(total_frames)]
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    summary["data_files"] = out_files
    summary["state_mean"] = stats["observation.state"]["mean"]
    summary["action_mean"] = stats["action"]["mean"]
    (out / "meta/diverse_atomic_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/hy-tmp/data/HuggingFaceVLA/libero")
    ap.add_argument("--out", default="/hy-tmp/data/HuggingFaceVLA/smol-libero-atomic-diverse")
    ap.add_argument("--tasks", default="7,20,21,22,23,24,25,26,27,28,29")
    ap.add_argument("--no-full", action="store_true", help="drop task7 full-task copies")
    ap.add_argument("--max-per-task", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    selected = [int(x) for x in args.tasks.split(",") if x.strip()]
    s = build(Path(args.src), Path(args.out), selected,
              include_full=not args.no_full,
              max_per_task=args.max_per_task,
              dry_run=args.dry_run)
    print("DONE", json.dumps({k: s[k] for k in [
        "total_source_episodes", "total_episodes", "total_frames", "rejected_count"
    ]}, ensure_ascii=False))
    print("task_counts", json.dumps(s["task_counts"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
