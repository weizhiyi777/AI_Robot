"""Build a pilot atomic-subtask LIBERO dataset from full-task smol-libero demos.

Source: /hy-tmp/data/HuggingFaceVLA/smol-libero (task1, 50 episodes, 20Hz, full task)
Output: /hy-tmp/data/HuggingFaceVLA/smol-libero-atomic
  - keeps all 50 full-task episodes (task_index=0)
  - adds 4 atomic segments per episode:
      1 pick up the cream cheese box
      2 place the cream cheese box in the basket
      3 pick up the butter
      4 place the butter in the basket

Segmentation uses only dataset proprio/action signals (gripper open/close and
duration), no environment GT coordinates.  Each source trajectory is partitioned
contiguously into pick1 / place1 / pick2 / place2.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 20.0
MIN_CLOSED_LEN = 25   # ignore short failed-grasp/empty re-grasp intervals
LIFT_FRAMES = 30      # pick segment ends this many frames after close command starts
RETREAT_FRAMES = 15   # place segment keeps this many frames after release
FILE_TARGET_FRAMES = 2000

FULL_TASK = "put both the cream cheese box and the butter in the basket"
ATOMIC_TASKS = [
    "pick up the cream cheese box",
    "place the cream cheese box in the basket",
    "pick up the butter",
    "place the butter in the basket",
]
TASKS = [FULL_TASK] + ATOMIC_TASKS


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


def segment_episode(g: pd.DataFrame) -> list[tuple[int, int, int]]:
    """Return [(start, end_exclusive, task_index), ...] 4 atomic segments."""
    g = g.sort_values("frame_index")
    N = len(g)
    a = np.stack(g["action"].values)
    ga = a[:, 6]
    main = find_main_grasp_intervals(ga)
    if len(main) != 2:
        raise RuntimeError(f"expected 2 main closed intervals, got {main}")
    (c0a, c1a), (c0b, c1b) = main
    p1_end = min(c0a + LIFT_FRAMES, c1a)
    p2_start = min(c1a + 1 + RETREAT_FRAMES, N - 1)
    p2_end = min(c0b + LIFT_FRAMES, c1b)
    bounds = [(0, p1_end, 1), (p1_end, p2_start, 2),
              (p2_start, p2_end, 3), (p2_end, N, 4)]
    if any(b <= a for a, b, _ in bounds):
        raise RuntimeError(f"empty segment: {bounds}")
    return bounds


def build(src: Path, out: Path, full_replays: int = 1) -> dict:
    files = sorted((src / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {src}")
    tables = [pq.read_table(p) for p in files]
    src_schema = tables[0].schema
    metadata = src_schema.metadata
    table = pa.concat_tables(tables)
    del tables

    ep_col = np.asarray(table["episode_index"].to_pylist())
    episodes = sorted(int(x) for x in np.unique(ep_col))
    print(f"source files={len(files)} rows={table.num_rows} episodes={len(episodes)}", flush=True)

    # Build slice descriptors in source data order.
    specs = []  # (src_start, src_len, new_task_idx, source_ep)
    base = 0
    # Determine each source episode contiguous slice.
    ep_slices = {}
    for ep in episodes:
        idxs = np.where(ep_col == ep)[0]
        assert np.all(np.diff(idxs) == 1), f"episode {ep} rows not contiguous"
        ep_slices[ep] = (int(idxs[0]), len(idxs))

    # Precompute action frame data for segmentation.
    adf = table.select(["episode_index", "frame_index", "action"]).to_pandas()

    # Full-task episodes first (replayed `full_replays` times for balanced mix).
    for _rep in range(max(1, full_replays)):
        for ep in episodes:
            st, n = ep_slices[ep]
            specs.append((st, n, 0, ep))

    seg_lens = {i: [] for i in range(1, 5)}
    for ep in episodes:
        st, n = ep_slices[ep]
        g = adf[adf.episode_index == ep].sort_values("frame_index")
        assert len(g) == n
        for a, b, tid in segment_episode(g):
            specs.append((st + a, b - a, tid, ep))
            seg_lens[tid].append(b - a)

    total_frames = sum(x[1] for x in specs)
    print(f"output episodes={len(specs)} frames={total_frames}", flush=True)
    for tid in range(1, 5):
        L = np.array(seg_lens[tid])
        print(f"  task{tid} n={len(L)} len min={L.min()} mean={L.mean():.1f} max={L.max()}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    # clean stale data/meta
    for sub in ["data", "meta"]:
        import shutil
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)

    field_idx = {name: src_schema.get_field_index(name) for name in src_schema.names}
    def cast_col(name, values):
        return pa.array(values, type=src_schema.field(field_idx[name]).type)

    # Accumulate output files.
    out_files = []
    buf_tables = []
    buf_count = 0
    file_idx = 0
    global_idx = 0
    ep_meta = []
    new_ep = 0

    def flush_file():
        nonlocal buf_tables, buf_count, file_idx
        if not buf_tables:
            return
        t = pa.concat_tables(buf_tables)
        # enforce original schema + metadata
        t = pa.Table.from_arrays(t.columns, schema=src_schema.with_metadata(metadata))
        p = out / f"data/chunk-000/file-{file_idx:03d}.parquet"
        pq.write_table(t, p, compression="snappy", use_dictionary=True)
        out_files.append((file_idx, t.num_rows))
        buf_tables = []
        buf_count = 0
        file_idx += 1

    for src_start, n, tid, src_ep in specs:
        sl = table.slice(src_start, n)
        new_ep = len(ep_meta)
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
        ep_meta.append(dict(
            episode_index=new_ep,
            data_chunk_index=0,
            data_file_index=file_idx,  # current file will be flushed; correct as long as not flushed mid-ep
            dataset_from_index=global_idx,
            dataset_to_index=global_idx + n,
            tasks=[TASKS[tid]],
            length=n,
            src_episode=src_ep,
            task_index=tid,
        ))
        global_idx += n
        if buf_count >= FILE_TARGET_FRAMES:
            flush_file()
    flush_file()

    # tasks.parquet
    tasks_df = pd.DataFrame({"task_index": list(range(len(TASKS)))}, index=TASKS)
    tasks_df.to_parquet(out / "meta/tasks.parquet")

    # episodes metadata (minimal columns required by LeRobot load_episodes)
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

    # info.json
    info = json.loads((src / "meta/info.json").read_text())
    info["total_episodes"] = len(ep_meta)
    info["total_frames"] = total_frames
    info["total_tasks"] = len(TASKS)
    info["splits"] = {"train": f"0:{len(ep_meta)}"}
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))

    # stats.json: each source frame appears `full_replays` times as full task
    # plus once in the atomic partition.
    stats = json.loads((src / "meta/stats.json").read_text())
    count_scale = max(1, full_replays) + 1
    for k, v in stats.items():
        if isinstance(v, dict) and "count" in v and isinstance(v["count"], list):
            v["count"] = [int(v["count"][0] * count_scale)]
    (out / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    summary = {
        "source": str(src), "out": str(out),
        "full_replays": int(full_replays),
        "total_episodes": len(ep_meta), "total_frames": total_frames,
        "tasks": TASKS,
        "segments_per_task": {str(t): len(seg_lens[t]) for t in range(1, 5)},
        "segment_len_min": {str(t): int(min(seg_lens[t])) for t in range(1, 5)},
        "segment_len_mean": {str(t): round(float(np.mean(seg_lens[t])), 1) for t in range(1, 5)},
        "segment_len_max": {str(t): int(max(seg_lens[t])) for t in range(1, 5)},
        "data_files": out_files,
        "source_episode_map": ep_meta,
    }
    (out / "meta/atomic_pilot_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/hy-tmp/data/HuggingFaceVLA/smol-libero")
    ap.add_argument("--out", default="/hy-tmp/data/HuggingFaceVLA/smol-libero-atomic")
    ap.add_argument("--full-replays", type=int, default=1,
                    help="number of full-task copies (1 = original pilot mix)")
    args = ap.parse_args()
    s = build(Path(args.src), Path(args.out), full_replays=args.full_replays)
    print("DONE", {k: s[k] for k in ["total_episodes", "total_frames", "segments_per_task", "segment_len_min", "segment_len_mean", "segment_len_max"]})


if __name__ == "__main__":
    main()
