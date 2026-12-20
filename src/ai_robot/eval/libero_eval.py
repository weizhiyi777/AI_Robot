"""P3：LIBERO 批量评测 runner + 成功率报告。

单任务闭环复用 ``planner.PlannerAgent``（DeepSeek 规划）+ LIBERO 官方
``check_success()`` 判定；本模块只负责批量调度、汇总与报告。

口径（GT / vla / image 三档）见 ``docs/libero-eval.md``；当前实现为
**gt 档**（真值结构化观测，privileged info，不可与纯视觉方法直接对比）。

用法（云端）::

    cd ~/Code/AI_Robot
    .venv-libero/bin/python -m ai_robot.eval.libero_eval \
        --suite libero_spatial --tasks 0-4 --episodes 1

退出码：0 = 全部 trial 正常跑完；1 = 存在 trial 异常（基础设施问题，
结果看报告）。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path


@dataclasses.dataclass
class TrialResult:
    """单个 (suite, task, episode) 试验的结果。"""

    suite: str
    task: int
    episode: int
    instruction: str = ""
    success: bool = False
    rounds: int = 0
    plans: int = 0
    tokens: int = 0
    sim_time: float = 0.0
    wall_s: float = 0.0
    obs_seq: int = 0
    blocks: dict = dataclasses.field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def run_trial(
    suite_name: str,
    task_id: int,
    episode: int = 0,
    *,
    max_rounds: int = 20,
    reasoning_effort: str | None = None,
    use_llm: bool = True,
    obs_mode: str = "gt",
    log=None,
) -> TrialResult:
    """跑单个试验：任务语言 → DeepSeek 多轮规划 → LIBERO 官方判定。

    log: 过程日志回调（默认静默）；传 ``print`` 可看全量 L1/L2 日志。
    每次试验用全新的 backend/agent（线程与任务状态隔离）。
    """
    from ..libero.backend import LiberoBackend
    from ..libero.controller import LiberoController
    from ..planner.agent import PlannerAgent
    from ..planner.deepseek import (
        build_image_system_prompt,
        build_system_prompt,
    )

    log = log or (lambda *a, **k: None)
    res = TrialResult(suite=suite_name, task=task_id, episode=episode)
    backend = None
    t0 = time.perf_counter()
    try:
        backend = LiberoBackend(suite_name, task_id, episode)
        ctrl = LiberoController(backend)
        spec = backend.spec
        res.instruction = backend.instruction
        log(f"[task] {backend.name}")
        log(f"[goal] {res.instruction}")
        log(
            f"[spec] table_z={spec.table_top_z:.3f} "
            f"objects={list(spec.objects)}"
        )
        log(f"       receptacles={list(spec.receptacles)}")

        image_mode = obs_mode == "image"
        agent = PlannerAgent(
            use_llm=use_llm,
            vision=image_mode,
            obs_mode=obs_mode,
            obs_hz=5.0,
            max_rounds=max_rounds,
            reasoning_effort=reasoning_effort,
            backend=backend,
            controller=ctrl,
            spec=spec,
            success_fn=backend.check_success,
            system_prompt=(
                build_image_system_prompt(spec)
                if image_mode
                else build_system_prompt(spec)
            ),
            log=log,
        )
        agent.run(
            interactive=False,
            initial_cmd=res.instruction,
            initial_intent="command",
        )
        res.success = backend.check_success()
        stats = agent.summary()
        res.rounds = int(stats.get("rounds") or 0)
        res.obs_seq = int(stats.get("obs_seq") or 0)
        res.sim_time = float(stats.get("sim_time") or 0.0)
        res.blocks = dict(stats.get("blocks") or {})
        metrics = (agent.stats().get("metrics") or {})
        res.plans = int(metrics.get("plans") or 0)
        res.tokens = int(metrics.get("tokens_total") or 0)
    except Exception as e:  # noqa: BLE001
        res.error = f"{type(e).__name__}: {e}"
        log(f"[eval] trial 异常: {res.error}")
    finally:
        res.wall_s = round(time.perf_counter() - t0, 1)
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
    return res


def parse_tasks(spec: str, n_tasks: int) -> list[int]:
    """解析任务选择：``all`` / ``0-4`` / ``0,2,5``。"""
    text = str(spec).strip().lower()
    if text in ("all", "*"):
        return list(range(n_tasks))
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted({t for t in out if 0 <= t < n_tasks})


def summarize(results: list[TrialResult]) -> dict:
    """聚合成功率（总体 + 分任务）。"""
    n = len(results)
    ok = sum(1 for r in results if r.success)
    by_task: dict[str, dict] = {}
    for r in results:
        d = by_task.setdefault(str(r.task), {"n": 0, "success": 0})
        d["n"] += 1
        d["success"] += int(r.success)
    for d in by_task.values():
        d["rate"] = round(d["success"] / d["n"], 3) if d["n"] else 0.0
    return {
        "n": n,
        "success": ok,
        "success_rate": round(ok / n, 3) if n else 0.0,
        "by_task": by_task,
        "errors": sum(1 for r in results if r.error),
        "tokens_total": sum(r.tokens for r in results),
        "wall_total_s": round(sum(r.wall_s for r in results), 1),
    }


def report_text(results: list[TrialResult], summary: dict) -> str:
    lines = [
        "=== LIBERO 评测报告 ===",
        f"trials={summary['n']} | tokens={summary['tokens_total']} "
        f"| 总墙钟={summary['wall_total_s']}s",
        f"{'task':>5} {'epi':>4} {'ok':>6} {'rounds':>7} "
        f"{'wall':>8} {'tok':>6}  instruction",
    ]
    for r in results:
        err = f"  ERROR={r.error}" if r.error else ""
        lines.append(
            f"{r.task:>5} {r.episode:>4} {str(r.success):>6} "
            f"{r.rounds:>7} {r.wall_s:>8.1f} {r.tokens:>6}  "
            f"{r.instruction[:58]}{err}"
        )
    lines.append(
        f"总计: {summary['success']}/{summary['n']} = "
        f"{summary['success_rate'] * 100:.1f}%"
    )
    per = ", ".join(
        f"task{t}:{d['success']}/{d['n']}"
        for t, d in sorted(summary["by_task"].items())
    )
    if per:
        lines.append(f"分任务: {per}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LIBERO 批量评测（P3）")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument(
        "--tasks",
        default="0-4",
        help='任务选择："0-4" / "0,2,5" / "all"（默认 0-4）',
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="每任务依次跑前 N 个初始状态（每任务最多 50 个）",
    )
    p.add_argument("--max-rounds", type=int, default=20)
    p.add_argument("--reasoning", default=None)
    p.add_argument(
        "--obs-mode",
        choices=("gt", "image"),
        default="gt",
        help="观测口径：gt=结构化真值（P2/P3）；"
        "image=俯视图+名字清单（P4，无位置特权信息）",
    )
    p.add_argument(
        "--mock", action="store_true", help="规则 mock（仅连通性）"
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="打印 agent 全量 L1/L2 日志（默认每 trial 一行结果）",
    )
    p.add_argument(
        "--out",
        default=None,
        help="JSON 报告路径（默认 artifacts/libero_eval_<suite>.json）",
    )
    args = p.parse_args(argv)

    from ..libero import compat

    compat.ensure_torch()
    n_tasks = compat.load_suite(args.suite).get_num_tasks()
    tasks = parse_tasks(args.tasks, n_tasks)
    if not tasks:
        p.error(f"任务选择 {args.tasks!r} 超出范围（共 {n_tasks} 个任务）")
    episodes = max(1, int(args.episodes))
    mode = "mock" if args.mock else f"{args.obs_mode}+deepseek"
    print(
        f"[eval] suite={args.suite} tasks={tasks} "
        f"episodes/task={episodes} mode={mode}"
    )

    results: list[TrialResult] = []
    quiet = None if args.verbose else (lambda *a, **k: None)
    for t in tasks:
        for ep in range(episodes):
            print(f"[trial] task={t} episode={ep} ...", flush=True)
            r = run_trial(
                args.suite,
                t,
                ep,
                max_rounds=args.max_rounds,
                reasoning_effort=args.reasoning,
                use_llm=not args.mock,
                obs_mode=args.obs_mode,
                log=print if args.verbose else quiet,
            )
            results.append(r)
            tail = f" | ERROR={r.error}" if r.error else ""
            print(
                f"  -> success={r.success} rounds={r.rounds} "
                f"wall={r.wall_s}s tokens={r.tokens}{tail}",
                flush=True,
            )

    summary = summarize(results)
    print()
    print(report_text(results, summary))

    out = Path(
        args.out
        or f"artifacts/libero_eval_{args.suite}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "suite": args.suite,
                "mode": mode,
                "config": {
                    "tasks": tasks,
                    "episodes": episodes,
                    "max_rounds": args.max_rounds,
                    "reasoning": args.reasoning,
                    "obs_mode": args.obs_mode,
                },
                "summary": summary,
                "results": [r.as_dict() for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[eval] 报告已写入 {out}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
