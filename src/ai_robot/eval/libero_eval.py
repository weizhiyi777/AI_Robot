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
    #: 执行方式（P5-1）：hand=DeepSeek+手工技能 / vla=OpenVLA-OFT 端到端
    exec_mode: str = "hand"
    vla_steps: int = 0
    vla_requeries: int = 0
    #: P5-2 hybrid：DeepSeek 图像调用次数 / 视觉伺服步数 / 伺服触发次数
    hybrid_calls: int = 0
    servo_steps: int = 0
    servo_runs: int = 0
    #: Agent 工具调用次数（如 retry_grasp）
    tool_calls: int = 0

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


#: 进程级模型缓存（加载 ~20s + int8 显存 8.5GB，多个 trial 共享一份）
_VLA_CACHE: dict = {}


def _get_vla(quant: str = "8bit"):
    """获取进程内共享的 OpenVLAOFT 实例（懒加载）。"""
    if "inst" not in _VLA_CACHE:
        from ..vla import OpenVLAOFT

        _VLA_CACHE["inst"] = OpenVLAOFT(quant=quant)
    return _VLA_CACHE["inst"]


def run_trial(
    suite_name: str,
    task_id: int,
    episode: int = 0,
    *,
    max_rounds: int = 20,
    reasoning_effort: str | None = None,
    use_llm: bool = True,
    obs_mode: str = "gt",
    exec_mode: str = "hand",
    vla_quant: str = "8bit",
    hybrid_check_every: int = 3,
    hybrid_servo: bool = True,
    hybrid_tools: bool = True,
    on_demand_render: bool = True,
    async_checks: bool = True,
    log=None,
) -> TrialResult:
    """跑单个试验，返回结果。

    - ``exec_mode="hand"``（默认）：DeepSeek 多轮规划 + 手工技能（P1-P4）
    - ``exec_mode="vla"``：OpenVLA-OFT 端到端执行（P5-1，无 LLM 规划）
    - ``exec_mode="hybrid"``：DeepSeek 纯图像拆解/监督 + VLA + 视觉伺服（P5-2）

    log: 过程日志回调（默认静默）；传 ``print`` 可看全量 L1/L2 日志。
    每次试验用全新的 backend/agent（线程与任务状态隔离）。
    """
    from ..libero.backend import LiberoBackend

    log = log or (lambda *a, **k: None)
    res = TrialResult(
        suite=suite_name, task=task_id, episode=episode,
        exec_mode=exec_mode,
    )
    backend_holder: list = [None]  # try 外持有，保证异常也能 close
    t0 = time.perf_counter()
    try:
        if exec_mode in ("vla", "hybrid"):
            # P5-1/P5-2：VLA 系列。图像须 256x256（训练原始分辨率），
            # 官方 num_steps_wait/max_steps 口径见 VlaSkill / HybridVlaSkill。
            from ..skills.vla_skill import VlaSkill

            backend = LiberoBackend(
                suite_name,
                task_id,
                episode,
                width=256,
                height=256,
                on_demand_render=on_demand_render,
            )
            backend_holder[0] = backend
            res.instruction = backend.instruction
            log(f"[task] {backend.name}")
            log(f"[goal] {res.instruction}")
            if exec_mode == "vla":
                skill = VlaSkill(backend, _get_vla(vla_quant), log=log)
            else:
                from ..skills.vla_hybrid import HybridVlaSkill

                skill = HybridVlaSkill(
                    backend,
                    _get_vla(vla_quant),
                    check_every_chunks=hybrid_check_every,
                    async_checks=async_checks,
                    servo_enabled=hybrid_servo,
                    retry_enabled=hybrid_tools,
                    log=log,
                )
            stats = skill.run(res.instruction)
            res.success = bool(stats["success"])
            res.vla_steps = int(stats["steps"])
            res.vla_requeries = int(stats["requeries"])
            res.sim_time = float(stats.get("sim_time") or 0.0)
            if exec_mode == "hybrid":
                res.rounds = int(stats.get("checks") or 0)
                res.tokens = int(stats.get("deepseek_tokens") or 0)
                res.plans = 1 if stats.get("stages") else 0
                res.hybrid_calls = int(stats.get("hybrid_calls") or 0)
                res.servo_steps = int(stats.get("servo_steps") or 0)
                res.servo_runs = int(stats.get("servo_runs") or 0)
                res.tool_calls = int(stats.get("tool_calls") or 0)
        else:
            _run_hand_trial(res, backend_holder, log, {
                "max_rounds": max_rounds,
                "reasoning_effort": reasoning_effort,
                "use_llm": use_llm,
                "obs_mode": obs_mode,
                "on_demand_render": on_demand_render,
            })
    except Exception as e:  # noqa: BLE001
        res.error = f"{type(e).__name__}: {e}"
        log(f"[eval] trial 异常: {res.error}")
    finally:
        res.wall_s = round(time.perf_counter() - t0, 1)
        backend = backend_holder[0]
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass
    return res


def _run_hand_trial(
    res: TrialResult,
    backend_holder: list,
    log,
    opts: dict,
) -> None:
    """P1-P4 主线：DeepSeek 规划 + 手工技能（原 run_trial 主体）。"""
    from ..libero.backend import LiberoBackend
    from ..libero.controller import LiberoController
    from ..planner.agent import PlannerAgent
    from ..planner.deepseek import (
        build_image_system_prompt,
        build_system_prompt,
    )

    obs_mode = opts["obs_mode"]
    backend = LiberoBackend(
        res.suite,
        res.task,
        res.episode,
        on_demand_render=bool(opts.get("on_demand_render", True)),
    )
    backend_holder[0] = backend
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
        use_llm=opts["use_llm"],
        vision=image_mode,
        obs_mode=obs_mode,
        obs_hz=5.0,
        max_rounds=opts["max_rounds"],
        reasoning_effort=opts["reasoning_effort"],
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
        extra = ""
        if r.exec_mode == "vla":
            extra = f" vla_steps={r.vla_steps}"
        elif r.exec_mode == "hybrid":
            extra = (
                f" vla_steps={r.vla_steps}"
                f" checks={r.rounds}"
                f" calls={r.hybrid_calls}"
                f" servo_steps={r.servo_steps}"
                f" servo_runs={r.servo_runs}"
                f" tool_calls={r.tool_calls}"
            )
        lines.append(
            f"{r.task:>5} {r.episode:>4} {str(r.success):>6} "
            f"{r.rounds:>7} {r.wall_s:>8.1f} {r.tokens:>6}  "
            f"{r.instruction[:58]}{extra}{err}"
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
        "image=俯视图+名字清单（P4，无位置特权信息）；"
        "仅 hand 档生效",
    )
    p.add_argument(
        "--exec-mode",
        choices=("hand", "vla", "hybrid"),
        default="hand",
        help="执行方式：hand=DeepSeek+手工技能（P1-P4）；"
        "vla=OpenVLA-OFT 端到端（P5-1，忽略 --obs-mode）；"
        "hybrid=DeepSeek纯图像拆解/监督+VLA+视觉伺服（P5-2）",
    )
    p.add_argument(
        "--hybrid-check-every",
        type=int,
        default=3,
        help="hybrid 模式每隔多少个 VLA chunk 调用一次 DeepSeek 图像监督",
    )
    p.add_argument(
        "--hybrid-no-servo",
        action="store_true",
        help="hybrid 模式关闭视觉伺服（保留工具，用于对照）",
    )
    p.add_argument(
        "--hybrid-no-tools",
        action="store_true",
        help="hybrid 模式关闭所有工具（仅 DeepSeek 纯图像拆解/监督 + VLA）",
    )
    p.add_argument(
        "--vla-quant",
        choices=("8bit", "4bit"),
        default="8bit",
        help="VLA 权重量化（exec-mode=vla 时生效）",
    )
    p.add_argument(
        "--no-on-demand-render",
        action="store_true",
        help="关闭按需渲染，回退每步渲染相机 obs（用于对照）",
    )
    p.add_argument(
        "--sync-checks",
        action="store_true",
        help="hybrid 模式同步等待 DeepSeek 监督（关闭异步，用于对照）",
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
    if args.exec_mode == "vla":
        mode = f"vla+openvla-oft-{args.vla_quant}"
    elif args.exec_mode == "hybrid":
        mode = (
            f"hybrid+vla({args.vla_quant})+deepseek-vision"
            + ("" if not args.hybrid_no_servo else "-no-servo")
            + ("" if not args.hybrid_no_tools else "-no-tools")
        )
    else:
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
                exec_mode=args.exec_mode,
                vla_quant=args.vla_quant,
                hybrid_check_every=args.hybrid_check_every,
                hybrid_servo=(not args.hybrid_no_servo) and (not args.hybrid_no_tools),
                hybrid_tools=not args.hybrid_no_tools,
                on_demand_render=not args.no_on_demand_render,
                async_checks=not args.sync_checks,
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
                    "exec_mode": args.exec_mode,
                    "vla_quant": args.vla_quant,
                    "hybrid_check_every": args.hybrid_check_every,
                    "hybrid_servo": (not args.hybrid_no_servo) and (not args.hybrid_no_tools),
                    "hybrid_tools": not args.hybrid_no_tools,
                    "on_demand_render": not args.no_on_demand_render,
                    "async_checks": not args.sync_checks,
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
