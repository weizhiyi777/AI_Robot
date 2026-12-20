"""P2：接 DeepSeek 的 LIBERO 端到端 runner（单任务）。

与 ``scripted.py``（P1，计划硬编码）的区别：计划由 ``PlannerAgent``
（L2/L3 决策层）根据任务语言与结构化观测现场规划，成功判定用 LIBERO
官方 ``check_success()``。批量评测与报告见 ``ai_robot.eval.libero_eval``。

用法（云端）::

    cd ~/Code/AI_Robot
    .venv-libero/bin/python -m ai_robot.libero.llm_run \
        --suite libero_spatial --task 0 --max-rounds 20

退出码：0 = LIBERO 判定成功，1 = 失败。
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="LIBERO + DeepSeek 端到端 runner（P2 单任务）"
    )
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument(
        "--init-state", type=int, default=0, help="初始状态序号"
    )
    p.add_argument(
        "--max-rounds",
        type=int,
        default=20,
        help="单任务最多自动续规划轮数（LIBERO 任务默认 20）",
    )
    p.add_argument(
        "--reasoning",
        default=None,
        help="DeepSeek 推理强度（none/default/low/medium/high）",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="规则 mock（仅验证连通性；M2 规则不认 LIBERO 场景，预期失败）",
    )
    args = p.parse_args(argv)

    from ..eval.libero_eval import run_trial

    res = run_trial(
        args.suite,
        args.task,
        args.init_state,
        max_rounds=args.max_rounds,
        reasoning_effort=args.reasoning,
        use_llm=not args.mock,
        log=print,
    )

    print()
    print("=== 结果 ===")
    print(f"  LIBERO check_success: {res.success}")
    print(
        f"  轮次={res.rounds} | obs_seq={res.obs_seq} | "
        f"仿真时间={res.sim_time}s | 墙钟={res.wall_s}s | "
        f"tokens={res.tokens}"
    )
    print(f"  物体终点: {res.blocks}")
    if res.error:
        print(f"  ERROR: {res.error}")
    return 0 if res.success and not res.error else 1


if __name__ == "__main__":
    raise SystemExit(main())
