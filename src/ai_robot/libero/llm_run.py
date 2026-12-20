"""P2：接 DeepSeek 的 LIBERO 端到端 runner（单任务）。

与 ``scripted.py``（P1，计划硬编码）的区别：计划由 ``PlannerAgent``
（L2/L3 决策层）根据任务语言与结构化观测现场规划，成功判定用 LIBERO
官方 ``check_success()``。

用法（云端）::

    cd ~/Code/AI_Robot
    .venv-libero/bin/python -m ai_robot.libero.llm_run \
        --suite libero_spatial --task 0 --max-rounds 20

退出码：0 = LIBERO 判定成功，1 = 失败。
"""

from __future__ import annotations

import argparse
import time


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="LIBERO + DeepSeek 端到端 runner（P2）"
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
    p.add_argument("--obs-hz", type=float, default=5.0)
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

    from ..planner.agent import PlannerAgent
    from ..planner.deepseek import build_system_prompt
    from .backend import LiberoBackend
    from .controller import LiberoController

    backend = LiberoBackend(args.suite, args.task, args.init_state)
    ctrl = LiberoController(backend)
    spec = backend.spec
    instruction = backend.instruction
    print(f"[task] {backend.name}")
    print(f"[goal] {instruction}")
    print(
        f"[spec] table_z={spec.table_top_z:.3f} "
        f"objects={list(spec.objects)}"
    )
    print(f"       receptacles={list(spec.receptacles)}")

    agent = PlannerAgent(
        use_llm=not args.mock,
        vision=False,
        obs_hz=args.obs_hz,
        max_rounds=args.max_rounds,
        reasoning_effort=args.reasoning,
        backend=backend,
        controller=ctrl,
        spec=spec,
        success_fn=backend.check_success,
        system_prompt=build_system_prompt(spec),
    )

    success = False
    t0 = time.perf_counter()
    try:
        agent.run(
            interactive=False,
            initial_cmd=instruction,
            initial_intent="command",
        )
        success = backend.check_success()
    finally:
        wall = time.perf_counter() - t0
        try:
            stats = agent.summary()
        except Exception:  # noqa: BLE001
            stats = {}
        print()
        print("=== 结果 ===")
        print(f"  LIBERO check_success: {success}")
        print(
            f"  轮次={stats.get('rounds')} | obs_seq={stats.get('obs_seq')}"
            f" | 仿真时间={stats.get('sim_time')}s | 墙钟={wall:.1f}s"
        )
        print(f"  物体终点: {stats.get('blocks')}")
        backend.close()
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
