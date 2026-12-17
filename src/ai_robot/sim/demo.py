"""M1 演示：加载 Panda 场景，步进物理并渲染一帧。

用法:
    python -m ai_robot.sim.demo --steps 500 --out artifacts/m1_frame.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .env import PROJECT_ROOT, PandaSim


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI_Robot M1: Panda MuJoCo scene smoke demo"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "m1_frame.png",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    with PandaSim() as sim:
        sim.step(args.steps)
        img = sim.render(width=args.width, height=args.height)
        state = sim.get_state()
        nq, nu = sim.model.nq, sim.model.nu
        dt = sim.model.opt.timestep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(args.out)

    print(f"saved {args.out} ({img.shape[1]}x{img.shape[0]})")
    print(f"scene: {sim.scene_path}")
    print(f"sim time={state['time']:.3f}s | dt={dt}s | nq={nq} nu={nu}")
    print(f"hand_pos={state['hand_pos'].round(4).tolist()}")


if __name__ == "__main__":
    main()
