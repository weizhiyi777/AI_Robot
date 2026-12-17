"""M2 场景预览：渲染任务场景的 front / wrist 两路相机。

用法:
    python -m ai_robot.sim.preview
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .env import PROJECT_ROOT, PandaSim
from .scene import build_task_model


def main() -> None:
    parser = argparse.ArgumentParser(description="AI_Robot M2: task scene preview")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()

    model = build_task_model()
    with PandaSim(model=model) as sim:
        sim.step(args.steps)
        out_dir = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for cam in ("front", "wrist"):
            img = sim.render(
                width=args.width, height=args.height, camera=cam
            )
            path = out_dir / f"m2_{cam}.png"
            Image.fromarray(img).save(path)
            print(f"saved {path}")

        state = sim.get_state()
        print(
            f"sim time={state['time']:.3f}s | "
            f"hand_pos={state['hand_pos'].round(4).tolist()}"
        )


if __name__ == "__main__":
    main()
