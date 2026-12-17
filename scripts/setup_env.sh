#!/usr/bin/env bash
# 一键配置新机器 / 云服务器环境（Debian / Ubuntu）
# 用法: ./scripts/setup_env.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

need_sudo=""
if [ "$(id -u)" -ne 0 ]; then
  need_sudo="sudo"
fi

if command -v apt-get >/dev/null 2>&1; then
  echo "[1/4] 安装系统依赖（离线渲染 / git / pip）..."
  $need_sudo apt-get update -y
  $need_sudo apt-get install -y \
    git python3 python3-pip \
    libegl1 libegl-mesa0 libosmesa6 libgl1-mesa-dri
else
  echo "[1/4] 非 apt 系统：请手动确认已安装 git / python3 / pip / Mesa EGL/OSMesa 库"
fi

if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "错误：python3 -m pip 不可用，请先安装 pip" >&2
  exit 1
fi

echo "[2/4] 安装 Python 包（可编辑模式）..."
if ! python3 -m pip install -e "$ROOT"; then
  echo "提示：系统 Python 受 PEP 668 保护，尝试 --break-system-packages（或改用 venv）"
  python3 -m pip install --break-system-packages -e "$ROOT"
fi

echo "[3/4] 拉取 Franka Panda 模型..."
bash "$ROOT/scripts/fetch_assets.sh"

echo "[4/4] 检查核心依赖与离屏渲染..."
python3 - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy, PIL, cv2
print("mujoco", mujoco.__version__, "| numpy", numpy.__version__, "| cv2", cv2.__version__)
PY

cat <<'EOF'

环境就绪。下一步：
  export DEEPSEEK_API_KEY=sk-...   # 不设则读 ~/.pi/agent/models.json；离线可用 --mock
  python -m ai_robot.sim.preview
  python -m ai_robot.planner.agent --fast --cmd "把方块放进箱子"
  # 录像：加 --video artifacts/test.mp4；交互：--interactive
EOF
