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

echo "[2/4] 安装 Python 包（可编辑模式，含 Web 控制台 + 语音识别依赖）..."
if ! python3 -m pip install -e "${ROOT}[server,voice]"; then
  echo "提示：系统 Python 受 PEP 668 保护，尝试 --break-system-packages（或改用 venv）"
  python3 -m pip install --break-system-packages -e "${ROOT}[server,voice]"
fi

echo "[3/4] 拉取 Franka Panda 模型..."
bash "$ROOT/scripts/fetch_assets.sh"

if [ -r /proc/driver/nvidia/version ] && [ -e /dev/nvidiactl ]; then
  echo "[gpu] 检测到 NVIDIA 设备，尝试启用 GPU 离屏渲染..."
  bash "$ROOT/scripts/setup_gpu_render.sh" || true
fi

echo "[voice] 准备本地语音识别模型（默认 medium，可用 ASR_MODEL=small 覆盖）..."
bash "$ROOT/scripts/setup_asr.sh" "${ASR_MODEL:-medium}" || true

echo "[4/4] 检查核心依赖与离屏渲染..."
python3 - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy, PIL, cv2, fastapi, uvicorn
print("mujoco", mujoco.__version__, "| numpy", numpy.__version__, "| cv2", cv2.__version__, "| fastapi", fastapi.__version__)
try:
    import faster_whisper, zhconv
    print("voice: faster-whisper", faster_whisper.__version__, "| zhconv ok")
except Exception as e:
    print("voice 依赖未就绪:", e)
PY

cat <<'EOF'

环境就绪。下一步：
  export DEEPSEEK_API_KEY=sk-...   # 读取顺序：环境变量 -> ~/.bashrc -> ~/.pi/agent/models.json；离线可用 --mock
  # 非交互 ssh/CI 请写 /etc/environment（KEY=value，不加 export）
  python -m ai_robot.sim.preview
  python -m ai_robot.planner.agent --fast --cmd "把方块放进箱子"
  python -m ai_robot.server --cmd "把方块放进箱子"   # M4 Web 控制台 :8080（GPU 自动 15FPS + 语音输入）
  # 录像：加 --video artifacts/test.mp4；交互：--interactive
EOF
