#!/usr/bin/env bash
# 配置 LIBERO 评测环境（独立 venv，不污染主环境的 mujoco 4.x）
#
# 背景：
#   - LIBERO pin robosuite==1.4.1，robosuite 要求 mujoco<3.10；
#   - 主环境是 mujoco 4.2.0，两者不能共存于一个 venv；
#   - 已知 mujoco>=3.4 会弄坏 libero_spatial 的部分任务，故钉 mujoco==3.2.3
#     （与 openpi 的 LIBERO lockfile 一致）。
#
# 用法（仓库根目录）：
#   ./scripts/setup_libero_env.sh
#   PYTHON=python3.11 ./scripts/setup_libero_env.sh   # 换解释器（需自带 ensurepip）
#   ./scripts/setup_libero_env.sh --skip-clone        # 已 clone 过 LIBERO
#
# 说明：默认 python3.10（LIBERO/robosuite 生态验证过的版本）。本项目 pyproject
#       写的是 >=3.11，但代码无 3.11 独有特性，故用 --ignore-requires-python 装入。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3.10}"
VENV="$ROOT/.venv-libero"
LIBERO_DIR="$ROOT/third_party/LIBERO"
MUJOCO_PIN="3.2.3"
ROBOSUITE_PIN="1.4.1"
SKIP_CLONE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-clone) SKIP_CLONE=1; shift ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "错误：找不到 $PY（可用 PYTHON=python3.11 覆盖）" >&2
  exit 1
fi

echo "[1/7] 创建 venv: $VENV （$("$PY" -V)）"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
fi
PIP="$VENV/bin/pip"
"$PIP" install --upgrade pip -q

echo "[2/7] 安装仿真依赖（mujoco==$MUJOCO_PIN robosuite==$ROBOSUITE_PIN bddl）..."
"$PIP" install -q \
  "mujoco==$MUJOCO_PIN" \
  "robosuite==$ROBOSUITE_PIN" \
  "bddl==1.0.1" \
  "future==0.18.2" \
  "easydict" \
  "matplotlib" \
  "cloudpickle" \
  "gym==0.25.2" \
  "numpy<2"

if [ "$SKIP_CLONE" = 0 ]; then
  echo "[3/7] 获取 LIBERO 源码 -> $LIBERO_DIR"
  if [ ! -d "$LIBERO_DIR/.git" ]; then
    mkdir -p "$(dirname "$LIBERO_DIR")"
    # 直连 github 可能极慢/挂死，统一加超时；失败换 gh-proxy 镜像
    if ! timeout 180 git clone --depth 1 \
        https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"; then
      echo "    github 直连失败/超时，改用 gh-proxy 镜像..."
      rm -rf "$LIBERO_DIR"
      timeout 300 git clone --depth 1 \
        https://gh-proxy.com/https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
    fi
  else
    echo "    已存在，跳过 clone"
  fi
else
  echo "[3/7] 跳过 clone（--skip-clone）"
fi

echo "[4/7] 安装 libero（--no-deps，跳过 torch/transformers/hydra 等训练重依赖）..."
"$PIP" install -q -e "$LIBERO_DIR" --no-deps
# 部分 setuptools 版本给 LIBERO 生成的 editable finder MAPPING 为空，import 不到；
# 这里直接把仓库根写进 .pth（libero/ 包就在其下）作为兑底并验证。
if ! "$VENV/bin/python" -c "import libero" >/dev/null 2>&1; then
  SITE_DIR="$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
  echo "$LIBERO_DIR" > "$SITE_DIR/libero_local.pth"
  echo "    已写入兑底 .pth: $SITE_DIR/libero_local.pth"
fi
"$VENV/bin/python" -c "import libero; print(f'    libero -> {libero.__file__}')"

echo "[5/7] 安装本项目（--no-deps：依赖已由步骤2/4 装好，避免 opencv-headless 5.x 拉 numpy2）..."
# 不用 --no-deps 的话，未锁版本的 opencv-python-headless 会解析到 5.x，
# 它要求 numpy>=2，而 robosuite/mujoco 3.2.3 栈需要 numpy<2，两者互斥。
"$PIP" install -q -e "$ROOT" --no-deps --ignore-requires-python

echo "[6/7] 初始化 libero 配置（跳过首次 import 的交互提示，数据集放 ${LIBERO_DATA_ROOT:-/hy-tmp}/libero）..."
LIBERO_DATA_ROOT="${LIBERO_DATA_ROOT:-/hy-tmp}"
"$VENV/bin/python" - "$LIBERO_DIR" "$LIBERO_DATA_ROOT" <<'PY'
import os
import pathlib
import sys

libero_repo, data_root = sys.argv[1], sys.argv[2]
root = pathlib.Path(libero_repo) / "libero" / "libero"  # benchmark_root
cfg_dir = pathlib.Path(os.path.expanduser("~/.libero"))
cfg = cfg_dir / "config.yaml"
paths = {
    "benchmark_root": str(root),
    "bddl_files": str(root / "bddl_files"),
    "init_states": str(root / "init_files"),
    "datasets": str(pathlib.Path(data_root) / "libero" / "datasets"),
    "assets": str(root / "assets"),
}
cfg_dir.mkdir(parents=True, exist_ok=True)
if cfg.exists():
    print(f"    已存在 {cfg}，不覆盖")
else:
    import yaml

    cfg.write_text(yaml.safe_dump(paths, allow_unicode=True), encoding="utf-8")
    print(f"    已生成 {cfg}")
for key in ("benchmark_root", "bddl_files", "init_states", "assets"):
    if not pathlib.Path(paths[key]).exists():
        print(f"    [warn] {key} 不存在: {paths[key]}")
pathlib.Path(paths["datasets"]).mkdir(parents=True, exist_ok=True)
print(f"    datasets -> {paths['datasets']}")
PY

echo "[7/7] 自检..."
"$VENV/bin/python" - <<'PY'
import importlib

for mod in ("mujoco", "robosuite", "bddl", "libero", "numpy", "cv2", "PIL"):
    try:
        m = importlib.import_module(mod)
        print(f"  ok  {mod} {getattr(m, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {mod}: {type(e).__name__}: {e}")
        raise SystemExit(1)

import ai_robot  # noqa: E402
print(f"  ok  ai_robot (editable) from {ai_robot.__file__}")
print("LIBERO 环境就绪。下一步：")
print("  .venv-libero/bin/python scripts/spike_libero.py")
PY
