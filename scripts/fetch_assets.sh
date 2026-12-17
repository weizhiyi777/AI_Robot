#!/usr/bin/env bash
# 拉取本项目的第三方机器人模型（Franka Panda，来自 mujoco_menagerie）。
# 只做 sparse checkout，避免下载整个仓库。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/assets/menagerie/mujoco_menagerie"

if [ -d "$DEST/franka_emika_panda" ]; then
  echo "assets already present: $DEST/franka_emika_panda"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
git clone --filter=blob:none --sparse --depth 1 \
  https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
cd "$DEST"
git sparse-checkout set franka_emika_panda

echo "done: $DEST/franka_emika_panda"
