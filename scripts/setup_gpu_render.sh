#!/usr/bin/env bash
# 启用 NVIDIA GPU 离屏渲染（无需改动容器 / 宿主机配置）
#
# 原理：容器已有 NVIDIA 设备和 CUDA 运行时，但可能缺少 OpenGL/EGL 用户态图形库。
# 本脚本下载与当前内核驱动完全同版本的 libnvidia-gl-<series>，只把 EGL 所需的
# 4 个用户态库解压到项目 assets/nvidia-gl/（约 44MB），不安装到系统目录。
# 之后 `ai_robot` 启动时会自动引导使用 NVIDIA EGL；没有该目录时自动回退 CPU。
#
# 用法: ./scripts/setup_gpu_render.sh [目标目录]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/assets/nvidia-gl}"

if [ ! -r /proc/driver/nvidia/version ]; then
  echo "未检测到 NVIDIA 驱动（/proc/driver/nvidia/version），将使用 CPU 渲染。" >&2
  exit 1
fi

DRIVER="$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' /proc/driver/nvidia/version | head -1)"
SERIES="${DRIVER%%.*}"
PKG="libnvidia-gl-${SERIES}"
echo "[gpu] 内核驱动版本: ${DRIVER} -> 用户态包 ${PKG}"

if [ -f "$DEST/VERSION" ] && [ "$(cat "$DEST/VERSION")" = "$DRIVER" ] \
   && [ -e "$DEST/lib/libEGL_nvidia.so.0" ]; then
  echo "[gpu] 已存在匹配版本: ${DEST}（跳过下载）"
  exit 0
fi

if ! command -v apt-get >/dev/null 2>&1 || ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "需要 apt-get / dpkg-deb 来下载并解压 NVIDIA 用户态库。" >&2
  exit 1
fi

DEB_VER="$(apt-cache madison "$PKG" 2>/dev/null \
  | awk -v v="$DRIVER" '$3 ~ "^"v"-" {print $3; exit}')"
if [ -z "$DEB_VER" ]; then
  DEB_VER="$(apt-cache madison "$PKG" 2>/dev/null | awk 'NR==1{print $3}')"
  if [ -z "$DEB_VER" ]; then
    echo "apt 源中找不到 ${PKG}，请确认已配置 NVIDIA CUDA 源。" >&2
    exit 1
  fi
  echo "[gpu] 警告: 未找到与内核完全匹配的版本，尝试 ${DEB_VER}" >&2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[gpu] 下载 ${PKG}=${DEB_VER} ..."
(
  cd "$TMP"
  apt-get download "${PKG}=${DEB_VER}" >/dev/null 2>&1 \
    || apt-get download "$PKG" >/dev/null 2>&1
)
DEB="$(ls "$TMP"/${PKG}_*.deb | head -1)"
dpkg-deb -x "$DEB" "$TMP/extract"
SRC="$TMP/extract/usr/lib/x86_64-linux-gnu"

mkdir -p "$DEST/lib"
for lib in \
  "libEGL_nvidia.so.${DRIVER}" \
  "libnvidia-eglcore.so.${DRIVER}" \
  "libnvidia-glsi.so.${DRIVER}" \
  "libnvidia-tls.so.${DRIVER}"; do
  if [ -f "$SRC/$lib" ]; then
    cp -f "$SRC/$lib" "$DEST/lib/"
  else
    # 驱动小版本可能不完全一致，退而求其次取同系列文件
    alt="$(ls "$SRC"/"${lib%%.so.*}"*.so.* 2>/dev/null | head -1 || true)"
    if [ -n "$alt" ]; then
      cp -f "$alt" "$DEST/lib/$(basename "$lib")"
      cp -f "$alt" "$DEST/lib/"
    else
      echo "解压后缺少 ${lib}（包内容不完整）" >&2
      exit 1
    fi
  fi
done
ln -sfn "libEGL_nvidia.so.${DRIVER}" "$DEST/lib/libEGL_nvidia.so.0"
echo "$DRIVER" > "$DEST/VERSION"

echo "[gpu] 完成: $DEST/lib"
echo "[gpu] 启动 ai_robot 时会自动启用 NVIDIA EGL（AI_ROBOT_GPU_RENDER=0 可禁用）"
