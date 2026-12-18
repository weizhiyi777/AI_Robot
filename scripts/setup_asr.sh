#!/usr/bin/env bash
# 下载本地语音识别模型（faster-whisper，默认 medium）到 assets/models/
# 国内网络通过 hf-mirror.com 下载，不访问 huggingface.co
#
# 用法: ./scripts/setup_asr.sh [small|medium|large-v3]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-${ASR_MODEL:-medium}}"
DEST="$ROOT/assets/models/faster-whisper-${MODEL}"

if [ -f "$DEST/model.bin" ]; then
  echo "[asr] 模型已存在: $DEST"
  exit 0
fi

python3 - "$MODEL" "$DEST" <<'PY'
import os
import sys
from pathlib import Path

model = sys.argv[1]
dest = Path(sys.argv[2])
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
try:
    from huggingface_hub import snapshot_download
except Exception as e:
    print(f"[asr] 缺少 huggingface_hub: {e}，请先 pip install -e '.[voice]'", file=sys.stderr)
    sys.exit(1)
repo = f"Systran/faster-whisper-{model}"
print(f"[asr] 下载 {repo} -> {dest} ...", flush=True)
snapshot_download(repo_id=repo, local_dir=str(dest))
print("[asr] 下载完成", flush=True)
PY

echo "[asr] 模型就绪: $DEST"
