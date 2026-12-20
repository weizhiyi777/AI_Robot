#!/bin/bash
BASE="https://hf-mirror.com/moojink/openvla-7b-oft-finetuned-libero-spatial/resolve/main"
DST="/hy-tmp/models/oft-spatial"
mkdir -p "$DST"
cd "$DST"
# 照 object 目录的文件清单（moojink 全套），逐个 curl 下载
for f in $(find /hy-tmp/models/oft-object -maxdepth 1 -type f -printf "%f\n"); do
  if [ -f "$f" ]; then echo "SKIP $f"; continue; fi
  echo "GET $f"
  curl -fL --retry 5 --retry-delay 3 --max-time 1800 -o "$f" "$BASE/$f" || echo "FAIL $f"
done
echo "ALL_DONE"
