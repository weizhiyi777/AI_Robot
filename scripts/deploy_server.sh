#!/usr/bin/env bash
# 一键部署云端仿真 / Web 控制台服务（Debian / Ubuntu）
#
# 用法（在仓库根目录执行）：
#   ./scripts/deploy_server.sh   # key 已写在 /etc/environment 或 ~/.bashrc 时直接跑
#   ./scripts/deploy_server.sh --port 8080 --asr-model medium
#   ./scripts/deploy_server.sh --skip-setup   # 环境已装好，只重启服务
#   ./scripts/deploy_server.sh --no-start     # 只装环境，不启动服务
#
# 说明：
#   - 首次建议先 git clone 仓库；脚本会安装系统依赖、Python 依赖、Panda 模型、
#     GPU 离屏渲染依赖和 faster-whisper 模型。
#   - 服务启动后监听 0.0.0.0:<port>，日志写到 ~/ai_robot_server.log，
#     PID 写到 ~/ai_robot_server.pid。
#   - DeepSeek key 读取顺序：环境变量 -> ~/.bashrc 的 export DEEPSEEK_*
#     ->（旧）~/.pi/agent/models.json。key 写在 /etc/environment（推荐，
#     非交互 ssh 也生效）或 ~/.bashrc 时无需额外传参。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PORT="${AI_ROBOT_PORT:-8080}"
ASR_MODEL="${ASR_MODEL:-medium}"
STATE_HZ=30
MAX_RETRIES=2
MOCK=0
NO_START=0
SKIP_SETUP=0

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --port)
      PORT="$2"; shift 2 ;;
    --asr-model)
      ASR_MODEL="$2"; shift 2 ;;
    --state-hz)
      STATE_HZ="$2"; shift 2 ;;
    --max-retries)
      MAX_RETRIES="$2"; shift 2 ;;
    --mock)
      MOCK=1; shift ;;
    --no-start)
      NO_START=1; shift ;;
    --skip-setup)
      SKIP_SETUP=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if ! [[ "$PORT" =~ ^[0-9]+$ ]]; then
  echo "错误：--port 必须是数字，收到: $PORT" >&2
  exit 2
fi

export ASR_MODEL

if [ "$SKIP_SETUP" = 0 ]; then
  echo "==> [1/3] 安装系统与 Python 环境、模型资源（首次可能较久）..."
  bash "$ROOT/scripts/setup_env.sh"
else
  echo "==> [1/3] 跳过环境安装（--skip-setup）"
fi

echo "==> [2/3] 检查服务配置..."
# 非交互 ssh 不会 source ~/.bashrc（开头的 [ -z "$PS1" ] && return 会直接返回），
# 这里手动从 ~/.bashrc 取 DEEPSEEK_*，保证 `ssh host './scripts/deploy_server.sh'` 也能拿到 key。
load_deepseek_env_from_bashrc() {
  local rc="$HOME/.bashrc" name val
  [ -r "$rc" ] || return 0
  for name in DEEPSEEK_API_KEY DEEPSEEK_BASE_URL DEEPSEEK_MODEL; do
    if [ -n "${!name:-}" ]; then continue; fi
    val="$(grep -E "^[[:space:]]*(export[[:space:]]+)?${name}=" "$rc" | tail -n1 \
      | sed -E 's/^[^=]+=//; s/^[[:space:]]+//; s/^("[^"]*"|'"'"'[^'"'"']*'"'"').*/\1/; s/^("|'"'"')//; s/("|'"'"')$//; s/[[:space:]]+#.*$//' || true)"
    if [ -n "$val" ]; then
      printf -v "$name" '%s' "$val"
      export "$name"
      echo "    [key] 从 ~/.bashrc 读取 $name"
    fi
  done
}
load_deepseek_env_from_bashrc

if [ "$MOCK" = 0 ] && [ -z "${DEEPSEEK_API_KEY:-}" ] && [ ! -f "$HOME/.pi/agent/models.json" ]; then
  echo "提示：未检测到 DEEPSEEK_API_KEY（~/.bashrc 里也没有 export DEEPSEEK_API_KEY）。" >&2
  echo "      服务仍会启动，但真实 LLM 决策会失败；可在 ~/.bashrc 加一行" >&2
  echo "        export DEEPSEEK_API_KEY=sk-..." >&2
  echo "      然后重新执行本脚本。" >&2
fi

if [ "$NO_START" = 1 ]; then
  echo "==> 已跳过启动（--no-start）。启动命令："
  echo "    cd \"$ROOT\" && nohup python3 -u -m ai_robot.server --no-stream --state-hz $STATE_HZ --max-retries $MAX_RETRIES --port $PORT --asr-model $ASR_MODEL > ~/ai_robot_server.log 2>&1 & echo \$! > ~/ai_robot_server.pid"
  exit 0
fi

echo "==> [3/3] 启动云端服务..."
PYTHON="${PYTHON:-python3}"
LOG="$HOME/ai_robot_server.log"
PIDFILE="$HOME/ai_robot_server.pid"

# 如果已有旧进程，先优雅停止（只处理本项目记录在 pidfile 的进程）。
if [ -f "$PIDFILE" ]; then
  OLD_PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "${OLD_PID:-}" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "    停止旧服务 PID=$OLD_PID ..."
    kill "$OLD_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$OLD_PID" 2>/dev/null; then
      echo "    旧服务未退出，强制结束 PID=$OLD_PID ..."
      kill -9 "$OLD_PID" 2>/dev/null || true
      sleep 0.5
    fi
  fi
fi

ARGS=(
  -u -m ai_robot.server
  --no-stream
  --state-hz "$STATE_HZ"
  --max-retries "$MAX_RETRIES"
  --port "$PORT"
  --asr-model "$ASR_MODEL"
)
if [ "$MOCK" = 1 ]; then
  ARGS+=(--mock)
fi

cd "$ROOT"
# 清空旧日志，保持与之前部署方式一致。
: > "$LOG"
nohup "$PYTHON" "${ARGS[@]}" < /dev/null >> "$LOG" 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PIDFILE"
echo "    已启动 PID=$NEW_PID，等待健康检查..."

READY=0
for _ in $(seq 1 40); do
  if ! kill -0 "$NEW_PID" 2>/dev/null; then
    echo "错误：服务进程提前退出，日志最后 40 行：" >&2
    tail -40 "$LOG" >&2 || true
    exit 1
  fi
  if "$PYTHON" - "$PORT" <<'HEALTH_PY' >/tmp/ai_robot_health.json 2>/dev/null
import sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/api/health", timeout=2) as r:
    sys.stdout.buffer.write(r.read())
HEALTH_PY
  then
    READY=1
    break
  fi
  sleep 0.5
done

if [ "$READY" = 0 ]; then
  echo "错误：服务在 20 秒内未通过 /api/health 检查，日志最后 40 行：" >&2
  tail -40 "$LOG" >&2 || true
  exit 1
fi

echo "==> 部署完成"
echo "    PID:  $NEW_PID  (已写入 $PIDFILE)"
echo "    日志: $LOG"
echo "    健康检查: $(cat /tmp/ai_robot_health.json 2>/dev/null || echo ok)"
cat <<EOF

下一步（本地电脑执行，替换 SSH 端口和实例地址）：
  ssh -N -L 8080:127.0.0.1:${PORT} -p <SSH端口> root@<实例地址>
  cd /Users/weizhiyi/Code/AI_Robot && .venv/bin/python -m ai_robot.client
  打开 http://127.0.0.1:8090/

云端安全组/防火墙需要放行 ${PORT} 端口（如果走 SSH 隧道，则无需对公网放行）。
EOF
