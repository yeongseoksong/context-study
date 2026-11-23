#!/usr/bin/env bash
# 연구실 서버 Ollama 라우터(Caddy :22222)를 SSH 터널로 로컬 포트에 연결한다.
#   사용법 (experiments/ 에서): scripts/tunnel.sh [user] [ssh_port]
#   값은 인자 > 환경변수 > experiments/.env 순으로 읽는다:
#     LAB_SSH_USER, LAB_SSH_HOST(기본 223.194.92.152), LAB_SSH_PORT(기본 22), 
#     LAB_FORWARDS("로컬:서버" 목록, 기본 "11435:22222")
#   GPU별 Ollama는 경로로 구분: localhost:11435/g5, /g6, /g7 (server/Caddyfile)
#   로컬 Ollama(11434)와 겹치지 않게 11435부터 쓴다.
#   종료: Ctrl+C
set -euo pipefail

EXP_DIR="$(cd "$(dirname "$0")/.." && pwd)"  # experiments/ (이 스크립트는 experiments/scripts/ 에 있음)
ENV_FILE="$EXP_DIR/.env"
env_get() { [[ -f "$ENV_FILE" ]] && sed -n "s/^$1=//p" "$ENV_FILE" | tail -1 || true; }

USER_="${1:-${LAB_SSH_USER:-$(env_get LAB_SSH_USER)}}"
HOST="${LAB_SSH_HOST:-$(env_get LAB_SSH_HOST)}"; HOST="${HOST:-223.194.92.152}"
PORT="${2:-${LAB_SSH_PORT:-$(env_get LAB_SSH_PORT)}}"; PORT="${PORT:-22}"
FORWARDS="${LAB_FORWARDS:-$(env_get LAB_FORWARDS | tr -d '"')}"; FORWARDS="${FORWARDS:-11435:22222}"

if [[ -z "$USER_" ]]; then
  echo "SSH 사용자 필요: scripts/tunnel.sh <user> [ssh_port]  (또는 .env에 LAB_SSH_USER=...)" >&2
  exit 1
fi

ARGS=()
echo "터널: $USER_@$HOST:$PORT"
for fw in $FORWARDS; do
  local_port="${fw%%:*}"; remote_port="${fw##*:}"
  if lsof -nP -iTCP:"$local_port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "localhost:$local_port 이미 사용 중 (터널이 이미 떠 있을 수 있음):" >&2
    lsof -nP -iTCP:"$local_port" -sTCP:LISTEN >&2
    exit 1
  fi
  ARGS+=(-L "$local_port:localhost:$remote_port")
  echo "  localhost:$local_port → 서버 localhost:$remote_port   (확인: curl -s localhost:$local_port/g5/api/tags)"
done

exec ssh -N \
  "${ARGS[@]}" \
  -p "$PORT" \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  "$USER_@$HOST"
