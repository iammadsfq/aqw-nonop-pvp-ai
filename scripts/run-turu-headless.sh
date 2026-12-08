#!/usr/bin/env bash
# Launch Turu in Headless mode (0% GPU) with Web Monitor & Control HTTP API.
# Automatically loads .env in project root if present.
#
# Example:
#   ./scripts/run-turu-headless.sh --run-script src/main_1v1.ts
#   AQW_ROOM=84215 AQW_TEAM=red ./scripts/run-turu-headless.sh --user MyBot --server Artix --run-script src/main_1v1.ts
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TURU_DIR="$PROJECT_ROOT/turu"
TURU_BIN="$TURU_DIR/turu"

if [[ ! -x "$TURU_BIN" ]]; then
  echo "[ERROR] Turu binary not found or not executable: $TURU_BIN" >&2
  echo "        Download Turu from https://github.com/muktiarafi/turu and place it at ./turu/turu" >&2
  exit 1
fi

# Load .env defaults without overriding explicitly exported env vars
if [[ -f "$PROJECT_ROOT/.env" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    val="${val%\"}"
    val="${val#\"}"
    val="${val%\'}"
    val="${val#\'}"
    if [[ -z "${!key+x}" ]]; then
      export "$key=$val"
    fi
  done < "$PROJECT_ROOT/.env"
fi

export RUST_LOG="${RUST_LOG:-warn,turu=info}"
export TURU_API_TOKEN="${TURU_API_TOKEN:-change_this_to_a_16_char_minimum_secret}"
MONITOR_ADDR="${TURU_MONITOR:-127.0.0.1:8790}"
API_ADDR="${TURU_API:-127.0.0.1:8791}"

# Resolve relative --run-script path before changing directory into ./turu
ARGS=()
HAS_USER=0
HAS_SERVER=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-script)
      SCRIPT_ARG="${2:-}"
      if [[ -n "$SCRIPT_ARG" && "$SCRIPT_ARG" != /* ]]; then
        SCRIPT_ARG="$(cd "$(dirname "$SCRIPT_ARG")" 2>/dev/null && pwd)/$(basename "$SCRIPT_ARG")"
      fi
      ARGS+=("--run-script" "$SCRIPT_ARG")
      shift 2
      ;;
    --user)
      HAS_USER=1
      ARGS+=("$1" "${2:-}")
      shift 2
      ;;
    --server)
      HAS_SERVER=1
      ARGS+=("$1" "${2:-}")
      shift 2
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

# Auto-populate --user / --server from .env if not passed via CLI
if [[ "$HAS_USER" -eq 0 && -n "${TURU_USER:-}" && "${TURU_USER}" != "YourUsername" ]]; then
  ARGS=("--user" "$TURU_USER" "${ARGS[@]}")
fi
if [[ "$HAS_SERVER" -eq 0 && -n "${TURU_SERVER:-}" ]]; then
  ARGS=("--server" "$TURU_SERVER" "${ARGS[@]}")
fi

cd "$TURU_DIR"
exec ./turu \
  --headless \
  --monitor="$MONITOR_ADDR" \
  --api="$API_ADDR" \
  "${ARGS[@]}"
