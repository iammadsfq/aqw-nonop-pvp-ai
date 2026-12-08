#!/usr/bin/env bash
# Launch Turu client with GUI (native Linux/macOS binary in ./turu/turu)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TURU_DIR="$PROJECT_ROOT/turu"
TURU_BIN="$TURU_DIR/turu"

if [[ ! -x "$TURU_BIN" ]]; then
  echo "[ERROR] Turu binary not found or not executable: $TURU_BIN" >&2
  echo "        Download Turu from https://github.com/muktiarafi/turu and place it at ./turu/turu" >&2
  exit 1
fi

# Resolve relative --run-script path before changing directory into ./turu
ARGS=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--run-script" && $# -ge 2 ]]; then
    SCRIPT_ARG="$2"
    if [[ "$SCRIPT_ARG" != /* ]]; then
      SCRIPT_ARG="$(cd "$(dirname "$SCRIPT_ARG")" 2>/dev/null && pwd)/$(basename "$SCRIPT_ARG")"
    fi
    ARGS+=("--run-script" "$SCRIPT_ARG")
    shift 2
  else
    ARGS+=("$1")
    shift
  fi
done

cd "$TURU_DIR"
exec ./turu "${ARGS[@]}"
