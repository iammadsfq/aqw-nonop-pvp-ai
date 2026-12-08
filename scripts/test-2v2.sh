#!/usr/bin/env bash
# ==============================================================================
# Fast 4-Account 2v2 Live Test Launcher (AQW Non-OP Bludrut Brawl via Turu)
# ==============================================================================
# Menjalankan 4 akun sekaligus (BLUE: Warrior+Ninja vs RED: Warrior+Ninja)
# dengan:
#   - Join order terjamin (Blue1 -> Red1 -> Blue2 -> Red2) agar server AQW
#     membagi tim tepat sesuai komposisi (tidak tertukar jadi W+W vs N+N)
#   - Sinkronisasi start di safezone sampai ke-4 akun masuk room
#   - Mode GUI spectate (default: Blue1 GUI + 3 headless 0% GPU)
#   - 4 Web Monitor (http://127.0.0.1:8790..8793) + merged color log live
#   - 1x Ctrl+C langsung mematikan ke-4 bot dengan bersih
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TURU_DIR="$ROOT_DIR/turu"
TURU_BIN="$TURU_DIR/turu"
CONFIG_FILE="$ROOT_DIR/.env.2v2"
SCRIPT_PATH="$ROOT_DIR/src/main_2v2.ts"
PID_FILE="$ROOT_DIR/logs/.test_2v2.pids"
TURU_DATA_DIR="${TURU_DATA_DIR:-$HOME/.local/share/Turu}"
ARMY_DIR="$TURU_DATA_DIR/army"

# CLI override placeholders
CLI_ROOM=""
CLI_SERVER=""
CLI_GUI=""
CLI_TELEMETRY=""
CLI_WAIT=""
CLI_SCRIPT=""
NO_TAIL=0
STOP_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./scripts/test-2v2.sh [OPTIONS]

Options:
  --config <path>      File konfigurasi akun (default: .env.2v2)
  --room <id|random>   Room BludrutBrawl (contoh: 77123, bludrutbrawl-77123, random)
  --server <name>      Override server AQW (contoh: Twilly, Artix, Yorumi)
  --gui <mode>         blue1 | blue2 | red1 | red2 | none | all
  --telemetry          Aktifkan combat telemetry recorder (TELEMETRY=1)
  --no-wait            Jangan tunggu 4 pemain di safezone (WAIT_PLAYERS=0)
  --no-tail            Jangan stream merged log ke terminal (cukup simpan ke logs/)
  --script <path>      Override script TS (default: src/main_2v2.ts)
  --stop               Hentikan proses test-2v2 yang masih berjalan
  -h, --help           Tampilkan bantuan ini

Contoh cepat:
  ./scripts/test-2v2.sh                           # Pakai default .env.2v2
  ./scripts/test-2v2.sh --room 84215 --gui blue1  # Nonton di window Blue1, 3 bot headless
  ./scripts/test-2v2.sh --gui none --telemetry    # 4 bot headless 0% GPU + rekam telemetry
  ./scripts/test-2v2.sh --stop                    # Matikan semua bot 2v2
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)     CONFIG_FILE="$2"; shift 2 ;;
    --room)       CLI_ROOM="$2"; shift 2 ;;
    --server)     CLI_SERVER="$2"; shift 2 ;;
    --gui)        CLI_GUI="$2"; shift 2 ;;
    --telemetry)  CLI_TELEMETRY="1"; shift ;;
    --no-wait)    CLI_WAIT="0"; shift ;;
    --no-tail)    NO_TAIL=1; shift ;;
    --script)     CLI_SCRIPT="$2"; shift 2 ;;
    --stop)       STOP_ONLY=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)
      echo "[ERROR] Opsi tidak dikenal: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

stop_existing() {
  if [[ -f "$PID_FILE" ]]; then
    local stopped=0
    while IFS= read -r pid; do
      [[ -z "$pid" ]] && continue
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        stopped=$((stopped + 1))
      fi
    done < "$PID_FILE"
    rm -f "$PID_FILE"
    rm -f "$ARMY_DIR/pvp_2v2_config.log" "$ARMY_DIR/pvp_2v2_sync.log"
    echo "[✓] Menghentikan $stopped proses test-2v2 yang masih aktif."
  else
    echo "[i] Tidak ada proses test-2v2 aktif (PID file tidak ditemukan)."
  fi
}

if [[ "$STOP_ONLY" -eq 1 ]]; then
  stop_existing
  exit 0
fi

if [[ ! -x "$TURU_BIN" ]]; then
  echo "[ERROR] Binary Turu tidak ditemukan atau tidak executable: $TURU_BIN" >&2
  exit 1
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "[!] File konfigurasi belum ada: $CONFIG_FILE"
  echo "    Jalankan dulu:"
  echo "      cp \"$ROOT_DIR/.env.2v2.example\" \"$ROOT_DIR/.env.2v2\""
  echo "      nano \"$ROOT_DIR/.env.2v2\""
  echo "    Lalu isi 4 akunmu dan jalankan lagi: ./scripts/test-2v2.sh"
  exit 1
fi

# Load config
set -a
# shellcheck disable=SC1090
source "$CONFIG_FILE"
set +a

SERVER="${CLI_SERVER:-${SERVER:-Twilly}}"
ROOM="${CLI_ROOM:-${ROOM:-random}}"
GUI_MODE="${CLI_GUI:-${GUI_MODE:-blue1}}"
WAIT_PLAYERS="${CLI_WAIT:-${WAIT_PLAYERS:-4}}"
TELEMETRY="${CLI_TELEMETRY:-${TELEMETRY:-0}}"
SCRIPT_PATH="${CLI_SCRIPT:-$SCRIPT_PATH}"
TURU_API_TOKEN="${TURU_API_TOKEN:-change_this_to_a_16_char_minimum_secret}"

if [[ ! -f "$SCRIPT_PATH" ]]; then
  echo "[ERROR] Script tidak ditemukan: $SCRIPT_PATH" >&2
  exit 1
fi

# Normalize room name
if [[ "${ROOM,,}" == "random" || -z "$ROOM" ]]; then
  ROOM="bludrutbrawl-$((10000 + RANDOM % 89999))"
elif [[ "${ROOM,,}" != bludrutbrawl* ]]; then
  ROOM="bludrutbrawl-${ROOM}"
fi

# Validate 4 accounts
declare -a SLOTS=("BLUE1" "BLUE2" "RED1" "RED2")
declare -a USERS=("${BLUE1_USER:-}" "${BLUE2_USER:-}" "${RED1_USER:-}" "${RED2_USER:-}")
declare -a PASSES=("${BLUE1_PASS:-}" "${BLUE2_PASS:-}" "${RED1_PASS:-}" "${RED2_PASS:-}")
declare -a CLASSES=("${BLUE1_CLASS:-Battle Warrior}" "${BLUE2_CLASS:-Classic Ninja}" "${RED1_CLASS:-Battle Warrior}" "${RED2_CLASS:-Classic Ninja}")
declare -a TEAMS=("blue" "blue" "red" "red")
# Alternating join order so AQW BludrutBrawl assigns teams cleanly:
#   #1 = BLUE1 (Warrior) -> Team 0 (BLUE)
#   #2 = RED1  (Warrior) -> Team 1 (RED)
#   #3 = BLUE2 (Ninja)   -> Team 0 (BLUE)
#   #4 = RED2  (Ninja)   -> Team 1 (RED)
declare -a ORDERS=(1 3 2 4)
declare -a MON_PORTS=(8790 8791 8792 8793)
declare -a API_PORTS=(8795 8796 8797 8798)

for i in 0 1 2 3; do
  if [[ -z "${USERS[$i]}" || "${USERS[$i]}" == akun_* ]]; then
    echo "[ERROR] ${SLOTS[$i]}_USER di $CONFIG_FILE belum diisi!" >&2
    exit 1
  fi
  if [[ -z "${PASSES[$i]}" || "${PASSES[$i]}" == password_* ]]; then
    echo "[ERROR] ${SLOTS[$i]}_PASS di $CONFIG_FILE belum diisi!" >&2
    exit 1
  fi
done

# Check unique usernames
if [[ "$(printf '%s\n' "${USERS[@]}" | tr '[:upper:]' '[:lower:]' | sort -u | wc -l)" -lt 4 ]]; then
  echo "[ERROR] Ke-4 username akun harus berbeda satu sama lain!" >&2
  exit 1
fi

# Stop any previous test-2v2 run
if [[ -f "$PID_FILE" ]]; then
  stop_existing >/dev/null 2>&1 || true
fi

# Prepare log dir & Turu army sync config
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$ROOT_DIR/logs/2v2-$RUN_ID"
mkdir -p "$LOG_DIR" "$ARMY_DIR"

CFG_LOG="$ARMY_DIR/pvp_2v2_config.log"
SYNC_LOG="$ARMY_DIR/pvp_2v2_sync.log"
: > "$SYNC_LOG"

{
  echo "run_id=$RUN_ID"
  echo "room=$ROOM"
  echo "wait_players=$WAIT_PLAYERS"
  echo "telemetry=$TELEMETRY"
  for i in 0 1 2 3; do
    u_low="${USERS[$i],,}"
    echo "team.${u_low}=${TEAMS[$i]}"
    echo "order.${u_low}=${ORDERS[$i]}"
    if [[ -n "${CLASSES[$i]}" ]]; then
      echo "class.${u_low}=${CLASSES[$i]}"
    fi
  done
} > "$CFG_LOG"

declare -a BOT_PIDS=()
declare -a TAIL_PIDS=()

cleanup() {
  trap - INT TERM EXIT
  echo ""
  echo "[*] Mematikan ke-4 bot 2v2..."
  for pid in "${TAIL_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
  for pid in "${BOT_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
  sleep 0.5
  for pid in "${BOT_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill -9 "$pid" 2>/dev/null || true
  done
  rm -f "$PID_FILE" "$CFG_LOG" "$SYNC_LOG"
  echo "[✓] Semua bot berhenti bersih. Log tersimpan di: $LOG_DIR"
}
trap cleanup INT TERM EXIT

# Banner
echo "========================================================================"
echo "  AQW Non-OP 2v2 Live Test Launcher (v4 Unified Reactive MAPPO)"
echo "========================================================================"
echo "  Server       : $SERVER"
echo "  Room         : $ROOM"
echo "  GUI Mode     : $GUI_MODE"
echo "  Wait Players : $WAIT_PLAYERS (sinkron start di safezone)"
echo "  Telemetry    : $TELEMETRY"
echo "  Log Dir      : $LOG_DIR"
echo "------------------------------------------------------------------------"
printf "  %-6s %-18s %-16s %-8s %s\n" "SLOT" "USER" "CLASS" "MODE" "WEB MONITOR"
for i in 0 1 2 3; do
  slot_low="${SLOTS[$i],,}"
  mode_lbl="headless"
  if [[ "${GUI_MODE,,}" == "all" || "${GUI_MODE,,}" == "$slot_low" ]]; then
    mode_lbl="GUI"
  fi
  printf "  %-6s %-18s %-16s %-8s http://127.0.0.1:%s\n" \
    "${SLOTS[$i]}" "${USERS[$i]}" "${CLASSES[$i]}" "$mode_lbl" "${MON_PORTS[$i]}"
done
echo "========================================================================"
echo "  Join Order: #1 ${USERS[0]} (BLUE) -> #2 ${USERS[2]} (RED) -> #3 ${USERS[1]} (BLUE) -> #4 ${USERS[3]} (RED)"
echo "  Tekan Ctrl+C kapan saja untuk menghentikan ke-4 bot sekaligus."
echo "========================================================================"

: > "$PID_FILE"

# Launch in join-order sequence (0=BLUE1, 2=RED1, 1=BLUE2, 3=RED2) staggered 1.2s
for idx in 0 2 1 3; do
  slot="${SLOTS[$idx]}"
  slot_low="${slot,,}"
  user="${USERS[$idx]}"
  pass="${PASSES[$idx]}"
  mon_port="${MON_PORTS[$idx]}"
  api_port="${API_PORTS[$idx]}"
  log_file="$LOG_DIR/${slot_low}_${user}.log"
  : > "$log_file"

  cmd=("$TURU_BIN")
  if [[ "${GUI_MODE,,}" != "all" && "${GUI_MODE,,}" != "$slot_low" ]]; then
    cmd+=("--headless")
  fi
  cmd+=(
    "--monitor=127.0.0.1:${mon_port}"
    "--api=127.0.0.1:${api_port}"
    "--user" "$user"
    "--server" "$SERVER"
    "--run-script" "$SCRIPT_PATH"
  )

  (
    cd "$TURU_DIR"
    export RUST_LOG="${RUST_LOG:-warn,turu=info}"
    export TURU_API_TOKEN="$TURU_API_TOKEN"
    export TURU_PASSWORD="$pass"
    exec "${cmd[@]}"
  ) >>"$log_file" 2>&1 &

  pid=$!
  BOT_PIDS+=("$pid")
  echo "$pid" >> "$PID_FILE"
  echo "[+] Launched $slot ($user) | PID=$pid | Monitor=http://127.0.0.1:${mon_port}"

  # Stagger login 1.2s agar server AQW tidak rate-limit 4 login bersamaan
  sleep 1.2
done

if [[ "$NO_TAIL" -eq 0 ]]; then
  echo ""
  echo "--- Live Bot Logs (Ctrl+C untuk stop semua) ---"
  C_BLUE1=$'\033[1;34m'
  C_BLUE2=$'\033[0;36m'
  C_RED1=$'\033[1;31m'
  C_RED2=$'\033[0;35m'
  C_RST=$'\033[0m'
  declare -a COLORS=("$C_BLUE1" "$C_BLUE2" "$C_RED1" "$C_RED2")

  for i in 0 1 2 3; do
    slot="${SLOTS[$i]}"
    slot_low="${slot,,}"
    user="${USERS[$i]}"
    color="${COLORS[$i]}"
    log_file="$LOG_DIR/${slot_low}_${user}.log"
    tail -n +1 -F "$log_file" 2>/dev/null | awk -v pfx="${color}[${slot}:${user}]${C_RST}" '
      /\[MAPPO|\[2v2|\[TeamSync|\[ScreenTransition|\[FATAL|\[Telemetry|Web monitor|Control API|Logged in|Connected|Joined|Script|error|ERROR|panic/ {
        print pfx " " $0; fflush();
      }
    ' &
    TAIL_PIDS+=("$!")
  done
fi

# Wait until all 4 bots exit (or Ctrl+C triggers cleanup)
wait "${BOT_PIDS[@]}" 2>/dev/null || true
