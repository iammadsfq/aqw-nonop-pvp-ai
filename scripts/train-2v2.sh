#!/usr/bin/env bash
# ==============================================================================
# scripts/train-2v2.sh
# Pipeline otomatis merakit single-file bundle 2v2 CTDE MAPPO (termasuk JSON spec
# 6 class Non-OP + SWF map + MRM + BludrutTeamEnv + MAPPO trainer), menjalankan
# training di Kaggle atau lokal, dan mengunduh bobot ke src/ai/weights_2v2.ts.
#
# Contoh:
#   ./scripts/train-2v2.sh --stage 1 --updates 600 --envs 16 --out-name mappo_2v2_stage1_v1
#   ./scripts/train-2v2.sh --stage 2 --updates 600 --warmstart sim/weights/mappo_2v2_stage1_v1/bludrut_mappo_2v2_best.pt --out-name mappo_2v2_stage2_v1
#   ./scripts/train-2v2.sh --stage 1 --updates 10 --envs 4 --local --out-name mappo_2v2_local_test
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

KERNEL_SLUG="${KAGGLE_KERNEL_SLUG:-iammadsfq/aqw-pvp-training}"
STAGE_DIR="sim/.kaggle_stage_2v2"

STAGE=1
UPDATES=800
ENVS=24
ROLLOUT_STEPS=256
CHUNK_LEN=64
EMBED_DIM=96
HIDDEN_DIM=192
PROB_1V1="0.30"
WEAPON_RNG="stable"
KILLS=1
LR="3e-4"
GAMMA="0.998"
GAE_LAMBDA="0.975"
ENT_COEF="0.010"
SELFPLAY_PROB="0.50"
SELFPLAY_WARMUP=100
EVAL_INTERVAL=40
EVAL_EPS=4
SEED=42
OUTPUT_NAME="mappo_v4_stage1"
WARMSTART_FILE=""
LEAGUE_ANCHOR_FILE=""
LEAGUE_ANCHOR_PROB="0.0"
CRITIC_WARMUP=0
COLOSSEUM_MIX="0.0"
BC_COEF="0.0"
BC_ANNEAL_END=0
NEW_SENSOR_LR_MULT="1.0"
RESET_DOOR_WEIGHTS=0
SOFTEN_MOVE_HEADS="1.0"
SOFTEN_COMBAT_HEAD="1.0"
ENABLE_GPU="true"
RUN_LOCAL=0
PUSH_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --updates) UPDATES="$2"; shift 2 ;;
    --envs) ENVS="$2"; shift 2 ;;
    --rollout-steps) ROLLOUT_STEPS="$2"; shift 2 ;;
    --chunk-len) CHUNK_LEN="$2"; shift 2 ;;
    --embed-dim) EMBED_DIM="$2"; shift 2 ;;
    --hidden-dim) HIDDEN_DIM="$2"; shift 2 ;;
    --prob-1v1) PROB_1V1="$2"; shift 2 ;;
    --weapon-rng) WEAPON_RNG="$2"; shift 2 ;;
    --kills) KILLS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --gamma) GAMMA="$2"; shift 2 ;;
    --gae-lambda) GAE_LAMBDA="$2"; shift 2 ;;
    --ent-coef) ENT_COEF="$2"; shift 2 ;;
    --selfplay-prob) SELFPLAY_PROB="$2"; shift 2 ;;
    --selfplay-warmup) SELFPLAY_WARMUP="$2"; shift 2 ;;
    --eval-interval) EVAL_INTERVAL="$2"; shift 2 ;;
    --eval-eps) EVAL_EPS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --out-name) OUTPUT_NAME="$2"; shift 2 ;;
    --kernel) KERNEL_SLUG="$2"; shift 2 ;;
    --warmstart) WARMSTART_FILE="$2"; shift 2 ;;
    --league-anchor) LEAGUE_ANCHOR_FILE="$2"; shift 2 ;;
    --league-anchor-prob) LEAGUE_ANCHOR_PROB="$2"; shift 2 ;;
    --critic-warmup) CRITIC_WARMUP="$2"; shift 2 ;;
    --colosseum-mix) COLOSSEUM_MIX="$2"; shift 2 ;;
    --bc-coef) BC_COEF="$2"; shift 2 ;;
    --bc-anneal-end) BC_ANNEAL_END="$2"; shift 2 ;;
    --new-sensor-lr-mult) NEW_SENSOR_LR_MULT="$2"; shift 2 ;;
    --reset-door-weights) RESET_DOOR_WEIGHTS=1; shift 1 ;;
    --soften-move-heads) SOFTEN_MOVE_HEADS="$2"; shift 2 ;;
    --soften-combat-head) SOFTEN_COMBAT_HEAD="$2"; shift 2 ;;
    --cpu-kaggle) ENABLE_GPU="false"; shift 1 ;;
    --local) RUN_LOCAL=1; shift 1 ;;
    --push-only) PUSH_ONLY=1; shift 1 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

PYTHON_BIN=".venv/bin/python3"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"
OUTPUT_DIR="sim/weights/$OUTPUT_NAME"
mkdir -p "$OUTPUT_DIR"

COLOSSEUM_FLAG=""
DOORS_FLAG=""
if [ "$STAGE" -eq 1 ]; then
  COLOSSEUM_FLAG="--arena-colosseum"
  MODE_DESC="STAGE 1: 2v2 COLOSSEUM (NO DOORS, 10 LEGAL NON-OP COMPS)"
elif [ "$STAGE" -eq 2 ]; then
  COLOSSEUM_FLAG="--arena-colosseum"
  DOORS_FLAG="--colosseum-doors"
  MODE_DESC="STAGE 2: 2v2 COLOSSEUM + SWF DOORS"
else
  MODE_DESC="STAGE 3: 2v2 FULL 16-SCREEN BLUDRUT MAP"
fi

echo "======================================================"
echo "⚙️  2v2 CTDE MAPPO Training Pipeline"
echo "   - Mode         : $MODE_DESC"
echo "   - Updates/Envs : $UPDATES updates x $ENVS envs (B=$((ENVS * 2)) agents) x $ROLLOUT_STEPS steps"
echo "   - Target Kills : First to $KILLS kills"
echo "   - LR / Ent / SP: $LR / $ENT_COEF / $SELFPLAY_PROB (warmup U$SELFPLAY_WARMUP)"
echo "   - Warmstart    : ${WARMSTART_FILE:-None (Fresh)}"
echo "   - LeagueAnchor : ${LEAGUE_ANCHOR_FILE:-None} (prob=$LEAGUE_ANCHOR_PROB)"
echo "   - Output Dir   : $OUTPUT_DIR"
echo "   - Exec Mode    : $([ "$RUN_LOCAL" -eq 1 ] && echo "LOCAL" || echo "KAGGLE OFFLOAD")"
echo "======================================================"

if [ "$RUN_LOCAL" -eq 1 ]; then
  "$PYTHON_BIN" -u sim/train_mappo_2v2.py \
    $COLOSSEUM_FLAG $DOORS_FLAG \
    --num-envs "$ENVS" \
    --rollout-steps "$ROLLOUT_STEPS" \
    --chunk-len "$CHUNK_LEN" \
    --embed-dim "$EMBED_DIM" \
    --hidden-dim "$HIDDEN_DIM" \
    --prob-1v1 "$PROB_1V1" \
    --weapon-rng "$WEAPON_RNG" \
    --num-updates "$UPDATES" \
    --target-kills "$KILLS" \
    --lr "$LR" \
    --gamma "$GAMMA" \
    --gae-lambda "$GAE_LAMBDA" \
    --ent-coef "$ENT_COEF" \
    --selfplay-prob "$SELFPLAY_PROB" \
    --selfplay-warmup "$SELFPLAY_WARMUP" \
    --eval-interval "$EVAL_INTERVAL" \
    --eval-eps "$EVAL_EPS" \
    --seed "$SEED" \
    --warmstart "$WARMSTART_FILE" \
    --league-anchor "$LEAGUE_ANCHOR_FILE" \
    --league-anchor-prob "$LEAGUE_ANCHOR_PROB" \
    --critic-warmup "$CRITIC_WARMUP" \
    --colosseum-mix "$COLOSSEUM_MIX" \
    --bc-coef "$BC_COEF" \
    --bc-anneal-end "$BC_ANNEAL_END" \
    --new-sensor-lr-mult "$NEW_SENSOR_LR_MULT" \
    --soften-move-heads "$SOFTEN_MOVE_HEADS" \
    --soften-combat-head "$SOFTEN_COMBAT_HEAD" \
    --out-dir "$OUTPUT_DIR" \
    --export-ts "$OUTPUT_DIR/weights_2v2.ts"
  cp -f "$OUTPUT_DIR/weights_2v2.ts" src/ai/weights_2v2.ts
  exit 0
fi

KAGGLE_BIN=".venv/bin/kaggle"
[ -x "$KAGGLE_BIN" ] || KAGGLE_BIN="$(command -v kaggle)"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"
cat > "$STAGE_DIR/kernel-metadata.json" << EOF
{
  "id": "$KERNEL_SLUG",
  "title": "AQW PvP Training",
  "code_file": "train_mappo_2v2_bundle.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "$ENABLE_GPU",
  "enable_tpu": "false",
  "enable_internet": "true",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOF

"$PYTHON_BIN" - \
  "$STAGE_DIR/train_mappo_2v2_bundle.py" \
  "$STAGE" "$UPDATES" "$ENVS" "$ROLLOUT_STEPS" "$CHUNK_LEN" "$KILLS" \
  "$LR" "$GAMMA" "$GAE_LAMBDA" "$ENT_COEF" "$SELFPLAY_PROB" "$SELFPLAY_WARMUP" \
  "$EVAL_INTERVAL" "$EVAL_EPS" "$SEED" "$WARMSTART_FILE" "$RESET_DOOR_WEIGHTS" \
  "$EMBED_DIM" "$HIDDEN_DIM" "$PROB_1V1" "$WEAPON_RNG" "$SOFTEN_MOVE_HEADS" "$SOFTEN_COMBAT_HEAD" \
  "$LEAGUE_ANCHOR_FILE" "$LEAGUE_ANCHOR_PROB" "$CRITIC_WARMUP" "$COLOSSEUM_MIX" "$BC_COEF" "$BC_ANNEAL_END" "$NEW_SENSOR_LR_MULT" << 'PYEOF'
import base64
import io
import lzma
import pathlib
import sys
import zlib
import torch

(
    out_file, stage, updates, envs, rollout, chunk_len, kills,
    lr, gamma, gae_lambda, ent_coef, sp_prob, sp_warmup, eval_int, eval_eps, seed, ws_path, reset_doors,
    embed_dim, hidden_dim, prob_1v1, weapon_rng, soften_move_heads, soften_combat_head,
    anchor_path, anchor_prob, critic_warmup, colosseum_mix, bc_coef, bc_anneal_end, new_sensor_lr_mult
) = sys.argv[1:]

def strip_future(text: str) -> str:
    return "\n".join(
        l for l in text.splitlines()
        if not l.strip().startswith("from __future__ import annotations")
    )

def slice_from_marker(path_str: str, marker: str) -> str:
    lines = pathlib.Path(path_str).read_text(encoding="utf-8").splitlines()
    idx = next(i for i, l in enumerate(lines) if marker in l) - 1
    return "\n".join(lines[idx:])

spec_json_b64 = base64.b64encode(zlib.compress(pathlib.Path("sim/data/aqw_classes_spec.json").read_bytes(), 9)).decode("ascii")
map_src = strip_future(pathlib.Path("sim/world/bludrut_map.py").read_text(encoding="utf-8"))
mrm_src = strip_future(pathlib.Path("sim/combat/mrm.py").read_text(encoding="utf-8"))
cls_src = slice_from_marker("sim/combat/classes.py", "CLASS_ORDER:")
env_src = slice_from_marker("sim/bludrut_team_env.py", "1. CONSTANTS & DIMENSIONS")
trn_src = slice_from_marker("sim/train_mappo_2v2.py", "1. DISCRETE MOVEMENT TABLES")
# Strip the __main__ block from trn_src and replace with Kaggle entrypoint
trn_src = trn_src.split('if __name__ == "__main__":')[0]

def _pack_ckpt(path_str: str, skip_critic: bool, bits: int = 8, use_lzma: bool = False) -> str:
    ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    qmax = (1 << (bits - 1)) - 1
    sd_compact = {}
    for k, v in sd.items():
        if k.startswith("critic."):
            continue
        if skip_critic and k.startswith("critic_"):
            continue
        if torch.is_floating_point(v) and v.ndim >= 2:
            vf = v.float()
            max_abs = vf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / float(qmax)
            q = torch.round(vf / scale).clamp(-qmax, qmax).to(torch.int8)
            if bits <= 4:
                qf = (q.flatten() + 8).to(torch.uint8)
                if qf.numel() % 2 == 1:
                    qf = torch.cat([qf, torch.zeros(1, dtype=torch.uint8)])
                packed = (qf[0::2] << 4) | qf[1::2]
                sd_compact[k] = {"_q4": True, "w": packed, "shape": tuple(v.shape), "s": scale.half()}
            else:
                sd_compact[k] = {"_q8": True, "w": q, "s": scale.half()}
        elif torch.is_floating_point(v):
            sd_compact[k] = v.half()
        else:
            sd_compact[k] = v
    buf = io.BytesIO()
    torch.save({"model": sd_compact}, buf)
    raw = buf.getvalue()
    comp = lzma.compress(raw, preset=6) if use_lzma else zlib.compress(raw, 9)
    return base64.b64encode(comp).decode("ascii")

has_anchor = bool(anchor_path and pathlib.Path(anchor_path).is_file() and float(anchor_prob) > 0.0)
ws_b64 = ""
if ws_path and pathlib.Path(ws_path).is_file():
    if has_anchor:
        ws_b64 = _pack_ckpt(ws_path, skip_critic=True, bits=6, use_lzma=True)
        print(f"[✓] Embedded actor-only per-row int6+lzma warmstart ({len(ws_b64):,} chars base64)")
    else:
        ws_b64 = _pack_ckpt(ws_path, skip_critic=False, bits=8, use_lzma=False)
        if len(ws_b64) > 780_000:
            ws_b64 = _pack_ckpt(ws_path, skip_critic=True, bits=8, use_lzma=False)
            print(f"[✓] Embedded actor-only per-row int8+zlib warmstart ({len(ws_b64):,} chars base64)")
        else:
            print(f"[✓] Embedded per-row int8+zlib warmstart ({len(ws_b64):,} chars base64)")

anchor_b64 = ""
if has_anchor:
    anchor_b64 = _pack_ckpt(anchor_path, skip_critic=True, bits=4, use_lzma=True)
    print(f"[✓] Embedded frozen League Anchor per-row int4+lzma ({len(anchor_b64):,} chars base64)")

stage_int = int(stage)
arena_col = "True" if stage_int in (1, 2) else "False"
col_doors = "True" if stage_int == 2 else "False"

bundle = f'''#!/usr/bin/env python3
"""AUTO-GENERATED SELF-CONTAINED 2v2 CTDE MAPPO KAGGLE BUNDLE"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import sys
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

BASE_WEIGHTS_B64 = """{ws_b64}"""
ANCHOR_WEIGHTS_B64 = """{anchor_b64}"""
_SPEC_JSON_B64 = """{spec_json_b64}"""

# ==============================================================================
# MODULE 1: sim/world/bludrut_map.py
# ==============================================================================
{map_src}

# ==============================================================================
# MODULE 2: sim/combat/mrm.py
# ==============================================================================
{mrm_src}

# ==============================================================================
# MODULE 3: sim/combat/classes.py
# ==============================================================================
{cls_src}

EMBEDDED_CLASSES_SPEC_JSON = zlib.decompress(base64.b64decode(_SPEC_JSON_B64)).decode("utf-8")

# ==============================================================================
# MODULE 4: sim/bludrut_team_env.py
# ==============================================================================
{env_src}

# ==============================================================================
# MODULE 5: sim/train_mappo_2v2.py
# ==============================================================================
{trn_src}

if __name__ == "__main__":
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    parser = build_arg_parser()
    cli = [
        "--num-envs", "{envs}",
        "--rollout-steps", "{rollout}",
        "--chunk-len", "{chunk_len}",
        "--embed-dim", "{embed_dim}",
        "--hidden-dim", "{hidden_dim}",
        "--prob-1v1", "{prob_1v1}",
        "--weapon-rng", "{weapon_rng}",
        "--num-updates", "{updates}",
        "--target-kills", "{kills}",
        "--lr", "{lr}",
        "--gamma", "{gamma}",
        "--gae-lambda", "{gae_lambda}",
        "--ent-coef", "{ent_coef}",
        "--selfplay-prob", "{sp_prob}",
        "--selfplay-warmup", "{sp_warmup}",
        "--league-anchor-prob", "{anchor_prob}",
        "--critic-warmup", "{critic_warmup}",
        "--colosseum-mix", "{colosseum_mix}",
        "--bc-coef", "{bc_coef}",
        "--bc-anneal-end", "{bc_anneal_end}",
        "--new-sensor-lr-mult", "{new_sensor_lr_mult}",
        "--eval-interval", "{eval_int}",
        "--eval-eps", "{eval_eps}",
        "--seed", "{seed}",
        "--soften-move-heads", "{soften_move_heads}",
        "--soften-combat-head", "{soften_combat_head}",
        "--out-dir", ".",
        "--export-ts", "weights_2v2.ts",
    ]
    if {arena_col}:
        cli.append("--arena-colosseum")
    if {col_doors}:
        cli.append("--colosseum-doors")
    if {int(reset_doors) == 1}:
        cli.append("--reset-door-weights")
    args = parser.parse_args(cli)
    train_mappo_2v2(args)
'''

pathlib.Path(out_file).write_text(bundle, encoding="utf-8")
print(f"[✓] Generated self-contained 2v2 Kaggle bundle: {out_file} ({len(bundle.splitlines())} lines)")
PYEOF

echo "🚀 Pushing 2v2 MAPPO bundle to Kaggle ($KERNEL_SLUG)..."
"$KAGGLE_BIN" kernels push -p "$STAGE_DIR"

if [ "$PUSH_ONLY" -eq 1 ]; then
  echo "✅ Pushed (--push-only). Check with: $KAGGLE_BIN kernels status $KERNEL_SLUG"
  exit 0
fi

sleep 10
while true; do
  STATUS_OUTPUT=$("$KAGGLE_BIN" kernels status "$KERNEL_SLUG" 2>&1 || true)
  echo "[$(date '+%H:%M:%S')] $STATUS_OUTPUT"
  if echo "$STATUS_OUTPUT" | grep -qi "KernelWorkerStatus.COMPLETE"; then
    echo "✅ 2v2 Training selesai di Kaggle!"
    break
  elif echo "$STATUS_OUTPUT" | grep -qi "KernelWorkerStatus.ERROR"; then
    echo "❌ 2v2 Training GAGAL di Kaggle! Mengunduh log..."
    "$KAGGLE_BIN" kernels output "$KERNEL_SLUG" -p "$OUTPUT_DIR" || true
    rm -rf "$STAGE_DIR"
    exit 1
  fi
  sleep 25
done

echo "📥 Mengunduh output artifact ke $OUTPUT_DIR..."
"$KAGGLE_BIN" kernels output "$KERNEL_SLUG" -p "$OUTPUT_DIR"
rm -rf "$STAGE_DIR"

if [ -f "$OUTPUT_DIR/weights_2v2.ts" ]; then
  cp -v "$OUTPUT_DIR/weights_2v2.ts" src/ai/weights_2v2.ts
fi
echo "✨ Selesai! Output tersimpan di $OUTPUT_DIR"
