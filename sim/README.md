# Offline BludrutBrawl Simulator & MAPPO Trainer (`sim/`)

High-speed Python/PyTorch offline environment and **CTDE MAPPO** training pipeline for **AQW Classic (Non-OP) 1v1 & 2v2 PvP**, calibrated 1:1 against real AQW server packets (`sAct`, `stu`, `ct`, `uotls`) and 16-screen `/bludrutbrawl` geometry.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r sim/requirements.txt
```

For Kaggle GPU offloading, also install `kaggle` (`pip install kaggle`) and configure `~/.kaggle/kaggle.json`.

---

## Modules

- [bludrut_team_env.py](bludrut_team_env.py): Unified `1v1 + 2v2` (`N vs N`) BludrutBrawl environment (`SELF_OBS_DIM = 57`, `ENT_OBS_DIM = 38`, `171` total dims for 2v2), true 2-roll AQW Hit/Dodge combat engine, Committed-Dash Sprint physics, `sz_gate` hysteresis, and full curriculum spawns.
- [train_mappo_2v2.py](train_mappo_2v2.py): Recurrent **Entity-Transformer + GRU + Autoregressive 5-Head** MAPPO trainer with PFSP Self-Play, in-RAM Frozen League Anchor, critic warmup, annealed Jump-Start mini-demos, and bit-exact TypeScript weight exporter (`export_weights_2v2_ts`).
- [verify_parity.py](verify_parity.py): Automated verification gate checking exported `src/ai/weights_2v2.ts` integrity (52/52 actor tensors), `171-dim` Python↔TS observation parity, live Node inference across all 5 classes, and AQW 2-roll / sprint physics.
- [combat/classes.py](combat/classes.py) & [data/aqw_classes_spec.json](data/aqw_classes_spec.json): Verified stats, skills, and auras for all 6 Non-OP classes (`Battle Warrior`, `Battle Healer`, `Battle Bard`, `Classic Ninja`, `Classic Defender`, `Classic Dragonlord`).
- [combat/mrm.py](combat/mrm.py): Exact server-verified Mana Recovery Models per class.
- [world/bludrut_map.py](world/bludrut_map.py): Exact 16-screen `/bludrutbrawl` floor bounds, door triggers, graph distances, and `isSolid` corner blocks.

---

## Usage

### 1. Run Parity & Physics Verification
```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python3 sim/verify_parity.py
```

### 2. Local Quick Smoke Test (CPU)
```bash
./scripts/train-2v2.sh --stage 3 --updates 5 --envs 4 --rollout-steps 64 --chunk-len 32 \
  --kills 3 --weapon-rng unstable --prob-1v1 0.35 --local --out-name local_smoke
```

### 3. Full Training Run via Kaggle GPU Offload
Set your own Kaggle kernel slug via `KAGGLE_KERNEL_SLUG` or `--kernel`:
```bash
KAGGLE_KERNEL_SLUG="your_kaggle_user/aqw-pvp-training" \
./scripts/train-2v2.sh \
  --stage 3 --updates 450 --envs 16 --rollout-steps 512 --chunk-len 128 \
  --kills 3 --weapon-rng unstable --prob-1v1 0.35 \
  --lr 1.5e-4 --gamma 0.9965 --gae-lambda 0.97 --ent-coef 0.008 \
  --selfplay-prob 0.25 --selfplay-warmup 40 \
  --league-anchor-prob 0.15 --critic-warmup 20 \
  --bc-coef 0.18 --bc-anneal-end 100 --new-sensor-lr-mult 3.0 \
  --eval-interval 50 --eval-eps 4 \
  --warmstart sim/weights/<prev_run>/bludrut_mappo_2v2_latest.pt \
  --out-name mappo_v6_next --push-only
```
> **Note:** `scripts/train-2v2.sh` bundles all simulator + trainer modules (plus quantized warmstart weights) into a single self-contained `< 1 MB` Kaggle script inside `sim/.kaggle_stage_2v2/` (git-ignored). Checkpoints and logs downloaded into `sim/weights/` are also git-ignored.
