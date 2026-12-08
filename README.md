# AQW Classic (Non-OP) PvP AI

A **100% Pure End-to-End Reinforcement Learning** PvP AI bot for **AdventureQuest Worlds (AQW) Classic / Non-OP PvP** (`1v1` and `2v2` in `/bludrutbrawl`, scalable to `3v3`), powered by [**Turu**](https://github.com/muktiarafi/turu)'s headless Ruffle AVM2 engine.

Zero hardcoded combat heuristics, zero targeting overrides, zero external runtime dependencies — the TypeScript runtime executes a bit-exact **Entity-Transformer + GRU + Autoregressive 5-Head** neural policy directly inside Turu.

---

## Highlights

- **Unified 1v1 & 2v2 Pure RL Policy (`v6.3 U350`):**
  - Single shared actor network (`57` self features + `3 × 38` entity features = `171` dims, `52` float32 tensors) trained via **CTDE MAPPO** with PFSP Self-Play & Frozen League Anchor.
  - Supports all **5 legal 1v1/2v2 Non-OP classes**: **Battle Warrior**, **Battle Bard**, **Classic Ninja**, **Classic Defender**, and **Classic Dragonlord** *(with **Battle Healer** already modeled in `sim/` for upcoming 3v3)*.
  - Zero runtime NPM dependencies — pure TypeScript inference (`src/ai/nn_inference_2v2.ts`) verified bit-exact (`0.00e+00`) against PyTorch weights and `0.000e+0` observation parity against the offline Python simulator.
- **AQW-Faithful Combat & Movement Physics:**
  - True **2-roll AQW combat engine** (independent Hit Chance / Miss roll followed by independent Defender Evasion roll, `-100%` hit chance on Ninja `Shadowblade`, guaranteed-hit `Prepared Strike` & pure DoT/HoT exceptions).
  - Exact 16-screen `/bludrutbrawl` floor bounds, door trigger zones, `isSolid` corner blocks, committed-dash Flash sprint (`speed=24`, `50 SP`) tween protection, and packet-driven state/aura tracking (`%stu%`, `%ct%`, `%uotls%`, `%gar%`).
- **Headless Multi-Account Execution (`0% GPU`):**
  - Run a solo 1v1 bot or a full 4-account 2v2 live match (`./scripts/test-2v2.sh`) with alternating join-order synchronization, optional 1-window GUI spectating, and live Web Monitors (`127.0.0.1:8790..8793`).

---

## Current Deployed Model (`v6.3 U350`)

| Benchmark (AQW-Faithful Physics) | Result |
| :--- | :--- |
| **70-Ep Unseen Full-Map Suite** (2v2/1v1 × Unstable/Stable × 5 Archetypes) | **`68.6%` (`48/70`)** — `2v2 Stab 90%`, `2v2 Unst 50%`, `1v1 Unst 73.3%`, `1v1 Stab 60%` |
| **Per-Class Unseen Win Rate** | Warrior `81%` · Bard `76%` · Ninja `91%` · Defender `46%` · Dragonlord `57%` |
| **Execute Target Priority** (`18%` HP vs `Thin Air 5x` Ninja) | **`100%` Skill / `100%` Auto-Attack** |
| **4-Room Navigation (`Enter0/1 → Crosslower`)** | **`10/10`** (`0` deadend doors) |
| **Post-Kill Legal Safezone Retreat** | **`9/10`** (`0` deaths) |
| **Shadowblade (`-100%` Hit) Disengage** | **`10/10`** (`+736` avg net HP trade) |
| **Python ↔ TypeScript Parity** | `0.000e+0` (171-dim obs) · `0.00e+00` (52/52 actor tensors) |

---

## Repository Structure

```text
.
├── .env.example                    # Single-bot (1v1) configuration template
├── .env.2v2.example                # 4-account 2v2 test launcher template
├── docs/
│   ├── ARCHITECTURE.md             # Neural architecture, packet tracker & training pipeline
│   ├── RULES_NON_OP.md             # Official Classic (Non-OP) ruleset & enforcement
│   └── ROADMAP.md                  # Completed milestones & upcoming 3v3 roadmap
├── scripts/
│   ├── run-turu.sh                 # Launch Turu with GUI
│   ├── run-turu-headless.sh        # Launch Turu headless (auto-loads .env)
│   ├── test-2v2.sh                 # Launch 4-account 2v2 match with team-sync & color logs
│   └── train-2v2.sh                # Train locally or offload bundle to Kaggle GPU
├── sim/
│   ├── README.md                   # Simulator & training documentation
│   ├── requirements.txt            # Python dependencies (numpy, torch)
│   ├── bludrut_team_env.py         # Unified 1v1/2v2 (N vs N) offline BludrutBrawl simulator
│   ├── train_mappo_2v2.py          # CTDE MAPPO trainer & TypeScript weight exporter
│   ├── verify_parity.py            # Automated Python<->TS parity & physics verifier
│   ├── combat/
│   │   ├── classes.py              # 6 verified Non-OP class profiles
│   │   └── mrm.py                  # Server-verified AQW Mana Recovery Models
│   ├── data/
│   │   └── aqw_classes_spec.json   # Captured AQW class, skill & aura specifications
│   └── world/
│       └── bludrut_map.py          # 16-screen BludrutBrawl geometry, doors & solid corners
└── src/
    ├── main_1v1.ts                 # 1v1 entry-point script for Turu
    ├── main_2v2.ts                 # 2v2 entry-point script for Turu
    ├── ai/
    │   ├── build_entity_obs_2v2.ts # 171-dim (57/38) observation builder
    │   ├── nn_inference_2v2.ts     # Pure zero-dep TS Transformer + GRU + 5-head engine
    │   └── weights_2v2.ts          # Deployed v6.3 U350 actor weights (float32 base64)
    ├── config/
    │   ├── constants.ts            # Map geometry, doors, solids & Non-OP constants
    │   └── match_config.ts         # Format configs (1v1/2v2/3v3/4v4 kill targets)
    ├── sdk/
    │   └── turu.ts                 # Turu TypeScript SDK type definitions
    ├── state/
    │   ├── entity_tracker.ts       # Packet-driven state, aura, $thi/$tdo/$tha & SP tracker
    │   └── types.ts                # Shared state & decision interfaces
    └── telemetry/
        ├── combat_recorder.ts      # Opt-in live combat telemetry (AQW_TELEMETRY=1)
        ├── record_class_spec.ts    # Utility to capture server sAct/stu class data
        └── referee_recorder.ts     # Optional match referee logger
```

---

## Quick Start

### 1. Prerequisites
- **Turu binary:** Download [**Turu**](https://github.com/muktiarafi/turu) and place the executable at `./turu/turu` (`chmod +x ./turu/turu`). The `./turu/` folder is git-ignored.
- **Node.js 18+:** Required only for static type-checking (`npm run typecheck`) and parity tests. Turu runs `.ts` scripts directly without a build step.
- **Python 3.10+ *(optional, for simulator/training/parity)*:** Install `pip install -r sim/requirements.txt`.
- **In-Game Setup (Official Non-OP Compliance):**
  - Equip one of the 5 supported Non-OP classes (`Battle Warrior`, `Battle Bard`, `Classic Ninja`, `Classic Defender`, or `Classic Dragonlord`).
  - Equip a **Platinum (+5000)** or **Diamond (+5500) PvP Amulet** and standard enhancements (no Awe/Forge, no damage boosts, no potions).

### 2. Run a Single 1v1 Bot (Headless)
```bash
cp .env.example .env
# Edit .env with your TURU_USER, TURU_PASSWORD, TURU_SERVER, AQW_ROOM, and AQW_TEAM

./scripts/run-turu-headless.sh --run-script src/main_1v1.ts
```
You can also override parameters inline:
```bash
AQW_ROOM=84215 AQW_TEAM=red ./scripts/run-turu-headless.sh \
  --user "MyBot" --server "Twilly" --run-script src/main_1v1.ts
```
- **Web Monitor:** `http://127.0.0.1:8790`
- **Control HTTP API:** `http://127.0.0.1:8791` (authenticated with `TURU_API_TOKEN`)

### 3. Run a Full 4-Account 2v2 Match
```bash
cp .env.2v2.example .env.2v2
# Fill in all 4 accounts (BLUE1, BLUE2, RED1, RED2) and desired classes in .env.2v2

./scripts/test-2v2.sh                      # Blue1 opens GUI for spectating, 3 bots headless
./scripts/test-2v2.sh --gui none           # All 4 bots headless (0% GPU)
./scripts/test-2v2.sh --room 84215 --gui blue1
./scripts/test-2v2.sh --stop               # Stop all running 2v2 bot processes
```

### 4. Verify TypeScript & Simulator Parity
```bash
npm install               # Installs @types/node only (zero runtime deps)
npm run typecheck         # Static TypeScript validation (0 errors)
npm run verify:parity     # Verifies 52/52 tensors, 171-dim Python<->TS parity & AQW physics
```

### 5. Train or Fine-Tune Policy Weights *(Optional)*
See [sim/README.md](sim/README.md) for local CPU/GPU training and Kaggle GPU offload (`./scripts/train-2v2.sh`).

---

## Documentation

- [**System Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md)
- [**Classic (Non-OP) Ruleset (`docs/RULES_NON_OP.md`)**](docs/RULES_NON_OP.md)
- [**Development Roadmap (`docs/ROADMAP.md`)**](docs/ROADMAP.md)
- [**Offline Simulator & Training Guide (`sim/README.md`)**](sim/README.md)
