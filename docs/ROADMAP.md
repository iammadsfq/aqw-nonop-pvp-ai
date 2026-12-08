# Development Roadmap

## Phase 1: Turu Bridge, Telemetry & Exact AQW Calibration — Completed
- [x] Extract Turu TypeScript SDK (`src/sdk/turu.ts`) and strict type-check pipeline (`npm run typecheck`).
- [x] Capture real AQW server packets (`sAct`, `stu`, `ct`, `uotls`) for all 6 Non-OP classes (`Battle Warrior`, `Battle Healer`, `Battle Bard`, `Classic Ninja`, `Classic Defender`, `Classic Dragonlord`) into `sim/data/aqw_classes_spec.json`.
- [x] Extract exact 16-screen `/bludrutbrawl` floor boundaries, door trigger rectangles, and `isSolid` corner blocks into `sim/world/bludrut_map.py` and `src/config/constants.ts`.
- [x] Build zero-IPC packet-driven `EntityTracker` (`src/state/entity_tracker.ts`) with server-safe SP tracking, aura stack tracking, `$thi/$tdo/$tha`, and confirmed `%gar%` cooldown tracking.

## Phase 2: Offline Unified Simulator (`sim/bludrut_team_env.py`) — Completed
- [x] Implement full multi-class combat, server-verified Mana Recovery Models (`sim/combat/mrm.py`), AoE/DoT/HoT/Shield (`intSG`), and Non-OP round & Safezone lifecycle.
- [x] Implement true **AQW 2-roll combat engine** (independent Miss & Evasion checks, `-100%` hit `Shadowblade`, guaranteed-hit `Prepared Strike` & DoT/HoT exceptions).
- [x] Implement **Committed-Dash Flash Sprint physics** (`speed=24`, `50 SP`) matching live Flash `walkTo(x, y, 24)` tween behavior.
- [x] Implement human-faithful target-drop on room departure, re-acquisition delay, and pile-up pressure sensors.

## Phase 3: Unified 1v1 + 2v2 Pure RL MAPPO (`v3 → v6.3`) — Completed (`v6.3 U350` Deployed)
- [x] Design permutation/count-invariant **2-Layer Entity-Transformer + GRU + Autoregressive 5-Head** architecture (`57/38 = 171` dims) with centralized recurrent CTDE critic.
- [x] Train via PFSP Self-Play + Frozen League Anchor + annealed 4-tactic Jump-Start mini-demos (`v6.3 U350`: **`68.6%`** on 70-ep unseen suite, `100%/100%` execute targeting, `9/10` post-kill SZ reset, `10/10` Shadowblade disengage).
- [x] Export bit-exact (`0.00e+00`) pure zero-dep TypeScript weights (`src/ai/weights_2v2.ts`) and verify `0.000e+0` Python↔TS observation parity (`sim/verify_parity.py`).
- [x] Fix live Flash sprint tween cancellation in `src/main_1v1.ts` & `src/main_2v2.ts` and validate live multi-account 2v2 execution (`scripts/test-2v2.sh`).

## Phase 4: Repository Hygiene & `v1.0` Release on `main` — Current Milestone
- [x] Remove legacy 1v1-only dead code, raw `.swf`/`.abc` binaries, and unused `onnxruntime-node` dependency.
- [x] Make all launcher scripts portable (`PROJECT_ROOT`, configurable `--room` / `KAGGLE_KERNEL_SLUG`), add `sim/requirements.txt` and `sim/verify_parity.py`.
- [x] Synchronize `README.md`, `docs/`, and `sim/README.md`, then merge `refactor/sim → main`.

## Phase 5: 3v3 Expansion (`Battle Healer`) & Veteran-Tier Polish — Next
- [ ] Generalize `BludrutTeamEnv` scenarios & `train_mappo_2v2.py` to Unified `1v1 + 2v2 + 3v3` (`N_SLOTS = 5`, enabling `Battle Healer` in 3v3 comps while reusing 100% of `v6.3` actor weights with zero parameter overhead).
- [ ] Extend `build_entity_obs_2v2.ts` to 5 entity slots (`[Ally0, Ally1, Enemy0, Enemy1, Enemy2]`) and add 6-account 3v3 launcher (`scripts/test-3v3.sh`).
- [ ] Polish `v6.4+` micro-mechanics: eliminate Bard corner-kiting wall stucks, refine `Shadowblade + Prepared Strike` AA-before-hop timing, and optionally incorporate human-pro gameplay telemetry (`AQW_TELEMETRY=1`) to push from newbie tier toward intermediate/veteran tier.
