# System Architecture

## 1. Overview

The **AQW Classic (Non-OP) PvP AI** uses a **100% Pure End-to-End Reinforcement Learning** pipeline trained offline via **CTDE MAPPO** (`sim/`) and executed in real time inside [**Turu**](https://github.com/muktiarafi/turu) with zero external runtime dependencies (`src/`).

No hardcoded combat rotations, targeting heuristics, safezone retreat overrides, or Shadowblade rules exist at inference time — every combat skill, target pointer, movement mode (`STAND`/`WALK`/`SPRINT`), and movement vector comes directly from the neural policy.

```mermaid
flowchart LR
    AVM2["Turu Runtime\n(Ruffle AVM2 + Packets)"] -->|"ct / stu / uotls / gar"| TRK["EntityTracker\n(src/state/entity_tracker.ts)"]
    TRK -->|"10Hz State"| OBS["171-Dim Obs Builder\n(src/ai/build_entity_obs_2v2.ts)"]
    OBS -->|"57 Self + 3x38 Ent"| NN["Entity-Transformer + GRU\n(src/ai/nn_inference_2v2.ts)"]
    NN -->|"5 Autoregressive Heads"| EXEC["Flash Packet Executor\n(src/main_1v1.ts / main_2v2.ts)"]
    EXEC -->|"walkTo + %mv% + useSkill"| AVM2
```

---

## 2. Real-Time Perception (`src/state/entity_tracker.ts`)

Because AQW PvP server packets contain authoritative state that standard client polling misses (such as PvP in-combat state, enemy aura stacks, and exact `$thi` hit-chance debuffs), `EntityTracker` hooks directly into Turu's `extensionPacket` and `packetSent` streams:

- **`%stu%` (Stat Updates):** Tracks exact self `$cai`, `$cao`/`$cpo`/`$cmo`, `$tdo` (evasion), `$thi` (hit chance), `$tha` (haste), `$tcr` (crit), and `$cmc` (mana cost).
- **`%ct%` (Combat Updates):** Tracks live HP/MP/SP, `intSG` (`Safeguard` absorb shield), aura applications/removals (`Shadowblade`, `Thin Air` 0..6 stacks, `Searing Heat` 0..4 stacks, `Crescendo` DoT, `On Guard`, `Prepared Strike`, `Drums of War`, `Dissonance`, etc.), death/respawn timers, Safezone unlock state, and a rolling 2-second **pile-up pressure** buffer (distinct attackers + incoming damage fraction).
- **`%gar%` (Outgoing Skill Confirmation):** Records true server-transmitted skill cooldowns and GCD timestamps to prevent fake cooldown lockouts.
- **Conservative Server-Safe SP Estimator:** Tracks SP across `50 SP` sprint spends and `2s` regen ticks (`+4` in-combat / `+20` OOC) so the client never sends a desynced `speed=24` sprint packet when the server has `< 50 SP`.

---

## 3. Observation Space (`57 + 3 × 38 = 171` Dims)

Built identically (`0.000e+0` parity) in [sim/bludrut_team_env.py](../sim/bludrut_team_env.py) and [src/ai/build_entity_obs_2v2.ts](../src/ai/build_entity_obs_2v2.ts):

- **Self Features (`57` dims):**
  - `[0..16]`: HP/MP/SP norms, sprint-ready flag, in-combat & OOC timer, cell index, normalized `(x, y)`, alive, 4 skill-ready flags, `inDmgMult`, `outDmgMult`, `isStunned`.
  - `[17..29]`: Adaptive door vectors (`mid_door`, `opp_door`, `nearest_door` with `isSolid` corner & center-door avoidance), graph hops to mid/opp, shield HP fraction, 4 skill cooldown fractions.
  - `[30..42]`: 4 self buff flags (`Prepared Strike`, `On Guard`, `Thin Air`, `Drums/HoT`), ally regroup door vector & hops, 6-class one-hot ID.
  - `[43..49]`: Legal Safezone unlock flag, gated Safezone retreat delta vector (with own-lane `Morale*A/B/C` hysteresis so OOC regen does not cancel retreats mid-way), SZ hops, ally/enemy respawn timers, alive count differential.
  - `[50..51]`: Pile-up attackers count & recent 1.5s incoming damage fraction.
  - `[52..56]`: `self_hit_chance` (`clamp(0.90 + $thi, 0, 1)`), `self_shadowblade_rem`, `self_dodge_rate`, `self_has_dot`, `self_haste_norm`.
- **Per-Entity Slot Features (`38` dims × `N_SLOTS`):**
  - `2v2 / 1v1`: `N_SLOTS = 3` (`[Ally0, Enemy0, Enemy1]`; unused slots cleanly masked in 1v1).
  - Includes valid/alive/ally flags, cell & graph hops, relative position, melee-edge vectors, range flags, EMA velocity & sprint indicator, HP/MP/shield, `inDmgMult`/`outDmgMult`/`dodgeRate`, stun/buff/debuff flags, 6-class one-hot, respawn timer, and per-entity door pursuit vectors `(ent_door_dx, ent_door_dy)`.

---

## 4. Neural Policy & CTDE MAPPO Architecture

Implemented in [sim/train_mappo_2v2.py](../sim/train_mappo_2v2.py) and mirrored bit-exact in [src/ai/nn_inference_2v2.ts](../src/ai/nn_inference_2v2.ts):

- **Encoders:** Separate `Linear → LayerNorm → SiLU` encoders for Self (`57 → 96`) and each Entity token (`38 → 96`).
- **2-Layer Entity Self-Attention Transformer:** 4-head Pre-LN attention over `[Self, Ally..., Enemy...]` with key-padding masks for inactive 1v1 slots.
- **Temporal Memory:** Single-layer `GRU(192 → 192)` with skip-connection (`concat[fused, h] → 384`) to track cooldown timings, enemy patterns, and cross-room transitions.
- **5 Factorized Action Heads:**
  1. `combat_head`: Class-split logits over `[NONE, S1, S2, S3, S4]` with legal range/MP/CD/GCD action masks.
  2. `target_query` / `target_key_proj`: Scaled bilinear **Entity-Pointer** over `[Self, Ally..., Enemy...]` controlling both skills and Auto-Attack focus.
  3. `move_head`: Role-split (Melee vs Ranged) logits over `[STAND, WALK, SPRINT]`.
  4. `dx_head`: Autoregressive 9-bin Cartesian X displacement (`[-420, -240, -120, -45, 0, 45, 120, 240, 420]` px) conditioned on `move_type`.
  5. `dy_head`: Autoregressive 9-bin Cartesian Y displacement (`[-160, -80, -40, -18, 0, 18, 40, 80, 160]` px) conditioned on `(move_type, dx)`.
- **Centralized Recurrent Critic (Training Only):** Adds privileged opponent cooldowns/SP and global match state; never exported to TypeScript.

---

## 5. Live Flash Movement Execution (`src/main_1v1.ts`, `src/main_2v2.ts`)

- **Committed-Dash Sprint Protection:** When a `speed=24` (`480 px/s`) sprint tween is active in Flash, outgoing `speed=8` packets are suppressed while the policy continues moving in the same general direction (`cosSim > 0.35`, `remOld > 35px`), preventing mid-dash sprint cancellation while allowing instant direction reversals (`cosSim < 0.0`).
- **Door Sync Guard:** Detects Flash client-server door desyncs and triggers a brief `speed=8` step-back only when genuinely stuck at a door boundary.

---

## 6. Scaling to 3v3 (`Battle Healer` + 5 Entity Slots)

Because the Entity-Transformer and Entity-Pointer layers share weights across arbitrary entity counts, expanding from 2v2 (`N_SLOTS = 3`) to 3v3 (`N_SLOTS = 5`: `[Ally0, Ally1, Enemy0, Enemy1, Enemy2]`) requires **zero changes to the 52 actor tensor shapes** — existing `v6.3` weights transfer directly into 3v3 training alongside `Battle Healer` (`class_id = 1`, already modeled in `sim/data/aqw_classes_spec.json`).
