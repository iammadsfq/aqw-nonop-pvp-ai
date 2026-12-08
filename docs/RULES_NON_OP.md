# Classic (Non-OP) PvP Ruleset & Enforcement

This document maps official **AQW Classic (Non-OP) PvP Rules** to their concrete implementation across the offline simulator ([sim/bludrut_team_env.py](../sim/bludrut_team_env.py)) and live Turu runtime ([src/state/entity_tracker.ts](../src/state/entity_tracker.ts), [src/main_1v1.ts](../src/main_1v1.ts), [src/main_2v2.ts](../src/main_2v2.ts)).

---

## 1. Allowed Classes

### Legal in 1v1, 2v2, 3v3 & 4v4 (Implemented & Trained in `v6.3`)
- **Battle Warrior**
- **Battle Bard**
- **Classic Ninja**
- **Classic Defender**
- **Classic Dragonlord**

### Legal in 3v3 & 4v4 Only (Modeled in `sim/`, Reserved for 3v3 Phase)
- **Battle Healer** *(explicitly forbidden in 1v1 & 2v2 team composition validation in [sim/combat/classes.py](../sim/combat/classes.py))*

### Team Composition Rule
- **No duplicate classes** on the same team (`validate_team_comp` in `sim/combat/classes.py`).

---

## 2. Combat, Equipment & Map Rules

| Rule Category | Official Non-OP Rule | Enforcement in Repo |
| :--- | :--- | :--- |
| **Weapon Range & Targeting** | Static weapon range (`infiniteRange = false`); no aggroing or attacking without valid target. | Enforced explicitly on startup in `src/main_1v1.ts` & `src/main_2v2.ts` (`bot.options.infiniteRange = false`, `aggroMonsters = false`, `attackWithoutTarget = false`). |
| **NPC Protection** | Do not kill `/bludrutbrawl` NPCs (Brawlers / Restorers / Captains). | `EntityTracker` filters monster identifiers (`m:`, `mon:`, `captain`, `brawler`) out of player target lists so the policy never targets or casts hostile skills on NPCs. |
| **Safezone (`Enter0`/`Enter1`) Lock** | Cannot re-enter Safezone mid-round unless a kill/death occurred (`1v1`: opponent killed; `2v2+`: any player died). Leaving Safezone re-locks it. | Tracked identically via `can_enter_sz` in `sim/bludrut_team_env.py` and `selfCanEnterSz` in `src/state/entity_tracker.ts`. Illegal Safezone entry receives a heavy `-10.0` penalty in training. |
| **Tactical Disengage (`<10s`)** | Brief tactical hop out of Mid (`Crossupper` / `Morale*A`) and re-entry `<10s` is legal; camping deadend rooms (`Captain*`, `Resource*`) or stalling rounds (`>20s`) is penalized. | Simulator exempts `<10s` tactical hops and front-ally regroup waiting, while applying progressive stalling fines (`>20s` / `>30s`) and deadend penalties (`>=10s`). |
| **AQW Combat Mechanics** | Taunt (`Focus`) has zero effect in AQW PvP. Hit Chance (`0.90 + $thi`) and Evasion (`$tdo`, max `0.86`) are **two independent RNG rolls**; `Shadowblade` applies `-100%` hit for 6s (bypassed by `Prepared Strike`, `Heartbeat`, and pure DoT/HoT skills). | Implemented 1:1 in `sim/bludrut_team_env.py` (`_execute_skill`) and `sim/data/aqw_classes_spec.json`. |
| **Equipment & Amulet** | Platinum (`+5000`) or Diamond (`+5500`) PvP Amulet; standard enhancements only (no Awe/Forge, no damage boosts, no potions/scrolls). | All 6 class specs in `sim/data/aqw_classes_spec.json` are calibrated against verified level-100 Full Luck/Wizard + Platinum `+5000` PvP Amulet server packets (`sAct`, `stu`, `ct`). |
| **Kill Targets** | `1v1`: 10 kills · `2v2`: 20 kills · `3v3`: 30 kills · `4v4`: 40 kills | Configured in [src/config/match_config.ts](../src/config/match_config.ts). |
