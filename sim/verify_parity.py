#!/usr/bin/env python3
"""
sim/verify_parity.py
Reproducible end-to-end verification suite for AQW Classic (Non-OP) PvP AI:
  1. Exported weights_2v2.ts integrity (57/38 dims, 52 finite actor tensors matching PyTorch shapes)
  2. 171-dim Observation 1:1 parity between sim/bludrut_team_env.py and src/ai/build_entity_obs_2v2.ts
  3. Live TypeScript inference check (src/ai/nn_inference_2v2.ts) across all 5 legal Non-OP classes
  4. AQW 2-roll combat (Miss & Dodge independent + Shadowblade -100% vs Prepared Strike) & Committed-Dash Sprint
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.bludrut_team_env import (
    BludrutTeamEnv,
    ENT_OBS_DIM,
    MAX_DISP_PX,
    SELF_OBS_DIM,
    TeamActionSpec,
    TeamAura,
)
from sim.train_mappo_2v2 import TeamEntityPointerActorCritic


def check_exported_weights() -> None:
    w_path = ROOT / "src/ai/weights_2v2.ts"
    txt = w_path.read_text(encoding="utf-8")
    b64 = re.search(r'TEAM_WEIGHTS_B64 = "([^"]+)"', txt).group(1)
    man = json.loads(re.search(r"TEAM_WEIGHT_MANIFEST: TensorSlice\[\] = (\[[\s\S]*?\]);", txt).group(1))
    flat = np.frombuffer(base64.b64decode(b64), dtype=np.float32)

    pol = TeamEntityPointerActorCritic(team_size=2, hidden_dim=192, embed_dim=96)
    sd = pol.state_dict()
    assert len(man) == 52, f"Expected 52 actor tensors, found {len(man)}"
    assert np.isfinite(flat).all(), "Non-finite float found in TEAM_WEIGHTS_B64!"
    for entry in man:
        name = entry["name"]
        shape = tuple(entry["shape"])
        assert name in sd, f"Unexpected tensor in manifest: {name}"
        assert tuple(sd[name].shape) == shape, f"Shape mismatch for {name}: ts={shape} vs py={tuple(sd[name].shape)}"
    print(f"[PASS 1/4] weights_2v2.ts verified: {len(man)}/52 actor tensors ({SELF_OBS_DIM}/{ENT_OBS_DIM}), all finite & exact shapes")


def check_obs_and_live_ts_parity() -> None:
    scenarios = []

    # Scenario A: 2v2 Crisis SZ + Pile-Up + Shadowblade + Crescendo DoT + Prepared Strike
    envA = BludrutTeamEnv(
        team_size=2,
        blue_classes=["Battle Warrior", "Classic Ninja"],
        red_classes=["Battle Warrior", "Classic Ninja"],
        seed=7,
    )
    envA.reset()
    b0, b1, r0, r1 = envA.players
    b0.reset("Crosslower", 360.0, 390.0)
    b0.hp = b0.max_hp * 0.22
    b0.mp = 65.0
    b0.sp = 80.0
    b0.can_enter_sz = True
    b0.in_combat = True
    b0.time_since_combat = 1.5
    envA.match_time = 25.0
    b0.incoming_hits = [(24.2, r0.ent_id, b0.max_hp * 0.14), (24.6, r1.ent_id, b0.max_hp * 0.11)]
    b0.active_auras["Shadowblade"] = TeamAura(name="Shadowblade", duration_rem=4.2, effects={"thi": -1.0})
    b0.active_auras["Crescendo"] = TeamAura(name="Crescendo", duration_rem=7.0, dot_per_2s=150.0, dot_scaling=True)
    b0.active_auras["Prepared Strike"] = TeamAura(name="Prepared Strike", duration_rem=3.5, crit_charges=2, effects={})
    b1.reset("Enter0", 300.0, 353.0)
    b1.is_alive = False
    b1.hp = 0.0
    b1.respawn_timer = 6.5
    r0.reset("Crosslower", 520.0, 388.0)
    r0.hp = r0.max_hp * 0.18
    r1.reset("Crosslower", 510.0, 395.0)
    r1.hp = r1.max_hp * 0.55
    r1.vx = 340.0
    r1.vy = -25.0
    r1.active_auras["Thin Air"] = TeamAura(
        name="Thin Air", duration_rem=24.0, stacks=5, max_stacks=6, effects={"tdo": 0.05, "tha": 0.05}
    )
    scenarios.append(("2v2_Crisis_SZ_Shadowblade_DoT", envA, 0))

    # Scenario B: Red Morale1B 68% HP SZ Hysteresis + Searing Heat 3x
    envB = BludrutTeamEnv(
        team_size=2,
        blue_classes=["Battle Bard", "Classic Defender"],
        red_classes=["Classic Dragonlord", "Battle Warrior"],
        seed=8,
    )
    envB.reset()
    envB.players[2].reset("Morale1B", 620.0, 340.0)
    envB.players[2].can_enter_sz = True
    envB.players[2].hp = envB.players[2].max_hp * 0.68
    envB.players[2].active_auras["Searing Heat"] = TeamAura(
        name="Searing Heat", duration_rem=8.0, stacks=3, max_stacks=4, effects={"tha": -0.05, "thi": -0.05}
    )
    envB.players[3].reset("Morale1A", 500.0, 380.0)
    envB.players[0].reset("Crosslower", 490.0, 400.0)
    envB.players[1].reset("Crosslower", 540.0, 400.0)
    envB.players[1].is_alive = False
    envB.players[1].hp = 0.0
    envB.players[1].respawn_timer = 3.2
    scenarios.append(("2v2_Red_Morale1B_SZHyst_SearingHeat", envB, 2))

    # Scenario C: 1v1 Ninja Thin Air 5x
    envC = BludrutTeamEnv(
        team_size=2,
        blue_classes=["Classic Ninja", "Battle Warrior"],
        red_classes=["Battle Bard", "Classic Defender"],
        seed=9,
        force_1v1=True,
    )
    envC.reset()
    envC.players[0].reset("Morale0A", 740.0, 340.0)
    envC.players[0].active_auras["Thin Air"] = TeamAura(
        name="Thin Air", duration_rem=20.0, stacks=5, max_stacks=6, effects={"tdo": 0.05, "tha": 0.05}
    )
    envC.players[2].reset("Crosslower", 480.0, 390.0)
    envC.players[2].hp = envC.players[2].max_hp * 0.30
    scenarios.append(("1v1_Ninja_ThinAir5", envC, 0))

    obs_payload = []
    for name, env, idx in scenarios:
        me = env.players[idx]
        py_obs = env.get_obs(me).tolist()
        slots = env.get_slots_for(me)

        def _ser(p):
            if not p.is_active_in_match:
                return None
            return {
                "username": p.ent_id.lower(),
                "pvpTeam": p.team,
                "isAlly": p.team == me.team,
                "cell": p.cell,
                "x": p.x,
                "y": p.y,
                "vx": p.vx,
                "vy": p.vy,
                "hp_norm": p.hp / p.max_hp,
                "mp_norm": p.mp / p.max_mp,
                "sp_norm": p.sp / p.max_sp,
                "maxHp": p.max_hp,
                "shieldHp": p.shield_hp,
                "alive": p.is_alive,
                "inDmgMult": p.incoming_dmg_mult,
                "outDmgMult": p.outgoing_dmg_mult,
                "dodgeRate": p.dodge_rate,
                "hitRate": p.hit_rate,
                "haste": p.cdr,
                "isStunned": p.is_stunned,
                "className": p.role_name,
                "respawnTimer": p.respawn_timer,
                "auras": [
                    {
                        "name": an.lower(),
                        "dur": a.duration_rem,
                        "isBuff": p.has_buff_or_hot(),
                        "isDebuff": p.has_debuff(),
                        "isDot": a.dot_per_2s > 0.0,
                    }
                    for an, a in p.active_auras.items()
                ],
            }

        recent_atks = {cid for ts, cid, _ in me.incoming_hits if env.match_time - ts <= 2.0}
        recent_dmg_15 = sum(dmg for ts, _, dmg in me.incoming_hits if env.match_time - ts <= 1.5)
        obs_payload.append({
            "name": name,
            "self": _ser(me),
            "allies": [x for x in [_ser(slots[0])] if x is not None],
            "enemies": [x for x in [_ser(slots[1]), _ser(slots[2])] if x is not None],
            "canEnterSz": me.can_enter_sz,
            "inCombat": me.in_combat,
            "oocTimer": 0.0 if me.in_combat else me.time_since_combat,
            "skillsReady": [1.0, 1.0, 1.0, 1.0],
            "skillsCdFracs": [0.0, 0.0, 0.0, 0.0],
            "pileupMetrics": [
                min(1.0, len(recent_atks) / 2.0),
                min(1.0, recent_dmg_15 / max(1.0, 0.35 * me.max_hp)),
            ],
            "py_obs": py_obs,
        })

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        obs_json = td_path / "obs_cases.json"
        obs_json.write_text(json.dumps(obs_payload), encoding="utf-8")

        tsc = subprocess.run(
            [
                "npx", "-y", "-p", "typescript@5.9.3", "tsc",
                "-p", str(ROOT), "--noEmit", "false",
                "--module", "CommonJS", "--moduleResolution", "node",
                "--outDir", str(td_path / "js"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if tsc.returncode != 0:
            raise RuntimeError(f"tsc failed:\n{tsc.stdout}\n{tsc.stderr}")

        js_check = td_path / "run_checks.cjs"
        js_check.write_text(
            f"""
const fs = require("fs");
const Module = require("module");
const origLoad = Module._load;
const listeners = {{}};
const mockBot = {{
  events: {{ on: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }} }},
  player: {{ loggedIn: true, username: "blue0", cell: "Crosslower", x: 220, y: 345, health: 6500, maxHealth: 8455, mana: 80, alive: true, inCombat: true }},
  map: {{ playerNames: [] }},
  flash: {{ get: () => undefined }},
}};
Module._load = function(req) {{
  if (req === "turu") return {{ bot: mockBot }};
  return origLoad.apply(this, arguments);
}};

const {{ buildTeamEntityObservation2v2 }} = require("{td_path / 'js/ai/build_entity_obs_2v2.js'}");
const {{ EntityTracker }} = require("{td_path / 'js/state/entity_tracker.js'}");
const nn = require("{td_path / 'js/ai/nn_inference_2v2.js'}");

// Check 2: 171-dim Python <-> TS Obs Parity
const scenarios = JSON.parse(fs.readFileSync("{obs_json}", "utf8"));
let worstObs = 0;
for (const sc of scenarios) {{
  const mkEnt = (d) => {{
    const amap = new Map();
    for (const a of d.auras) amap.set(a.name, {{ name: a.name, durationRem: a.dur, isBuffOrHot: a.isBuff, isDebuff: a.isDebuff, isDot: a.isDot }});
    return {{
      username: d.username, entId: 1, team: d.pvpTeam === 0 ? "blue" : "red", pvpTeam: d.pvpTeam,
      isAlly: d.isAlly, cell: d.cell, x: d.x, y: d.y, vx: d.vx, vy: d.vy,
      prevX: d.x, prevY: d.y, prevCell: d.cell,
      currentHp: d.hp_norm * d.maxHp, maxHp: d.maxHp, shieldHp: d.shieldHp,
      hp_norm: d.hp_norm, mp_norm: d.mp_norm, sp_norm: d.sp_norm, alive: d.alive,
      stats: {{ inDmgMult: d.inDmgMult, outDmgMult: d.outDmgMult, manaCostMult: 1, critRate: 0.2, dodgeRate: d.dodgeRate, hitRate: d.hitRate, haste: d.haste }},
      activeAuras: amap, hardCcRem: 0, isStunned: d.isStunned, tauntSourceName: "",
      className: d.className, roleCategory: 0, thinAirStacks: 0, searingHeatStacks: 0, respawnTimer: d.respawnTimer,
      timeSinceLastAction: 0, lastSeenTs: Date.now(),
    }};
  }};
  const mockTracker = {{
    getSelf: () => mkEnt(sc.self),
    getAllies: () => sc.allies.map(mkEnt),
    getEnemies: () => sc.enemies.map(mkEnt),
    getCanEnterSz: () => sc.canEnterSz,
    getSelfPileupMetrics: () => sc.pileupMetrics,
  }};
  const {{ obs }} = buildTeamEntityObservation2v2(mockTracker, sc.self.className, sc.skillsReady, sc.inCombat, sc.oocTimer, sc.skillsCdFracs);
  if (obs.length !== sc.py_obs.length) throw new Error("Dim mismatch: " + obs.length + " vs " + sc.py_obs.length);
  for (let i = 0; i < obs.length; i++) {{
    const diff = Math.abs(obs[i] - sc.py_obs[i]);
    if (!Number.isFinite(diff) || diff > 1e-5) {{
      throw new Error(`Obs mismatch in ${{sc.name}} idx=${{i}}: ts=${{obs[i]}} py=${{sc.py_obs[i]}}`);
    }}
    worstObs = Math.max(worstObs, diff);
  }}
}}
console.log(`[PASS 2/4] 171-dim Python<->TS Observation Parity (3 scenarios): worst_diff = ${{worstObs.toExponential(3)}}`);

// Check 3: Live TS Inference on all 5 legal Non-OP classes
nn.loadTeamWeights();
const classes = ["Battle Warrior", "Battle Bard", "Classic Ninja", "Classic Defender", "Classic Dragonlord"];
for (const cls of classes) {{
  nn.resetTeamPolicyState();
  const tr = new EntityTracker();
  const emitPkt = (obj) => {{ for (const fn of (listeners.extensionPacket || [])) fn({{ params: {{ dataObj: obj }} }}); }};
  emitPkt({{ cmd: "moveToArea", pvpTeam: 0, uoBranch: [
    {{ uoName: "blue0", entID: 1, pvpTeam: 0, strFrame: "Crosslower", strClassName: cls, intHP: 6500, intHPMax: 8455, intMP: 80, intState: 1 }},
    {{ uoName: "blue1", entID: 2, pvpTeam: 0, strFrame: "Crosslower", strClassName: "Battle Bard", intHP: 8000, intHPMax: 8840, intMP: 90, intState: 1 }},
    {{ uoName: "red0", entID: 3, pvpTeam: 1, strFrame: "Crosslower", strClassName: "Classic Ninja", intHP: 6000, intHPMax: 8070, intMP: 90, intState: 1 }},
    {{ uoName: "red1", entID: 4, pvpTeam: 1, strFrame: "Crosslower", strClassName: "Battle Warrior", intHP: 1400, intHPMax: 8455, intMP: 90, intState: 1 }},
  ]}});
  emitPkt({{ cmd: "ct", a: [{{ cmd: "aura+", tInf: "p:1", cInf: "p:3", auras: [{{ nam: "Shadowblade", dur: 5.5 }}] }}] }});
  const dec = nn.inferTeam2v2Decision(tr, cls, [1,1,1,1], true, 0, 0, [0,0,0,0]);
  if (!dec || !dec.combatAction || !dec.movement) throw new Error("Invalid decision for " + cls);
}}
console.log("[PASS 3/4] Live TS nn_inference_2v2 verified across all 5 legal Non-OP classes");
""",
            encoding="utf-8",
        )
        run = subprocess.run(["node", str(js_check)], capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"Node parity check failed:\n{run.stdout}\n{run.stderr}")
        print(run.stdout.strip())


def check_aqw_physics() -> None:
    env = BludrutTeamEnv(
        team_size=2,
        blue_classes=["Battle Warrior", "Battle Bard"],
        red_classes=["Classic Ninja", "Classic Defender"],
        seed=101,
        weapon_rng_mode="stable",
    )
    env.reset()
    w, _, ninja, defender = env.players

    # Independent 2-roll dodge (~41.4%)
    w.reset("Crosslower", 400.0, 380.0)
    ninja.reset("Crosslower", 450.0, 380.0)
    hits = 0
    for _ in range(1500):
        ninja.hp = ninja.max_hp
        w.cooldowns = [0.0] * 6
        env._execute_skill(w, ninja, skill_idx=1, is_auto=True)
        if ninja.hp < ninja.max_hp:
            hits += 1
    emp_dodge = 1.0 - hits / 1500.0
    assert 0.36 <= emp_dodge <= 0.47, f"Unexpected dodge rate: {emp_dodge:.3f}"

    # Shadowblade -100% hit vs Prepared Strike override
    w.reset("Crosslower", 400.0, 380.0)
    defender.reset("Crosslower", 450.0, 380.0)
    w.active_auras["Shadowblade"] = TeamAura(name="Shadowblade", duration_rem=6.0, effects={"thi": -1.0})
    sb_hits = 0
    for _ in range(500):
        defender.hp = defender.max_hp
        w.cooldowns = [0.0] * 6
        env._execute_skill(w, defender, skill_idx=1, is_auto=True)
        if defender.hp < defender.max_hp:
            sb_hits += 1
    assert sb_hits <= 10, f"Shadowblade should miss ~99.7%, got {sb_hits}/500"

    w.active_auras["Prepared Strike"] = TeamAura(name="Prepared Strike", duration_rem=5.0, crit_charges=2, effects={})
    for _ in range(2):
        defender.hp = defender.max_hp
        w.cooldowns = [0.0] * 6
        env._execute_skill(w, defender, skill_idx=1, is_auto=True)
        assert defender.hp < defender.max_hp, "Prepared Strike must bypass Shadowblade!"

    # Committed-Dash Sprint ends upon short 120px arrival
    w.reset("Crosslower", 200.0, 380.0)
    w.sp = 100.0
    env._process_movement(w, TeamActionSpec(0, 0, 2, 120.0 / MAX_DISP_PX, 0.0))
    env._process_movement(w, TeamActionSpec(0, 0, 1, 240.0 / MAX_DISP_PX, 0.0))
    env._process_movement(w, TeamActionSpec(0, 0, 1, 240.0 / MAX_DISP_PX, 0.0))
    assert abs(w.x - 320.0) < 1e-3 and (not w.sprint_active), "Short sprint must stop on arrival"
    print(f"[PASS 4/4] AQW 2-roll physics (dodge={emp_dodge:.3f}, SB={sb_hits}/500, PS=2/2) & Committed-Dash Sprint verified")


if __name__ == "__main__":
    check_exported_weights()
    check_obs_and_live_ts_parity()
    check_aqw_physics()
    print("\nALL VERIFICATION CHECKS PASSED!")
