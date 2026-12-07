#!/usr/bin/env python3
"""
sim/bludrut_team_env.py
Generalized N-vs-N Bludrut Brawl Simulator (Default: 2v2; 3v3-ready with zero rewrite).
100% Data-Driven from sim/data/aqw_classes_spec.json (all 6 verified Non-OP classes)
and exact SWF Plate_28 door AABBs + asset_23 isSolid corner colliders.

Observation Schema v3 (Entity-Set, Unified 1v1 + 2v2, 3v3-Ready):
  - Self Features:   SELF_OBS_DIM = 43
      [0..16]  17 core state (hp, mp, sp, can_sprint, in_combat, ooc_frac, cell, x, y, alive,
                              s1..s4_ready, in_dmg_mult, out_dmg_mult, is_stunned)
      [17..24]  8 SWF obstacle-aware door sensors (mid_dx/dy, focus_opp_dx/dy, near_dx/dy, hops_mid, hops_opp)
      [25]      1 shield_frac (Safeguard intSG / max_hp)
      [26..29]  4 skill cooldown progress fractions (s1..s4_cd_frac in [0, 1])
      [30..33]  4 specific self buff flags (Prepared Strike, On Guard, Thin Air, Drums/HoT)
      [34..36]  3 ally regroup sensors (ally_door_dx, ally_door_dy, ally_hops; 0 in 1v1 or same room)
      [37..42]  6 class one-hot (Warrior, Healer, Bard, Ninja, Defender, Dragonlord)
  - Per-Entity Slot: ENT_OBS_DIM = 32  x  N_SLOTS (2v2/1v1: 3 = [Ally0, Enemy0, Enemy1]; 3v3: 5)
      [0..14]  15 core entity state (is_valid, is_alive, is_ally, same_cell, cell, rel_x, rel_y,
                                     in_melee, hp_frac, mp_frac, in_dmg_mult, is_stunned,
                                     out_dmg_mult, melee_dx, melee_dy)
      [15..20]  6 multi-class & team features (shield_frac, in_ranged, has_hot_or_buff,
                                               has_debuff, hops_norm, role_support_flag)
      [21..22]  2 entity velocity (ent_vx, ent_vy normalized by 480 px/s, 0 if different room)
      [23..28]  6 entity class one-hot (exact class identity)
      [29..31]  3 tactical counterplay aura flags (On Guard, Shadowblade, Thin Air)
  - Total Actor Obs (Unified 1v1+2v2): 43 + 3 * 32 = 139 dims
  - Centralized CTDE Critic Obs: 139 + 25 = 164 dims

Action Space (Decoupled Compound + Entity-Pointer Target Head):
  - combat_act: 0=NONE, 1..4=S1..S4 (Auto Attack runs automatically on selected hostile target)
  - target_act: 0=Self, 1..N_SLOTS=Entity Slot (in 2v2: 0=Self, 1=Ally, 2=Enemy0, 3=Enemy1)
  - move_type:  0=STAND, 1=WALK, 2=SPRINT
  - target_dx, target_dy: normalized displacement [-1, 1]
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from sim.world.bludrut_map import (
        SCREEN_INDICES,
        CELL_GRAPH_DIST,
        WALK_BOUNDS,
        ROOM_DOORS,
        ROOM_SOLIDS,
        AVATAR_SOLID_PAD_X,
        AVATAR_SOLID_PAD_Y,
        SAFEZONE_SPAWN,
        SPAWN_COORDS,
        BLUDRUT_NPCS,
        DoorTrigger,
    )
    from sim.combat.mrm import ManaRecoveryModel, RegenerationEngine
    from sim.combat.classes import (
        CLASS_ORDER,
        NUM_CLASSES,
        COMP_POOL_2V2,
        ClassProfile,
        TeamSkillSpec,
        get_class_profile,
        validate_team_comp,
    )
except ModuleNotFoundError:
    import sys
    from pathlib import Path
    _sim_dir = Path(__file__).resolve().parent
    if str(_sim_dir) not in sys.path:
        sys.path.insert(0, str(_sim_dir))
    from world.bludrut_map import (
        SCREEN_INDICES,
        CELL_GRAPH_DIST,
        WALK_BOUNDS,
        ROOM_DOORS,
        ROOM_SOLIDS,
        AVATAR_SOLID_PAD_X,
        AVATAR_SOLID_PAD_Y,
        SAFEZONE_SPAWN,
        SPAWN_COORDS,
        BLUDRUT_NPCS,
        DoorTrigger,
    )
    from combat.mrm import ManaRecoveryModel, RegenerationEngine
    from combat.classes import (
        CLASS_ORDER,
        NUM_CLASSES,
        COMP_POOL_2V2,
        ClassProfile,
        TeamSkillSpec,
        get_class_profile,
        validate_team_comp,
    )

# ==============================================================================
# 1. CONSTANTS & DIMENSIONS
# ==============================================================================
FLOOR_X_MIN = WALK_BOUNDS["x_min"]
FLOOR_X_MAX = WALK_BOUNDS["x_max"]
FLOOR_Y_MIN = WALK_BOUNDS["y_min"]
FLOOR_Y_MAX = WALK_BOUNDS["y_max"]
FLOOR_WIDTH = FLOOR_X_MAX - FLOOR_X_MIN
FLOOR_HEIGHT = FLOOR_Y_MAX - FLOOR_Y_MIN

MELEE_RANGE_X = 340.0
MELEE_RANGE_Y = 32.0
CLEAVE_RANGE_X = 440.0
CLEAVE_RANGE_Y = 42.0
RANGED_RANGE_X = 840.0
RANGED_RANGE_Y = 180.0

BASE_SPEED_PX = 8.0 * 20.0 * 0.10   # 16.0 px/tick (160 px/s)
SPRINT_MULT = 3.0
SP_SPRINT_COST = 50.0
MAX_DISP_PX = 300.0
SIM_TIMESTEP = 0.10
DEFAULT_MAX_MATCH_TIME = 1200.0

SELF_OBS_DIM = 57
ENT_OBS_DIM = 38
VEL_NORM_PX_S = 480.0
PRIV_PER_SLOT_DIM = 5   # 4 CDs + SP
GLOBAL_CRITIC_EXTRA = 13


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def get_obs_dims(team_size: int = 2) -> Tuple[int, int, int]:
    """Returns (n_slots, actor_obs_dim, critic_obs_dim) for N vs N."""
    n_slots = 2 * team_size - 1
    actor_dim = SELF_OBS_DIM + n_slots * ENT_OBS_DIM
    critic_dim = actor_dim + n_slots * PRIV_PER_SLOT_DIM + GLOBAL_CRITIC_EXTRA
    return n_slots, actor_dim, critic_dim


# ==============================================================================
# 2. ACTION SPEC
# ==============================================================================
@dataclass(frozen=True)
class TeamActionSpec:
    combat_act: int = 0     # 0=NONE, 1..4=S1..S4
    target_act: int = 2     # 0=Self, 1..team_size-1=Allies, team_size..2*team_size-1=Enemies
    move_type: int = 0      # 0=STAND, 1=WALK, 2=SPRINT
    target_dx: float = 0.0  # [-1, 1]
    target_dy: float = 0.0  # [-1, 1]


RawTeamAction = Union[TeamActionSpec, Sequence[Union[int, float]]]


def parse_team_action(raw: RawTeamAction) -> TeamActionSpec:
    if isinstance(raw, TeamActionSpec):
        return raw
    return TeamActionSpec(
        combat_act=int(raw[0]),
        target_act=int(raw[1]),
        move_type=int(raw[2]),
        target_dx=_clamp(float(raw[3]), -1.0, 1.0),
        target_dy=_clamp(float(raw[4]), -1.0, 1.0),
    )


# ==============================================================================
# 3. AURA & MULTI-CLASS ENTITY MODEL
# ==============================================================================
@dataclass
class TeamAura:
    name: str
    duration_rem: float
    is_stun: bool = False
    crit_charges: int = 0
    stacks: int = 1
    max_stacks: int = 1
    effects: Dict[str, float] = field(default_factory=dict)
    hot_per_2s: float = 0.0
    dot_per_2s: float = 0.0
    dot_scaling: bool = False
    tick_accum: float = 0.0
    source_id: str = ""
    is_taunt: bool = False


@dataclass
class TeamEntity:
    ent_id: str
    name: str
    team: int                  # 0=Blue, 1=Red
    slot_in_team: int          # 0..team_size-1
    is_player: bool
    profile: ClassProfile
    cell: str
    x: float
    y: float

    hp: float = 8455.0
    max_hp: float = 8455.0
    mp: float = 100.0
    max_mp: float = 100.0
    sp: float = 100.0
    max_sp: float = 100.0
    shield_hp: float = 0.0     # Safeguard intSG absorb shield
    shield_rem: float = 0.0
    is_alive: bool = True

    gcd_rem: float = 0.0
    cooldowns: List[float] = field(default_factory=lambda: [0.0] * 6)
    time_since_combat: float = 15.0
    in_combat: bool = False
    active_auras: Dict[str, TeamAura] = field(default_factory=dict)

    # Last hostile target ID (for background Auto Attack)
    auto_target_id: str = ""
    last_damaged_by_team: Optional[int] = None
    last_damaged_by_id: str = ""

    # Step-level reward & diagnostic accumulators
    step_dmg_dealt: float = 0.0
    step_execute_dmg_bonus: float = 0.0
    step_dmg_taken: float = 0.0
    step_ally_heal_done: float = 0.0
    step_ally_shield_done: float = 0.0
    step_self_heal_done: float = 0.0
    step_cc_applied: int = 0
    step_wasted_buff_pen: float = 0.0
    step_sz_reset_bonus: float = 0.0
    step_tactical_break_bonus: float = 0.0
    step_sprint_started: bool = False

    # Safezone & Navigation States
    can_enter_sz: bool = False
    sz_reset_pending: bool = False
    touched_mid: bool = False
    illegal_sz_entered: bool = False
    entered_deadend_cell: str = ""
    attempted_move: bool = False
    hit_solid_wall: bool = False
    scraped_boundary: bool = False
    used_sprint: bool = False
    sprint_active: bool = False
    sprint_rem: float = 0.0
    respawn_timer: float = 0.0
    is_resting: bool = False
    same_room_out_rng_sec: float = 0.0
    # v6 Tactical Disengage (<10s), Human Target-Drop/Re-Acq Delay & Pile-Up Focus Sensors
    tactical_hop_origin: str = ""
    tactical_hop_timer: float = 0.0
    tactical_hop_reentered_this_step: bool = False
    tactical_break_cd: float = 0.0
    recent_hop_timestamps: List[float] = field(default_factory=list)
    target_reacq_lock: Dict[str, float] = field(default_factory=dict)
    incoming_hits: List[Tuple[float, str, float]] = field(default_factory=list)
    sparring_sticky_target_id: str = ""
    sparring_sticky_rem: float = 0.0

    # Committed Point-and-Click Movement (AQW Flash Physics)
    dest_x: float = 0.0
    dest_y: float = 0.0
    move_speed: float = 0.0
    is_moving: bool = False
    vx: float = 0.0
    vy: float = 0.0
    is_active_in_match: bool = True

    def apply_profile(self, profile: ClassProfile) -> None:
        self.profile = profile
        self.max_hp = profile.max_hp
        self.max_mp = profile.max_mp

    @property
    def role_name(self) -> str:
        return self.profile.name

    @property
    def is_stunned(self) -> bool:
        return any(a.is_stun and a.duration_rem > 0.0 for a in self.active_auras.values())

    @property
    def incoming_dmg_mult(self) -> float:
        # Verified additive stacking from AQW server `stu` packets (Warrior 0.9 + On Guard -0.50 = 0.40)
        val = self.profile.base_cai
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "cai" in a.effects:
                val += a.effects["cai"] * a.stacks
        return float(max(0.1, val))

    @property
    def all_out_mult(self) -> float:
        # Verified additive $cao stacking (Bard 1.0 + Drums +0.20 = 1.20; Warrior 1.0 + Dissonance -0.15 = 0.85)
        val = self.profile.base_cao
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "cao" in a.effects:
                val += a.effects["cao"] * a.stacks
        return float(max(0.1, val))

    @property
    def outgoing_dmg_mult(self) -> float:
        cpo = self.profile.base_cpo
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "cpo" in a.effects:
                cpo += a.effects["cpo"] * a.stacks
        return float(max(0.1, self.all_out_mult * max(0.1, cpo)))

    @property
    def magical_out_mult(self) -> float:
        return float(max(0.1, self.all_out_mult * self.profile.base_cmo))

    @property
    def dodge_rate(self) -> float:
        val = self.profile.dodge_rate
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "tdo" in a.effects:
                val += a.effects["tdo"] * a.stacks
        return float(min(0.86, max(0.0, val)))

    @property
    def hit_rate(self) -> float:
        val = self.profile.hit_rate
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "thi" in a.effects:
                val += a.effects["thi"] * a.stacks
        return float(val)

    @property
    def crit_rate(self) -> float:
        val = self.profile.crit_rate
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "tcr" in a.effects:
                val += a.effects["tcr"] * a.stacks
        return float(min(1.0, max(0.0, val)))

    @property
    def cdr(self) -> float:
        val = self.profile.base_haste
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "tha" in a.effects:
                val += a.effects["tha"] * a.stacks
        return float(min(0.50, max(0.0, val)))

    @property
    def mana_cost_mult(self) -> float:
        mult = 1.0
        for a in self.active_auras.values():
            if a.duration_rem > 0.0 and "cmc" in a.effects:
                mult += a.effects["cmc"]
        return float(max(0.25, mult))

    def has_buff_or_hot(self) -> bool:
        for name, a in self.active_auras.items():
            if a.duration_rem > 0.0 and (
                a.hot_per_2s > 0.0 or name in ("Drums of War", "On Guard", "Prepared Strike", "Thin Air", "Clear Mind")
            ):
                return True
        return self.shield_hp > 0.0

    def has_debuff(self) -> bool:
        for name, a in self.active_auras.items():
            if a.duration_rem > 0.0 and (
                a.dot_per_2s > 0.0
                or name in ("Shadowblade", "Crushed", "Cursed Blood", "Dissonance", "Inhibition", "Searing Heat")
            ):
                return True
        return False

    def reset(self, cell: str, x: float, y: float) -> None:
        self.cell = cell
        self.x = x
        self.y = y
        self.hp = self.max_hp
        self.mp = self.max_mp
        self.sp = self.max_sp
        self.shield_hp = 0.0
        self.shield_rem = 0.0
        self.is_alive = True
        self.respawn_timer = 0.0
        self.gcd_rem = 0.0
        self.cooldowns = [0.0] * 6
        self.time_since_combat = 15.0
        self.in_combat = False
        self.active_auras.clear()
        self.auto_target_id = ""
        self.last_damaged_by_team = None
        self.last_damaged_by_id = ""
        self.clear_step_stats()
        self.can_enter_sz = False
        self.sz_reset_pending = False
        self.touched_mid = False
        self.illegal_sz_entered = False
        self.entered_deadend_cell = ""
        self.attempted_move = False
        self.hit_solid_wall = False
        self.scraped_boundary = False
        self.used_sprint = False
        self.sprint_active = False
        self.sprint_rem = 0.0
        self.is_resting = False
        self.same_room_out_rng_sec = 0.0
        self.tactical_hop_origin = ""
        self.tactical_hop_timer = 0.0
        self.tactical_hop_reentered_this_step = False
        self.tactical_break_cd = 0.0
        self.recent_hop_timestamps.clear()
        self.target_reacq_lock.clear()
        self.incoming_hits.clear()
        self.sparring_sticky_target_id = ""
        self.sparring_sticky_rem = 0.0
        self.dest_x = x
        self.dest_y = y
        self.move_speed = 0.0
        self.is_moving = False
        self.vx = 0.0
        self.vy = 0.0
        self.is_active_in_match = True

    def clear_step_stats(self) -> None:
        self.step_dmg_dealt = 0.0
        self.step_execute_dmg_bonus = 0.0
        self.step_dmg_taken = 0.0
        self.step_ally_heal_done = 0.0
        self.step_ally_shield_done = 0.0
        self.step_self_heal_done = 0.0
        self.step_cc_applied = 0
        self.step_wasted_buff_pen = 0.0
        self.step_sz_reset_bonus = 0.0
        self.step_tactical_break_bonus = 0.0
        self.step_sprint_started = False
        self.tactical_hop_reentered_this_step = False


# ==============================================================================
# 4. GEOMETRY HELPERS (1:1 WITH SWF bludrut_map.py)
# ==============================================================================
def _seg_hits_box(
    x1: float, y1: float, x2: float, y2: float,
    bx_min: float, bx_max: float, by_min: float, by_max: float,
) -> bool:
    if (bx_min <= x1 <= bx_max and by_min <= y1 <= by_max) or (
        bx_min <= x2 <= bx_max and by_min <= y2 <= by_max
    ):
        return True
    dx = x2 - x1
    dy = y2 - y1
    p = (-dx, dx, -dy, dy)
    q = (x1 - bx_min, bx_max - x1, y1 - by_min, by_max - y1)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u2:
                    return False
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return False
                if t < u2:
                    u2 = t
    return u1 <= u2


def point_in_solid(cell: str, px: float, py: float) -> bool:
    for s in ROOM_SOLIDS.get(cell, ()):
        if (
            s.x_min - AVATAR_SOLID_PAD_X <= px <= s.x_max + AVATAR_SOLID_PAD_X
            and s.y_min - AVATAR_SOLID_PAD_Y <= py <= s.y_max + AVATAR_SOLID_PAD_Y
        ):
            return True
    return False


def seg_hits_solid(cell: str, x1: float, y1: float, x2: float, y2: float) -> bool:
    for s in ROOM_SOLIDS.get(cell, ()):
        if _seg_hits_box(
            x1, y1, x2, y2,
            s.x_min - AVATAR_SOLID_PAD_X,
            s.x_max + AVATAR_SOLID_PAD_X,
            s.y_min - AVATAR_SOLID_PAD_Y,
            s.y_max + AVATAR_SOLID_PAD_Y,
        ):
            return True
    return False


def _intersects_door(x1: float, y1: float, x2: float, y2: float, door: DoorTrigger) -> bool:
    return _seg_hits_box(x1, y1, x2, y2, door.x_min, door.x_max, door.y_min, door.y_max)


def skill_in_range(atk: TeamEntity, tgt: TeamEntity, skill: TeamSkillSpec) -> bool:
    if atk.ent_id == tgt.ent_id:
        return True
    if atk.cell != tgt.cell:
        return False
    if skill.range_px >= 2000.0:
        return True
    dx = abs(atk.x - tgt.x)
    dy = abs(atk.y - tgt.y)
    if skill.range_px >= 700.0:
        return dx <= RANGED_RANGE_X and dy <= RANGED_RANGE_Y
    if skill.range_px >= 380.0:
        return dx <= CLEAVE_RANGE_X and dy <= CLEAVE_RANGE_Y
    return dx <= MELEE_RANGE_X and dy <= MELEE_RANGE_Y


# ==============================================================================
# 5. GENERALIZED N-vs-N BLUDRUT BRAWL ENVIRONMENT
# ==============================================================================
class BludrutTeamEnv:
    DT = SIM_TIMESTEP
    REGEN_INTERVAL = RegenerationEngine.TICK_INTERVAL
    RESPAWN_DELAY = 10.0

    def __init__(
        self,
        team_size: int = 2,
        blue_classes: Optional[Sequence[str]] = None,
        red_classes: Optional[Sequence[str]] = None,
        randomize_comps: bool = True,
        seed: Optional[int] = None,
        target_kills: int = 10,
        max_match_time: float = DEFAULT_MAX_MATCH_TIME,
        arena_colosseum: bool = False,
        colosseum_doors: bool = False,
        prob_1v1: float = 0.0,
        force_1v1: bool = False,
        weapon_rng_mode: str = "unstable",
    ):
        assert team_size in (2, 3), f"team_size must be 2 or 3, got {team_size}"
        self.team_size = team_size
        self.n_agents = 2 * team_size
        self.n_slots, self.actor_obs_dim, self.critic_obs_dim = get_obs_dims(team_size)
        self.rng = random.Random(seed)
        self.prob_1v1 = float(prob_1v1) if team_size == 2 else 0.0
        self.force_1v1 = bool(force_1v1) if team_size == 2 else False
        self.is_1v1_episode = self.force_1v1
        self.weapon_rng_mode = weapon_rng_mode  # "unstable" (0-60: U[0,2]) or "stable" (30-30: 1.0)

        self.fixed_blue_classes = validate_team_comp(blue_classes, team_size) if blue_classes else None
        self.fixed_red_classes = validate_team_comp(red_classes, team_size) if red_classes else None
        self.randomize_comps = randomize_comps if (blue_classes is None and red_classes is None) else False

        self.target_kills = target_kills
        self.arena_colosseum = arena_colosseum
        self.colosseum_doors = colosseum_doors
        if max_match_time == DEFAULT_MAX_MATCH_TIME:
            if target_kills == 1:
                self.max_match_time = 90.0 if arena_colosseum else 120.0
            elif target_kills == 2:
                self.max_match_time = 180.0 if arena_colosseum else 200.0
            elif target_kills == 3:
                self.max_match_time = 200.0 if arena_colosseum else 240.0
            elif arena_colosseum:
                self.max_match_time = 240.0
            else:
                self.max_match_time = 300.0
        else:
            self.max_match_time = max_match_time

        self.match_time = 0.0
        self.regen_timer = 0.0
        self.round_active = True
        self.round_stall_timer = 0.0
        self.team_kills = [0, 0]
        self.team_deaths = [0, 0]
        self.npc_aggro: Dict[int, Optional[TeamEntity]] = {}
        self.npc_atk_cd: Dict[int, float] = {}
        self.npcs: Dict[int, TeamEntity] = {}

        # Players ordered: [B0, B1, ..., R0, R1, ...]
        self.players: List[TeamEntity] = []
        self.player_by_id: Dict[str, TeamEntity] = {}
        self._init_players()
        self._init_npcs()

    def _sample_comp(self) -> List[str]:
        if self.team_size == 2:
            # v6.3: boost matchups containing Classic Defender or Classic Dragonlord (1.4x for 1, 1.8x for both)
            weights = []
            for comp in COMP_POOL_2V2:
                n_hard = int("Classic Defender" in comp) + int("Classic Dragonlord" in comp)
                weights.append(1.8 if n_hard == 2 else (1.4 if n_hard == 1 else 1.0))
            c = list(self.rng.choices(COMP_POOL_2V2, weights=weights, k=1)[0])
            if self.rng.random() < 0.5:
                c.reverse()
            return c
        return self.rng.sample(list(CLASS_ORDER), self.team_size)

    def _init_players(self) -> None:
        b_names = self.fixed_blue_classes or self._sample_comp()
        r_names = self.fixed_red_classes or self._sample_comp()
        self.players.clear()
        self.player_by_id.clear()
        for slot in range(self.team_size):
            prof = get_class_profile(b_names[slot])
            ent = TeamEntity(
                ent_id=f"p:B{slot}",
                name=f"blue_{slot}",
                team=0,
                slot_in_team=slot,
                is_player=True,
                profile=prof,
                cell="Enter0",
                x=SAFEZONE_SPAWN["Enter0"]["x"],
                y=SAFEZONE_SPAWN["Enter0"]["y"],
                hp=prof.max_hp,
                max_hp=prof.max_hp,
            )
            self.players.append(ent)
            self.player_by_id[ent.ent_id] = ent
        for slot in range(self.team_size):
            prof = get_class_profile(r_names[slot])
            ent = TeamEntity(
                ent_id=f"p:R{slot}",
                name=f"red_{slot}",
                team=1,
                slot_in_team=slot,
                is_player=True,
                profile=prof,
                cell="Enter1",
                x=SAFEZONE_SPAWN["Enter1"]["x"],
                y=SAFEZONE_SPAWN["Enter1"]["y"],
                hp=prof.max_hp,
                max_hp=prof.max_hp,
            )
            self.players.append(ent)
            self.player_by_id[ent.ent_id] = ent

    def _init_npcs(self) -> None:
        self.npcs.clear()
        self.npc_aggro.clear()
        self.npc_atk_cd.clear()
        dummy_prof = get_class_profile("Battle Warrior")
        for defn in BLUDRUT_NPCS:
            self.npcs[defn.mon_map_id] = TeamEntity(
                ent_id=f"m:{defn.mon_map_id}",
                name=defn.name,
                team=defn.team,
                slot_in_team=-1,
                is_player=False,
                profile=dummy_prof,
                cell=defn.cell,
                x=488.0,
                y=350.0,
                hp=defn.max_hp,
                max_hp=defn.max_hp,
            )
            self.npc_aggro[defn.mon_map_id] = None
            self.npc_atk_cd[defn.mon_map_id] = 0.0

    def get_slots_for(self, me: TeamEntity) -> List[TeamEntity]:
        """Deterministic entity ordering for agent `me`: Allies first, then Enemies."""
        allies = [p for p in self.players if p.team == me.team and p.ent_id != me.ent_id]
        enemies = [p for p in self.players if p.team != me.team]
        return allies + enemies

    def get_target_list(self, me: TeamEntity) -> List[TeamEntity]:
        """Target indices: 0 = Self, 1..n_allies = Allies, n_allies+1.. = Enemies."""
        return [me] + self.get_slots_for(me)

    # --------------------------------------------------------------------------
    # RESET & SPAWN CURRICULUM
    # --------------------------------------------------------------------------
    def reset(
        self,
        blue_classes: Optional[Sequence[str]] = None,
        red_classes: Optional[Sequence[str]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        self.match_time = 0.0
        self.regen_timer = 0.0
        self.round_active = True
        self.round_stall_timer = 0.0
        self.team_kills = [0, 0]
        self.team_deaths = [0, 0]
        self.is_1v1_episode = (
            self.team_size == 2
            and (self.force_1v1 or (self.prob_1v1 > 0.0 and self.rng.random() < self.prob_1v1))
        )

        if blue_classes is not None:
            valid_b = validate_team_comp(blue_classes, self.team_size)
            for slot in range(self.team_size):
                self.players[slot].apply_profile(get_class_profile(valid_b[slot]))
        elif self.randomize_comps:
            b_comp = self._sample_comp()
            for slot in range(self.team_size):
                self.players[slot].apply_profile(get_class_profile(b_comp[slot]))

        if red_classes is not None:
            valid_r = validate_team_comp(red_classes, self.team_size)
            for slot in range(self.team_size):
                self.players[self.team_size + slot].apply_profile(get_class_profile(valid_r[slot]))
        elif self.randomize_comps:
            r_comp = self._sample_comp()
            for slot in range(self.team_size):
                self.players[self.team_size + slot].apply_profile(get_class_profile(r_comp[slot]))

        if self.arena_colosseum:
            if not self.colosseum_doors:
                # Stage 1: Symmetric 50/50 Left/Right Colosseum spawn (eliminates left-to-right directional bias!)
                swap_lr = self.rng.random() < 0.5
                for p in self.players:
                    on_left = (p.team == 0) ^ swap_lr
                    px = self.rng.uniform(200.0, 440.0) if on_left else self.rng.uniform(520.0, 760.0)
                    py = self.rng.uniform(300.0, 460.0)
                    p.reset("Crosslower", px, py)
                    p.touched_mid = True
            else:
                # Stage 2: 25% Crosslower, 75% Mid vs B1 / split 1-2 hops around Mid
                if self.rng.random() < 0.25:
                    for p in self.players:
                        px = self.rng.uniform(150.0, 810.0)
                        py = self.rng.uniform(320.0, 440.0)
                        p.reset("Crosslower", px, py)
                        p.touched_mid = True
                else:
                    s2_cells = ["Crosslower", "Crossupper", "Morale0A", "Morale1A", "Morale0B", "Morale1B"]
                    b_cell = self.rng.choice(s2_cells)
                    r_cell = self.rng.choice([c for c in s2_cells if c != b_cell])
                    for p in self.players:
                        c = b_cell if p.team == 0 else r_cell
                        if p.slot_in_team > 0 and self.rng.random() < 0.35:
                            c = self.rng.choice(s2_cells)
                        p.reset(c, self.rng.uniform(160.0, 800.0), self.rng.uniform(325.0, 430.0))
                        p.touched_mid = True
        else:
            # Stage 3 v6.1: 100% Real-Physics Full-Map Curriculum (zero fake-physics Colosseum conflict!)
            # 15% Mid vs B1 | 9% Regroup | 14% Safezone Opening | 14% SZ Reset
            # 12% Chase Fleeing Weak B vs Healthy Bodyblocker A | 12% Pile-Up Hop-Rehop (50% escape / 50% rehop)
            # 24% Real-Physics 2v2 Mid Brawl (60% asymmetric HP + Thin Air for sharp execute & FocusSync!)
            r_spawn = self.rng.random()
            if r_spawn < 0.15 or (self.is_1v1_episode and r_spawn < 0.26):
                # 1 team holds Mid (Crosslower), other team stages together in their B1 (Morale0A / Morale1A)
                mid_team = self.rng.choice((0, 1))
                for p in self.players:
                    if p.team == mid_team:
                        px = self.rng.uniform(260.0, 700.0)
                        py = self.rng.uniform(325.0, 445.0)
                        p.reset("Crosslower", px, py)
                    else:
                        b1_cell = "Morale0A" if p.team == 0 else "Morale1A"
                        px = self.rng.uniform(520.0, 760.0) if p.team == 0 else self.rng.uniform(200.0, 440.0)
                        py = self.rng.uniform(325.0, 435.0)
                        p.reset(b1_cell, px, py)
                    p.touched_mid = True
            elif r_spawn < 0.24 and not self.is_1v1_episode:
                # Lagging-Ally Regroup Start (2v2): 1 ally ready at B1, 1 ally 1-2 rooms behind, enemies in Mid
                lag_team = self.rng.choice((0, 1))
                lag_slot = self.rng.choice((0, 1))
                for p in self.players:
                    if p.team != lag_team:
                        p.reset("Crosslower", self.rng.uniform(260.0, 700.0), self.rng.uniform(325.0, 445.0))
                    else:
                        side = "0" if p.team == 0 else "1"
                        if p.slot_in_team == lag_slot:
                            c = self.rng.choice((f"Morale{side}B", f"Morale{side}C"))
                        else:
                            c = f"Morale{side}A"
                        p.reset(c, self.rng.uniform(220.0, 740.0), self.rng.uniform(325.0, 435.0))
                    p.touched_mid = True
            elif r_spawn < 0.38:
                # Official Safezone Opening (Enter0 vs Enter1) — trains Buff & Sprint discipline!
                for p in self.players:
                    sz = "Enter0" if p.team == 0 else "Enter1"
                    jitter = (p.slot_in_team - 0.5) * 35.0
                    p.reset(sz, SAFEZONE_SPAWN[sz]["x"] + jitter, SAFEZONE_SPAWN[sz]["y"])
            elif r_spawn < 0.52:
                # Reverse Curriculum Safezone Reset (Backward Chaining: B3 -> B2 -> B1 -> Crosslower) + Sprint Chase!
                self.round_active = False
                crisis_team = self.rng.choice((0, 1))
                dead_slot = 1 if self.is_1v1_episode else self.rng.choice((0, 1))
                d_roll = self.rng.random()
                post_kill_clear = (d_roll >= 0.60) and (self.rng.random() < 0.50)
                for p in self.players:
                    if p.team == crisis_team:
                        if (not self.is_1v1_episode) and p.slot_in_team == dead_slot:
                            sz = "Enter0" if p.team == 0 else "Enter1"
                            p.reset(sz, SAFEZONE_SPAWN[sz]["x"], SAFEZONE_SPAWN[sz]["y"])
                            p.is_alive = False
                            p.hp = 0.0
                            p.respawn_timer = self.rng.uniform(5.0, 9.5)
                        else:
                            side = "0" if p.team == 0 else "1"
                            if d_roll < 0.32:
                                c = f"Morale{side}C"
                                px = self.rng.uniform(135.0, 290.0) if p.team == 0 else self.rng.uniform(670.0, 825.0)
                                py = self.rng.uniform(308.0, 365.0)
                            elif d_roll < 0.60:
                                c = f"Morale{side}B"
                                px = self.rng.uniform(140.0, 420.0) if p.team == 0 else self.rng.uniform(540.0, 820.0)
                                py = self.rng.uniform(315.0, 405.0)
                            else:
                                c = self.rng.choice(("Crosslower", "Crosslower", f"Morale{side}A"))
                                px = self.rng.uniform(220.0, 740.0)
                                py = self.rng.uniform(330.0, 445.0)
                            p.reset(c, px, py)
                            p.hp = p.max_hp * self.rng.uniform(0.16, 0.45)
                            p.sp = self.rng.uniform(60.0, 100.0)
                            p.in_combat = True
                            p.time_since_combat = 0.0
                            p.can_enter_sz = True
                            p.sz_reset_pending = True
                            p.touched_mid = True
                    else:
                        opp_sz = "Enter0" if p.team == 0 else "Enter1"
                        opp_side = "0" if p.team == 0 else "1"
                        if post_kill_clear:
                            p.reset(opp_sz, SAFEZONE_SPAWN[opp_sz]["x"], SAFEZONE_SPAWN[opp_sz]["y"])
                            p.is_alive = False
                            p.hp = 0.0
                            p.respawn_timer = self.rng.uniform(6.0, 9.5)
                        else:
                            c = self.rng.choice(("Crosslower", "Crosslower", f"Morale{opp_side}A"))
                            p.reset(c, self.rng.uniform(220.0, 740.0), self.rng.uniform(330.0, 445.0))
                            p.can_enter_sz = True
                            p.touched_mid = True
                            if p.slot_in_team == 0 and self.rng.random() < 0.45:
                                p.hp = p.max_hp * self.rng.uniform(0.18, 0.35)
                                p.sz_reset_pending = True
                            else:
                                p.hp = p.max_hp * self.rng.uniform(0.55, 1.0)
                            if p.role_name == "Classic Ninja" and self.rng.random() < 0.60:
                                p.active_auras["Thin Air"] = TeamAura(
                                    name="Thin Air", duration_rem=24.0, stacks=self.rng.randint(2, 5), max_stacks=6,
                                    effects={"tdo": 0.05, "tha": 0.05}, source_id=p.ent_id,
                                )
            elif r_spawn < 0.64 and not self.is_1v1_episode:
                # v6.1 Scenario A: Chase Fleeing Critical Enemy B vs Healthy Bodyblocker A in Melee!
                # Enemy B flees via live-2v2 low-HP disengage (<28% HP -> own B1 door even while round_active=True!)
                hunter_team = self.rng.choice((0, 1))
                flee_slot = self.rng.choice((0, 1))
                for p in self.players:
                    if p.team == hunter_team:
                        px = self.rng.uniform(360.0, 560.0)
                        py = self.rng.uniform(345.0, 420.0)
                        p.reset("Crosslower", px, py)
                        p.hp = p.max_hp * self.rng.uniform(0.75, 1.0)
                        p.sp = self.rng.uniform(75.0, 100.0)
                        p.in_combat = True; p.time_since_combat = 0.0
                        p.touched_mid = True
                    else:
                        if p.slot_in_team == flee_slot:
                            # Critical-HP Enemy B fleeing toward own Morale0A/Morale1A door (250-400px away!)
                            px = self.rng.uniform(170.0, 290.0) if p.team == 0 else self.rng.uniform(670.0, 790.0)
                            py = self.rng.uniform(315.0, 385.0)
                            p.reset("Crosslower", px, py)
                            p.hp = p.max_hp * self.rng.uniform(0.15, 0.26)
                            p.sp = self.rng.uniform(65.0, 100.0)
                            p.vx = -320.0 if p.team == 0 else 320.0
                        else:
                            # Healthy Bodyblocker Enemy A right in melee range!
                            px = self.rng.uniform(410.0, 550.0)
                            py = self.rng.uniform(350.0, 420.0)
                            p.reset("Crosslower", px, py)
                            p.hp = p.max_hp * self.rng.uniform(0.80, 1.0)
                            if p.role_name == "Classic Ninja" and self.rng.random() < 0.65:
                                p.active_auras["Thin Air"] = TeamAura(
                                    name="Thin Air", duration_rem=24.0, stacks=self.rng.randint(3, 6), max_stacks=6,
                                    effects={"tdo": 0.05, "tha": 0.05}, source_id=p.ent_id,
                                )
                        p.in_combat = True; p.time_since_combat = 0.0
                        p.touched_mid = True
            elif r_spawn < 0.76 and not self.is_1v1_episode:
                # v6.1 Scenario B: Pile-Up Focus Survival with Backward Chaining!
                # 50% Phase 2 (just stepped out -> learn high-value re-hop while enemies focus healthy ally!)
                # 50% Phase 1 (close to door under 2-enemy pile-up -> discover hop-out escape!)
                victim_team = self.rng.choice((0, 1))
                victim_slot = self.rng.choice((0, 1))
                rehop_phase = self.rng.random() < 0.50
                door_region = self.rng.choice(("left", "top", "right"))
                victim_ent = self.players[(0 if victim_team == 0 else 2) + victim_slot]
                ally_ent = self.players[(0 if victim_team == 0 else 2) + (1 - victim_slot)]
                opp_ents = [q for q in self.players if q.team != victim_team]
                if rehop_phase:
                    if door_region == "top":
                        v_cell, vx, vy = "Crossupper", self.rng.uniform(430.0, 545.0), self.rng.uniform(440.0, 470.0)
                    elif door_region == "left":
                        v_cell, vx, vy = "Morale0A", self.rng.uniform(760.0, 835.0), self.rng.uniform(315.0, 365.0)
                    else:
                        v_cell, vx, vy = "Morale1A", self.rng.uniform(125.0, 200.0), self.rng.uniform(315.0, 365.0)
                    victim_ent.reset(v_cell, vx, vy)
                    victim_ent.hp = victim_ent.max_hp * self.rng.uniform(0.38, 0.58)
                    victim_ent.sp = self.rng.uniform(65.0, 100.0)
                    victim_ent.in_combat = True; victim_ent.time_since_combat = 0.0
                    victim_ent.touched_mid = True
                    victim_ent.tactical_hop_origin = "Crosslower"
                    victim_ent.tactical_hop_timer = self.rng.uniform(0.6, 2.0)
                    victim_ent.tactical_break_cd = 8.0
                    ally_ent.reset("Crosslower", self.rng.uniform(360.0, 600.0), self.rng.uniform(350.0, 430.0))
                    ally_ent.hp = ally_ent.max_hp * self.rng.uniform(0.85, 1.0)
                    ally_ent.in_combat = True; ally_ent.time_since_combat = 0.0
                    ally_ent.touched_mid = True
                    for opp in opp_ents:
                        opp.reset("Crosslower", _clamp(ally_ent.x + self.rng.uniform(-90.0, 90.0), 150.0, 810.0), _clamp(ally_ent.y + self.rng.uniform(-25.0, 25.0), 320.0, 445.0))
                        opp.hp = opp.max_hp * self.rng.uniform(0.70, 1.0)
                        opp.in_combat = True; opp.time_since_combat = 0.0
                        opp.touched_mid = True
                        opp.auto_target_id = ally_ent.ent_id
                        opp.sparring_sticky_target_id = ally_ent.ent_id
                        opp.sparring_sticky_rem = self.rng.uniform(1.8, 2.6)
                else:
                    if door_region == "left":
                        vx, vy = self.rng.uniform(150.0, 235.0), self.rng.uniform(315.0, 360.0)
                    elif door_region == "top":
                        vx, vy = self.rng.uniform(435.0, 540.0), self.rng.uniform(318.0, 355.0)
                    else:
                        vx, vy = self.rng.uniform(725.0, 810.0), self.rng.uniform(315.0, 360.0)
                    victim_ent.reset("Crosslower", vx, vy)
                    victim_ent.hp = victim_ent.max_hp * self.rng.uniform(0.36, 0.56)
                    victim_ent.sp = self.rng.uniform(65.0, 100.0)
                    victim_ent.in_combat = True; victim_ent.time_since_combat = 0.0
                    victim_ent.touched_mid = True
                    for opp in opp_ents:
                        victim_ent.incoming_hits.append((0.0, opp.ent_id, victim_ent.max_hp * 0.14))
                    ax = _clamp(vx + self.rng.uniform(-160.0, 160.0), 160.0, 800.0)
                    ally_ent.reset("Crosslower", ax, self.rng.uniform(365.0, 445.0))
                    ally_ent.hp = ally_ent.max_hp * self.rng.uniform(0.84, 1.0)
                    ally_ent.in_combat = True; ally_ent.time_since_combat = 0.0
                    ally_ent.touched_mid = True
                    for opp in opp_ents:
                        ex = _clamp(vx + self.rng.uniform(-80.0, 80.0), 140.0, 820.0)
                        ey = _clamp(vy + self.rng.uniform(10.0, 45.0), 320.0, 445.0)
                        opp.reset("Crosslower", ex, ey)
                        opp.hp = opp.max_hp * self.rng.uniform(0.75, 1.0)
                        opp.in_combat = True; opp.time_since_combat = 0.0
                        opp.touched_mid = True
                        opp.auto_target_id = victim_ent.ent_id
                    # v6.3: If an enemy is Classic Ninja, 75% chance victim is afflicted by Shadowblade (-100% hit)!
                    enemy_ninja = next((o for o in opp_ents if o.role_name == "Classic Ninja"), None)
                    if enemy_ninja is not None and self.rng.random() < 0.75:
                        victim_ent.active_auras["Shadowblade"] = TeamAura(
                            name="Shadowblade", duration_rem=self.rng.uniform(3.5, 5.8),
                            effects={"thi": -1.0}, source_id=enemy_ninja.ent_id,
                        )
                        if victim_ent.role_name == "Battle Warrior" and self.rng.random() < 0.35:
                            victim_ent.active_auras["Prepared Strike"] = TeamAura(
                                name="Prepared Strike", duration_rem=4.5, crit_charges=2,
                                effects={}, source_id=victim_ent.ent_id,
                            )
            else:
                # Real-Physics Mid Brawl (24% share — replaces fake-physics Colosseum mix with zero physics conflict!)
                swap_lr = self.rng.random() < 0.5
                asym = (not self.is_1v1_episode) and (self.rng.random() < 0.60)
                for p in self.players:
                    on_left = (p.team == 0) ^ swap_lr
                    px = self.rng.uniform(135.0, 450.0) if on_left else self.rng.uniform(510.0, 845.0)
                    p.reset("Crosslower", px, self.rng.uniform(315.0, 465.0))
                    p.touched_mid = True
                    if asym:
                        if p.slot_in_team == 0:
                            p.hp = p.max_hp * self.rng.uniform(0.15, 0.40)
                        else:
                            p.hp = p.max_hp * self.rng.uniform(0.55, 0.95)
                        if p.role_name == "Classic Ninja" and self.rng.random() < 0.65:
                            p.active_auras["Thin Air"] = TeamAura(
                                name="Thin Air", duration_rem=24.0, stacks=self.rng.randint(2, 6), max_stacks=6,
                                effects={"tdo": 0.05, "tha": 0.05}, source_id=p.ent_id,
                            )
                # v6.3: In-distribution Shadowblade exposure in both 1v1 & 2v2 mid brawls (when Classic Ninja is present)
                for team_id in (0, 1):
                    ninjas = [
                        p for p in self.players
                        if p.team == team_id and p.role_name == "Classic Ninja"
                        and (not self.is_1v1_episode or p.slot_in_team == 0)
                    ]
                    if ninjas and self.rng.random() < 0.30:
                        opps = [
                            p for p in self.players
                            if p.team != team_id and (not self.is_1v1_episode or p.slot_in_team == 0)
                        ]
                        if opps:
                            v = self.rng.choice(opps)
                            v.in_combat = True
                            v.time_since_combat = 0.0
                            v.active_auras["Shadowblade"] = TeamAura(
                                name="Shadowblade", duration_rem=self.rng.uniform(3.0, 5.8),
                                effects={"thi": -1.0}, source_id=ninjas[0].ent_id,
                            )
                            if v.role_name == "Battle Warrior" and self.rng.random() < 0.35:
                                v.active_auras["Prepared Strike"] = TeamAura(
                                    name="Prepared Strike", duration_rem=4.5, crit_charges=2,
                                    effects={}, source_id=v.ent_id,
                                )

        # In 1v1 episodes, deactivate slot 1 on both teams so obs slots [Ally0, Enemy1] are cleanly masked out!
        if self.is_1v1_episode:
            for inactive_idx in (1, self.team_size + 1):
                p = self.players[inactive_idx]
                p.is_active_in_match = False
                p.is_alive = False
                p.hp = 0.0
                p.respawn_timer = 999999.0

        self._init_npcs()
        return self.get_all_obs_and_critic()

    # --------------------------------------------------------------------------
    # DOOR PERCEPTION & OBSERVATION BUILDERS
    # --------------------------------------------------------------------------
    def _door_rel_vec(self, me: TeamEntity, door: DoorTrigger, avoid_center_door: bool = True) -> Tuple[float, float]:
        if door.y_min >= 450.0:
            door_x = _clamp(me.x, door.x_min, door.x_max)
            door_y = 485.0
        else:
            # Aim at the solid-safe interior of left/right top doors (away from x=857.1 / x=127.3 isSolid corners)
            if door.x_max >= 860.0 and door.y_max <= 310.0:
                door_x = 795.0
            elif door.x_min <= 120.0 and door.y_max <= 310.0:
                door_x = 185.0
            else:
                door_x = 0.5 * (door.x_min + door.x_max)
            door_y = 0.5 * (door.y_min + door.y_max)
            if avoid_center_door:
                if door.target_cell not in ("Captain0", "Captain1", "Crossupper"):
                    obs_band = None
                    if me.cell in ("Morale0C", "Morale1C"):
                        obs_band = (325.0, 650.0)
                    elif me.cell == "Crosslower":
                        obs_band = (355.0, 620.0)
                    if obs_band is not None:
                        ox_min, ox_max = obs_band
                        if ox_min <= me.x <= ox_max and me.y < 335.0:
                            # Tepat di bawah pintu tengah (mis. baru spawn dari Crossupper di y=308): tarik miring-turun menjauh dulu
                            door_x = _clamp(me.x + (140.0 if door_x > me.x else -140.0), FLOOR_X_MIN, FLOOR_X_MAX)
                            door_y = 395.0
                        elif (me.x > ox_min and door_x < ox_min) or (me.x < ox_max and door_x > ox_max):
                            door_y = 390.0
                    # Smooth interior-diagonal approach: only hold y>=355 when overshot past outer wall corner
                    # (eliminates the brittle |dx|<=110 horizontal ping-pong cliff; seg_hits_solid guards isSolid!)
                    if (door_x >= 750.0 and me.x > 835.0) or (door_x <= 220.0 and me.x < 145.0):
                        door_y = max(door_y, 355.0)
                if door_y < 330.0 and seg_hits_solid(me.cell, me.x, me.y, door_x, door_y):
                    door_y = 360.0
        dx = _clamp((door_x - me.x) / FLOOR_WIDTH, -1.0, 1.0)
        dy = _clamp((door_y - me.y) / FLOOR_HEIGHT, -1.0, 1.0)
        return dx, dy

    def _best_door_to_goal(self, me: TeamEntity, goal_cell: str) -> Optional[DoorTrigger]:
        if me.cell == goal_cell:
            return None
        best_door = None
        best_hops = 999
        for d in ROOM_DOORS.get(me.cell, []):
            if d.target_cell == "Enter0" and me.team != 0:
                continue
            if d.target_cell == "Enter1" and me.team != 1:
                continue
            hops = CELL_GRAPH_DIST.get((d.target_cell, goal_cell), 99)
            if hops < best_hops:
                best_hops = hops
                best_door = d
        return best_door

    def _nearest_door_vec(self, me: TeamEntity) -> Tuple[float, float]:
        if self.arena_colosseum and not self.colosseum_doors:
            return 0.0, 0.0
        doors = [
            d for d in ROOM_DOORS.get(me.cell, [])
            if not (d.target_cell == "Enter0" and me.team != 0)
            and not (d.target_cell == "Enter1" and me.team != 1)
        ]
        if not doors:
            return 0.0, 0.0
        best_vec = (0.0, 0.0)
        best_dist = float("inf")
        for d in doors:
            vx, vy = self._door_rel_vec(me, d, avoid_center_door=False)
            dist = math.hypot(vx, vy)
            if dist < best_dist:
                best_dist = dist
                best_vec = (vx, vy)
        return best_vec

    def _nearest_alive_enemy(self, me: TeamEntity) -> Optional[TeamEntity]:
        enemies = [p for p in self.players if p.team != me.team and p.is_active_in_match and p.is_alive]
        if not enemies:
            return None
        return min(
            enemies,
            key=lambda e: (
                CELL_GRAPH_DIST.get((me.cell, e.cell), 9),
                math.hypot(e.x - me.x, e.y - me.y) if e.cell == me.cell else 9999.0,
            ),
        )

    def _active_alive_ally(self, me: TeamEntity) -> Optional[TeamEntity]:
        allies = [
            p for p in self.players
            if p.team == me.team and p.ent_id != me.ent_id and p.is_active_in_match and p.is_alive
        ]
        return allies[0] if allies else None

    def _extract_self_features(self, me: TeamEntity) -> List[float]:
        cell_idx = float(SCREEN_INDICES.get(me.cell, 0)) / 15.0
        norm_x = min(1.0, max(0.0, (me.x - FLOOR_X_MIN) / FLOOR_WIDTH))
        norm_y = min(1.0, max(0.0, (me.y - FLOOR_Y_MIN) / FLOOR_HEIGHT))

        mid_door = self._best_door_to_goal(me, "Crosslower")
        mid_dx, mid_dy = self._door_rel_vec(me, mid_door) if mid_door else (0.0, 0.0)

        focus_opp = self._nearest_alive_enemy(me)
        opp_goal = focus_opp.cell if focus_opp is not None else "Crosslower"
        opp_door = self._best_door_to_goal(me, opp_goal)
        opp_dx, opp_dy = self._door_rel_vec(me, opp_door) if opp_door else (0.0, 0.0)

        near_dx, near_dy = self._nearest_door_vec(me)
        hops_mid = min(1.0, CELL_GRAPH_DIST.get((me.cell, "Crosslower"), 5) / 5.0)
        hops_opp = min(1.0, CELL_GRAPH_DIST.get((me.cell, opp_goal), 5) / 5.0)

        s_ready = []
        s_cd_frac = []
        cd_mult = 1.0 - me.cdr
        for idx in (2, 3, 4, 5):
            sk = me.profile.skills.get(idx)
            cost = (sk.mana_cost * me.mana_cost_mult) if sk else 999.0
            ok = (sk is not None) and (me.cooldowns[idx] <= 0.0) and (me.gcd_rem <= 0.0) and (me.mp >= cost)
            s_ready.append(1.0 if ok else 0.0)
            eff_cd = max(0.5, sk.cooldown * cd_mult) if sk else 1.0
            s_cd_frac.append(min(1.0, max(0.0, me.cooldowns[idx] / eff_cd)))

        # 4 specific self buff flags (Prepared Strike, On Guard, Thin Air, Drums/HoT)
        has_ps = 1.0 if "Prepared Strike" in me.active_auras else 0.0
        has_og = 1.0 if "On Guard" in me.active_auras else 0.0
        has_ta = 1.0 if "Thin Air" in me.active_auras else 0.0
        has_drums_hot = 1.0 if (
            "Drums of War" in me.active_auras
            or "Healing Reel" in me.active_auras
            or "Radiance" in me.active_auras
        ) else 0.0

        # Ally regroup sensors (0 in 1v1 or when already in same room as ally)
        ally = self._active_alive_ally(me)
        if ally is not None and ally.cell != me.cell:
            ally_door = self._best_door_to_goal(me, ally.cell)
            ally_dx, ally_dy = self._door_rel_vec(me, ally_door) if ally_door else (0.0, 0.0)
            ally_hops = min(1.0, CELL_GRAPH_DIST.get((me.cell, ally.cell), 5) / 5.0)
        else:
            ally_dx, ally_dy, ally_hops = 0.0, 0.0, 0.0

        class_oh = [1.0 if i == me.profile.class_id else 0.0 for i in range(NUM_CLASSES)]

        # v5.2 Higher-Order Strategic Self Sensors [43..49]
        # Compute alive_diff first, then gate sz_door by can_enter_sz * urgency so normal forward navigation has ZERO interference!
        ally_respawn_frac = 0.0
        enemy_respawn_frac = 0.0
        my_alive_cnt = 0
        opp_alive_cnt = 0
        for p in self.players:
            if not p.is_active_in_match:
                continue
            if p.team == me.team:
                if p.is_alive:
                    my_alive_cnt += 1
                elif p.ent_id != me.ent_id:
                    ally_respawn_frac = max(ally_respawn_frac, _clamp(p.respawn_timer / self.RESPAWN_DELAY, 0.0, 1.0))
            else:
                if p.is_alive:
                    opp_alive_cnt += 1
                else:
                    enemy_respawn_frac = max(enemy_respawn_frac, _clamp(p.respawn_timer / self.RESPAWN_DELAY, 0.0, 1.0))
        alive_diff = _clamp((my_alive_cnt - opp_alive_cnt) / 2.0, -1.0, 1.0)

        my_sz = "Enter0" if me.team == 0 else "Enter1"
        my_side = "0" if me.team == 0 else "1"
        on_own_retreat_lane = me.cell in (f"Morale{my_side}A", f"Morale{my_side}B", f"Morale{my_side}C")
        on_deep_retreat_lane = me.cell in (f"Morale{my_side}B", f"Morale{my_side}C")
        hp_frac_self = me.hp / max(1.0, me.max_hp)
        if me.can_enter_sz and me.cell != my_sz:
            sz_gate = max(
                _clamp((0.65 - hp_frac_self) / 0.40, 0.0, 1.0),
                0.85 if alive_diff < 0.0 else 0.0,
            )
            # v6.3 Hysteresis (1:1 TS): keep sz_gate alive on own retreat lane (Morale*A/B/C) even when OOC regen
            # lifts HP from 45% -> 68% mid-retreat, preventing halfway drop-offs before entering Enter0/1!
            if on_own_retreat_lane and hp_frac_self < 0.80:
                sz_gate = max(sz_gate, _clamp((0.82 - hp_frac_self) / 0.35, 0.0, 1.0))
                if on_deep_retreat_lane and hp_frac_self < 0.78:
                    sz_gate = max(sz_gate, 0.75)
            if sz_gate > 0.0:
                sz_door = self._best_door_to_goal(me, my_sz)
                raw_sz_dx, raw_sz_dy = self._door_rel_vec(me, sz_door) if sz_door else (0.0, 0.0)
                avg_dx = 0.5 * (mid_dx + opp_dx)
                avg_dy = 0.5 * (mid_dy + opp_dy)
                sz_dx = _clamp((raw_sz_dx - avg_dx) * sz_gate, -1.0, 1.0)
                sz_dy = _clamp((raw_sz_dy - avg_dy) * sz_gate, -1.0, 1.0)
                sz_hops = min(1.0, CELL_GRAPH_DIST.get((me.cell, my_sz), 5) / 5.0)
            else:
                sz_dx, sz_dy, sz_hops = 0.0, 0.0, 0.0
        else:
            sz_dx, sz_dy, sz_hops = 0.0, 0.0, 0.0

        # v6 Pile-Up Focus Pressure Sensors [50..51] (1:1 live observable from AQW %ct% packets!)
        recent_atks = {cid for ts, cid, _ in me.incoming_hits if self.match_time - ts <= 2.0}
        recent_dmg_15 = sum(dmg for ts, _, dmg in me.incoming_hits if self.match_time - ts <= 1.5)
        pileup_attackers_norm = _clamp(len(recent_atks) / 2.0, 0.0, 1.0)
        recent_dmg_taken_frac = _clamp(recent_dmg_15 / max(1.0, 0.35 * me.max_hp), 0.0, 1.0)

        # v6.3 Full Self Combat-Status Sensors [52..56] (1:1 live observable from AQW %stu% + %ct% auras!)
        self_hit_chance = _clamp(0.90 + me.hit_rate, 0.0, 1.0)
        sb_aura = me.active_auras.get("Shadowblade")
        self_shadowblade_rem = (
            _clamp(sb_aura.duration_rem / 6.0, 0.0, 1.0)
            if (sb_aura is not None and sb_aura.duration_rem > 0.0)
            else 0.0
        )
        self_dodge_rate = _clamp(me.dodge_rate, 0.0, 0.86)
        self_has_dot = 1.0 if any(a.duration_rem > 0.0 and a.dot_per_2s > 0.0 for a in me.active_auras.values()) else 0.0
        self_haste_norm = _clamp(me.cdr / 0.50, 0.0, 1.0)

        return [
            me.hp / me.max_hp,
            me.mp / me.max_mp,
            me.sp / me.max_sp,
            1.0 if me.sp >= SP_SPRINT_COST else 0.0,
            1.0 if me.in_combat else 0.0,
            0.0 if me.in_combat else min(1.0, me.time_since_combat / 10.0),
            cell_idx,
            norm_x,
            norm_y,
            1.0 if me.is_alive else 0.0,
            s_ready[0], s_ready[1], s_ready[2], s_ready[3],
            min(1.0, me.incoming_dmg_mult / 2.0),
            min(1.0, me.outgoing_dmg_mult / 2.0),
            1.0 if me.is_stunned else 0.0,
            mid_dx, mid_dy,
            opp_dx, opp_dy,
            near_dx, near_dy,
            hops_mid, hops_opp,
            min(1.0, me.shield_hp / max(1.0, me.max_hp)),
            s_cd_frac[0], s_cd_frac[1], s_cd_frac[2], s_cd_frac[3],
            has_ps, has_og, has_ta, has_drums_hot,
            ally_dx, ally_dy, ally_hops,
            *class_oh,
            1.0 if me.can_enter_sz else 0.0,
            sz_dx, sz_dy,
            sz_hops,
            ally_respawn_frac,
            enemy_respawn_frac,
            alive_diff,
            pileup_attackers_norm,
            recent_dmg_taken_frac,
            self_hit_chance,
            self_shadowblade_rem,
            self_dodge_rate,
            self_has_dot,
            self_haste_norm,
        ]

    def _extract_entity_features(self, me: TeamEntity, other: TeamEntity) -> List[float]:
        if not other.is_active_in_match:
            out = [0.0] * ENT_OBS_DIM
            out[10] = 0.5
            out[12] = 0.5
            return out

        is_ally = 1.0 if other.team == me.team else 0.0
        same_cell = 1.0 if (me.cell == other.cell and other.is_alive) else 0.0
        other_cell_idx = float(SCREEN_INDICES.get(other.cell, 0)) / 15.0
        hops_norm = min(1.0, CELL_GRAPH_DIST.get((me.cell, other.cell), 5) / 5.0)

        if same_cell:
            dx_e = other.x - me.x
            dy_e = other.y - me.y
            rel_x = _clamp(dx_e / FLOOR_WIDTH, -1.0, 1.0)
            rel_y = _clamp(dy_e / FLOOR_HEIGHT, -1.0, 1.0)
            melee_dx = _clamp(dx_e / MELEE_RANGE_X, -1.0, 1.0)
            melee_dy = _clamp(dy_e / MELEE_RANGE_Y, -1.0, 1.0)
            in_melee = 1.0 if (abs(dx_e) <= MELEE_RANGE_X and abs(dy_e) <= MELEE_RANGE_Y) else 0.0
            in_ranged = 1.0 if (abs(dx_e) <= RANGED_RANGE_X and abs(dy_e) <= RANGED_RANGE_Y) else 0.0
            ent_vx = _clamp(other.vx / VEL_NORM_PX_S, -1.0, 1.0)
            ent_vy = _clamp(other.vy / VEL_NORM_PX_S, -1.0, 1.0)
            is_sprinting = 1.0 if math.hypot(other.vx, other.vy) > 220.0 else 0.0
            ent_door_dx = ent_door_dy = 0.0
        else:
            rel_x = rel_y = melee_dx = melee_dy = 0.0
            in_melee = in_ranged = 0.0
            ent_vx = ent_vy = 0.0
            is_sprinting = 0.0
            if other.is_alive and not (self.arena_colosseum and not self.colosseum_doors):
                ent_door = self._best_door_to_goal(me, other.cell)
                ent_door_dx, ent_door_dy = self._door_rel_vec(me, ent_door) if ent_door else (0.0, 0.0)
            else:
                ent_door_dx = ent_door_dy = 0.0

        role_support_flag = 1.0 if other.profile.is_support else (0.5 if other.profile.is_tank else 0.0)
        ent_class_oh = [1.0 if i == other.profile.class_id else 0.0 for i in range(NUM_CLASSES)]
        ent_on_guard = 1.0 if "On Guard" in other.active_auras else 0.0
        ent_shadowblade = 1.0 if "Shadowblade" in other.active_auras else 0.0
        ent_thin_air = 1.0 if "Thin Air" in other.active_auras else 0.0
        hp_frac = other.hp / other.max_hp
        execute_urgency = _clamp((0.40 - hp_frac) / 0.40, 0.0, 1.0) if other.is_alive else 0.0

        return [
            1.0,  # is_valid
            1.0 if other.is_alive else 0.0,
            is_ally,
            same_cell,
            other_cell_idx,
            rel_x,
            rel_y,
            in_melee,
            hp_frac,
            other.mp / other.max_mp,
            min(1.0, other.incoming_dmg_mult / 2.0),
            1.0 if other.is_stunned else 0.0,
            min(1.0, other.outgoing_dmg_mult / 2.0),
            melee_dx,
            melee_dy,
            min(1.0, other.shield_hp / max(1.0, other.max_hp)),
            in_ranged,
            1.0 if other.has_buff_or_hot() else 0.0,
            1.0 if other.has_debuff() else 0.0,
            hops_norm,
            role_support_flag,
            ent_vx,
            ent_vy,
            *ent_class_oh,
            ent_on_guard,
            ent_shadowblade,
            ent_thin_air,
            other.dodge_rate,
            other.sp / max(1.0, other.max_sp),
            is_sprinting,
            execute_urgency,
            ent_door_dx,
            ent_door_dy,
        ]

    def get_obs(self, me: TeamEntity) -> np.ndarray:
        feats = self._extract_self_features(me)
        for slot_ent in self.get_slots_for(me):
            feats.extend(self._extract_entity_features(me, slot_ent))
        arr = np.asarray(feats, dtype=np.float32)
        np.clip(arr, -1.0, 1.0, out=arr)
        return arr

    def get_critic_obs(self, me: TeamEntity, precomputed_actor_obs: Optional[np.ndarray] = None) -> np.ndarray:
        actor_obs = precomputed_actor_obs if precomputed_actor_obs is not None else self.get_obs(me)
        priv: List[float] = []
        slots = self.get_slots_for(me)
        for s in slots:
            priv.extend([
                min(1.0, s.cooldowns[2] / 20.0),
                min(1.0, s.cooldowns[3] / 20.0),
                min(1.0, s.cooldowns[4] / 20.0),
                min(1.0, s.cooldowns[5] / 20.0),
                s.sp / max(1.0, s.max_sp),
            ])
        my_k = self.team_kills[me.team]
        op_k = self.team_kills[1 - me.team]
        eff_ts = 1 if self.is_1v1_episode else self.team_size
        allies_alive = sum(1 for p in self.players if p.team == me.team and p.is_active_in_match and p.is_alive) / eff_ts
        enemies_alive = sum(1 for p in self.players if p.team != me.team and p.is_active_in_match and p.is_alive) / eff_ts
        allies_here = sum(1 for p in self.players if p.team == me.team and p.is_active_in_match and p.is_alive and p.cell == me.cell) / eff_ts
        enemies_here = sum(1 for p in self.players if p.team != me.team and p.is_active_in_match and p.is_alive and p.cell == me.cell) / eff_ts
        team_hp_my = sum(p.hp / p.max_hp for p in self.players if p.team == me.team and p.is_active_in_match and p.is_alive) / eff_ts
        team_hp_op = sum(p.hp / p.max_hp for p in self.players if p.team != me.team and p.is_active_in_match and p.is_alive) / eff_ts
        tk_f = max(1.0, float(self.target_kills))
        opp_can_sz = 1.0 if any(
            p.team != me.team and p.is_active_in_match and p.is_alive and p.can_enter_sz
            for p in self.players
        ) else 0.0
        priv.extend([
            _clamp((my_k - op_k) / tk_f, -1.0, 1.0),
            my_k / tk_f,
            op_k / tk_f,
            self.match_time / max(1.0, self.max_match_time),
            allies_alive,
            enemies_alive,
            allies_here,
            enemies_here,
            team_hp_my,
            team_hp_op,
            1.0 if self.round_active else 0.0,
            1.0 if me.sz_reset_pending else 0.0,
            opp_can_sz,
        ])
        out = np.empty(self.critic_obs_dim, dtype=np.float32)
        out[:self.actor_obs_dim] = actor_obs
        priv_arr = np.asarray(priv, dtype=np.float32)
        np.clip(priv_arr, -1.0, 1.0, out=priv_arr)
        out[self.actor_obs_dim:] = priv_arr
        return out

    def get_all_obs(self) -> List[np.ndarray]:
        return [self.get_obs(p) for p in self.players]

    def get_all_critic_obs(self) -> List[np.ndarray]:
        return [self.get_critic_obs(p) for p in self.players]

    def get_all_obs_and_critic(
        self,
        need_obs_indices: Optional[Sequence[int]] = None,
        need_critic_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Fast single-pass builder: reuses actor_obs inside critic_obs & skips unused scripted agents."""
        obs_set = set(need_obs_indices) if need_obs_indices is not None else None
        crit_set = set(need_critic_indices) if need_critic_indices is not None else None
        obs_list: List[np.ndarray] = []
        cobs_list: List[np.ndarray] = []
        zero_a = None
        zero_c = None
        for i, p in enumerate(self.players):
            need_o = (obs_set is None) or (i in obs_set)
            need_c = (crit_set is None) or (i in crit_set)
            if need_o or need_c:
                ao = self.get_obs(p)
            else:
                if zero_a is None:
                    zero_a = np.zeros(self.actor_obs_dim, dtype=np.float32)
                ao = zero_a
            obs_list.append(ao)
            if need_c:
                cobs_list.append(self.get_critic_obs(p, precomputed_actor_obs=ao))
            else:
                if zero_c is None:
                    zero_c = np.zeros(self.critic_obs_dim, dtype=np.float32)
                cobs_list.append(zero_c)
        return obs_list, cobs_list

    # --------------------------------------------------------------------------
    # LEGAL ACTION & TARGET MASKS (100% STRICT AQW RULES)
    # --------------------------------------------------------------------------
    def compute_masks(self, me: TeamEntity) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
          c_mask: [5] bool (NONE, S1..S4)
          t_mask: [5, 1 + N_SLOTS] bool (legal target indices per combat_act)
          m_mask: [3] bool (STAND, WALK, SPRINT)
        """
        n_tgt = 1 + self.n_slots
        c_mask = np.zeros(5, dtype=bool)
        t_mask = np.zeros((5, n_tgt), dtype=bool)
        m_mask = np.zeros(3, dtype=bool)

        c_mask[0] = True
        m_mask[0] = True

        if not me.is_active_in_match or not me.is_alive or me.is_stunned or me.is_resting:
            t_mask[0, 0] = True
            return c_mask, t_mask, m_mask

        m_mask[1] = True
        if me.sp >= SP_SPRINT_COST:
            m_mask[2] = True

        targets = self.get_target_list(me)
        # Unmask t_mask[0] (NONE / Auto-Attack ticks) for all alive enemies in AA range!
        # Gives target_head 15x more gradient & direct RL control over Auto-Attack targeting!
        aa_skill = me.profile.skills.get(1)
        if aa_skill is not None:
            for ti, ent in enumerate(targets):
                if (
                    ent.team != me.team
                    and ent.is_active_in_match
                    and ent.is_alive
                    and me.target_reacq_lock.get(ent.ent_id, 0.0) <= 0.0
                    and skill_in_range(me, ent, aa_skill)
                ):
                    t_mask[0, ti] = True
        if not t_mask[0].any():
            t_mask[0, 0] = True

        if me.gcd_rem > 0.0:
            return c_mask, t_mask, m_mask

        # Note: Taunt (Focus) has ZERO effect in AQW PvP — players freely choose any enemy in range.
        for act_i in range(1, 5):
            skill = me.profile.skills.get(act_i + 1)
            if skill is None:
                continue
            cost = skill.mana_cost * me.mana_cost_mult
            if me.cooldowns[act_i + 1] > 0.0 or me.mp < cost:
                continue

            if skill.tgt == "s":
                t_mask[act_i, 0] = True
                c_mask[act_i] = True
            elif skill.tgt == "f":
                for ti, ent in enumerate(targets):
                    if ent.team == me.team and ent.is_active_in_match and ent.is_alive and skill_in_range(me, ent, skill):
                        t_mask[act_i, ti] = True
                if t_mask[act_i].any():
                    c_mask[act_i] = True
            else:
                for ti, ent in enumerate(targets):
                    if (
                        ent.team != me.team
                        and ent.is_active_in_match
                        and ent.is_alive
                        and me.target_reacq_lock.get(ent.ent_id, 0.0) <= 0.0
                        and skill_in_range(me, ent, skill)
                    ):
                        t_mask[act_i, ti] = True
                if t_mask[act_i].any():
                    c_mask[act_i] = True

        # Ensure every row in t_mask has at least one True so PyTorch Categorical never sees all -inf
        for r in range(5):
            if not t_mask[r].any():
                t_mask[r, 0] = True
        return c_mask, t_mask, m_mask

    # --------------------------------------------------------------------------
    # STEP EXECUTION
    # --------------------------------------------------------------------------
    def step(
        self,
        actions: Sequence[RawTeamAction],
        need_obs_indices: Optional[Sequence[int]] = None,
        need_critic_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], bool, dict]:
        assert len(actions) == self.n_agents
        acts = [parse_team_action(a) for a in actions]

        self.match_time += self.DT
        self.regen_timer += self.DT
        is_regen_tick = self.regen_timer >= self.REGEN_INTERVAL
        if is_regen_tick:
            self.regen_timer = 0.0

        doors_active = not (self.arena_colosseum and not self.colosseum_doors)
        prev_state = []
        for p in self.players:
            if doors_active and p.is_active_in_match and p.is_alive:
                ne = self._nearest_alive_enemy(p)
                p_goal = ne.cell if ne is not None else "Crosslower"
                p_hops = CELL_GRAPH_DIST.get((p.cell, p_goal), 9)
                p_door = self._best_door_to_goal(p, p_goal) if p.cell != p_goal else None
                if p_door is not None:
                    ddx, ddy = self._door_rel_vec(p, p_door)
                    p_door_dist = math.hypot(ddx * FLOOR_WIDTH, ddy * FLOOR_HEIGHT)
                else:
                    p_door_dist = 0.0
                ally = self._active_alive_ally(p)
                ally_goal = ally.cell if ally is not None else p.cell
                ally_hops = CELL_GRAPH_DIST.get((p.cell, ally_goal), 0) if ally is not None else 0
                ally_door = self._best_door_to_goal(p, ally_goal) if (ally is not None and p.cell != ally_goal) else None
                if ally_door is not None:
                    adx, ady = self._door_rel_vec(p, ally_door)
                    ally_door_dist = math.hypot(adx * FLOOR_WIDTH, ady * FLOOR_HEIGHT)
                else:
                    ally_door_dist = 0.0
                my_sz = "Enter0" if p.team == 0 else "Enter1"
                sz_hops = CELL_GRAPH_DIST.get((p.cell, my_sz), 0)
                sz_door = self._best_door_to_goal(p, my_sz) if p.cell != my_sz else None
                if sz_door is not None:
                    sdx, sdy = self._door_rel_vec(p, sz_door)
                    sz_door_dist = math.hypot(sdx * FLOOR_WIDTH, sdy * FLOOR_HEIGHT)
                else:
                    sz_door_dist = 0.0
            else:
                p_goal = p.cell
                p_hops = 0
                p_door_dist = 0.0
                ally_goal = p.cell
                ally_hops = 0
                ally_door_dist = 0.0
                sz_hops = 0
                sz_door_dist = 0.0
            prev_state.append({
                "hp": p.hp, "cell": p.cell, "x": p.x, "y": p.y, "alive": p.is_alive,
                "opp_goal": p_goal, "opp_hops": p_hops, "door_dist": p_door_dist,
                "ally_goal": ally_goal, "ally_hops": ally_hops, "ally_door_dist": ally_door_dist,
                "sz_hops": sz_hops, "sz_door_dist": sz_door_dist,
            })

        # 1. Tick Status, Respawns, Shields, HoTs & DoTs
        for p in self.players:
            p.clear_step_stats()
            self._tick_entity_status(p, is_regen_tick)
        if not self.arena_colosseum:
            for npc in self.npcs.values():
                self._tick_entity_status(npc, is_regen_tick)

        # 2. Movement Phase (exact SWF Plate_28 + isSolid physics) + EMA Velocity update
        for i, (p, act) in enumerate(zip(self.players, acts)):
            self._process_movement(p, act)
            if p.is_active_in_match and p.is_alive and p.cell == prev_state[i]["cell"]:
                inst_vx = _clamp((p.x - prev_state[i]["x"]) / self.DT, -650.0, 650.0)
                inst_vy = _clamp((p.y - prev_state[i]["y"]) / self.DT, -650.0, 650.0)
                p.vx = 0.5 * p.vx + 0.5 * inst_vx
                p.vy = 0.5 * p.vy + 0.5 * inst_vy
            else:
                p.vx = 0.0
                p.vy = 0.0

        # 3. Combat Phase (shuffled execution order per step to prevent slot-0 tie bias)
        order = list(range(self.n_agents))
        self.rng.shuffle(order)
        for i in order:
            p = self.players[i]
            if not p.is_active_in_match:
                continue
            act = acts[i]
            self._process_auto_attack(p, act.target_act)
            self._process_manual_skill(p, act.combat_act, act.target_act)

        # 4. Bludrut NPC Aggro Attacks
        self._process_npcs()

        # 5. Lethal Events, Scoring & Official Non-OP Round Lifecycle
        team_deaths_step = [0, 0]
        killer_ids: List[str] = []
        any_combat_dmg = False
        for i, p in enumerate(self.players):
            if not p.is_active_in_match:
                continue
            if p.step_dmg_dealt > 0.0 or p.step_dmg_taken > 0.0:
                any_combat_dmg = True
            if prev_state[i]["alive"] and not p.is_alive:
                self.team_deaths[p.team] += 1
                team_deaths_step[p.team] += 1
                # Official Non-OP rule: ANY death ends the round -> ALL surviving players on BOTH teams may legally return to Safezone!
                self.round_active = False
                self.round_stall_timer = 0.0
                for q in self.players:
                    if q.is_active_in_match and q.is_alive:
                        q.can_enter_sz = True
                        q_sz = "Enter0" if q.team == 0 else "Enter1"
                        ally_dead_q = (not self.is_1v1_episode) and any(
                            a.team == q.team and a.ent_id != q.ent_id and a.is_active_in_match and not a.is_alive
                            for a in self.players
                        )
                        if q.cell != q_sz and (q.hp < 0.65 * q.max_hp or (ally_dead_q and q.hp < 0.85 * q.max_hp)):
                            q.sz_reset_pending = True
                if p.last_damaged_by_team == (1 - p.team):
                    self.team_kills[1 - p.team] += 1
                    if p.last_damaged_by_id:
                        killer_ids.append(p.last_damaged_by_id)
                p.last_damaged_by_team = None
                p.last_damaged_by_id = ""

        # New round starts when all active players are alive again and either combat resumes OR everyone is healthy & not resting!
        # Prevents round_active from staying False forever when both teams camp in separate rooms (Wave 2/3 timeout exploit!).
        active_players = [p for p in self.players if p.is_active_in_match]
        if not self.round_active and all(p.is_alive for p in active_players):
            all_healthy_ready = all(
                (not p.is_resting) and (p.hp >= 0.80 * p.max_hp)
                for p in active_players
            )
            if any_combat_dmg or all_healthy_ready:
                self.round_active = True
                self.round_stall_timer = 0.0
                for p in active_players:
                    if p.cell not in ("Enter0", "Enter1"):
                        p.can_enter_sz = False
                        p.sz_reset_pending = False

        if self.round_active:
            if any_combat_dmg:
                self.round_stall_timer = 0.0
            else:
                self.round_stall_timer += self.DT
        else:
            self.round_stall_timer = 0.0

        # Update Zone Mode Triggers
        for p in self.players:
            if not p.is_active_in_match:
                continue
            if not p.is_alive:
                p.touched_mid = False
                p.can_enter_sz = False
                p.sz_reset_pending = False
            else:
                if p.cell == "Crosslower":
                    p.touched_mid = True
                if any(e.is_alive and e.cell == p.cell for e in active_players if e.team != p.team):
                    p.touched_mid = True
                    if self.round_active:
                        p.can_enter_sz = False

        # 6. Team-Coordinated Markovian Rewards
        rewards: List[float] = []
        for i, p in enumerate(self.players):
            if not p.is_active_in_match:
                rewards.append(0.0)
                continue
            disp = math.hypot(p.x - prev_state[i]["x"], p.y - prev_state[i]["y"])
            r = self._compute_agent_reward(
                me=p,
                prev_cell=prev_state[i]["cell"],
                prev_opp_goal=prev_state[i]["opp_goal"],
                prev_opp_hops=prev_state[i]["opp_hops"],
                prev_door_dist=prev_state[i]["door_dist"],
                prev_ally_goal=prev_state[i]["ally_goal"],
                prev_ally_hops=prev_state[i]["ally_hops"],
                prev_ally_door_dist=prev_state[i]["ally_door_dist"],
                prev_sz_hops=prev_state[i]["sz_hops"],
                prev_sz_door_dist=prev_state[i]["sz_door_dist"],
                me_disp=disp,
                died_this_step=(prev_state[i]["alive"] and not p.is_alive),
                got_kill=(p.ent_id in killer_ids),
                team_kills_step=team_deaths_step[1 - p.team],
                team_deaths_step=team_deaths_step[p.team],
            )
            rewards.append(r)

        # 7. Termination Check
        done = False
        winner: Optional[int] = None
        if self.team_kills[0] >= self.target_kills and self.team_kills[0] > self.team_kills[1]:
            winner = 0
            done = True
        elif self.team_kills[1] >= self.target_kills and self.team_kills[1] > self.team_kills[0]:
            winner = 1
            done = True
        elif self.match_time >= self.max_match_time:
            if self.team_kills[0] > self.team_kills[1]:
                winner = 0
            elif self.team_kills[1] > self.team_kills[0]:
                winner = 1
            done = True

        if done:
            eff_ts = 1 if self.is_1v1_episode else self.team_size
            timed_out = (self.team_kills[0] < self.target_kills) and (self.team_kills[1] < self.target_kills)
            for i, p in enumerate(self.players):
                if not p.is_active_in_match:
                    continue
                if winner is None:
                    my_hp_sum = sum(q.hp / q.max_hp for q in active_players if q.team == p.team and q.is_alive)
                    op_hp_sum = sum(q.hp / q.max_hp for q in active_players if q.team != p.team and q.is_alive)
                    rewards[i] += -35.0 + ((my_hp_sum - op_hp_sum) / eff_ts) * 10.0
                elif p.team == winner:
                    rewards[i] += 50.0
                else:
                    rewards[i] -= 70.0 if timed_out else 50.0

        info = {
            "blue_kills": self.team_kills[0],
            "red_kills": self.team_kills[1],
            "blue_deaths": self.team_deaths[0],
            "red_deaths": self.team_deaths[1],
            "match_time": self.match_time,
            "winner": winner,
            "is_1v1": self.is_1v1_episode,
            "blue_classes": [p.role_name for p in self.players[:self.team_size] if p.is_active_in_match],
            "red_classes": [p.role_name for p in self.players[self.team_size:] if p.is_active_in_match],
        }
        obs_out, cobs_out = self.get_all_obs_and_critic(need_obs_indices, need_critic_indices)
        return obs_out, cobs_out, rewards, done, info

    # --------------------------------------------------------------------------
    # TICK STATUS, HoTs, DoTs & RESPAWN
    # --------------------------------------------------------------------------
    def _tick_entity_status(self, ent: TeamEntity, is_regen_tick: bool) -> None:
        if not ent.is_active_in_match:
            return
        if not ent.is_alive:
            ent.sprint_active = False
            ent.sprint_rem = 0.0
            ent.respawn_timer = max(0.0, ent.respawn_timer - self.DT)
            if ent.respawn_timer <= 1e-4:
                if self.arena_colosseum and not self.colosseum_doors:
                    sx = SPAWN_COORDS["Left"]["x"] if ent.team == 0 else SPAWN_COORDS["Right"]["x"]
                    sy = SPAWN_COORDS["Left"]["y"] if ent.team == 0 else SPAWN_COORDS["Right"]["y"]
                    ent.reset("Crosslower", sx + (ent.slot_in_team - 0.5) * 30.0, sy)
                    ent.touched_mid = True
                elif self.arena_colosseum and self.colosseum_doors:
                    # Stage 2 respawn 1 hop away (Morale0A / Morale1A) so respawners MUST cross doors to rejoin!
                    rcell = "Morale0A" if ent.team == 0 else "Morale1A"
                    ent.reset(rcell, 488.0 + (ent.slot_in_team - 0.5) * 40.0, 380.0)
                    ent.touched_mid = True
                else:
                    sz = "Enter0" if ent.team == 0 else "Enter1"
                    ent.reset(sz, SAFEZONE_SPAWN[sz]["x"] + (ent.slot_in_team - 0.5) * 35.0, SAFEZONE_SPAWN[sz]["y"])
            return

        ent.gcd_rem = max(0.0, ent.gcd_rem - self.DT)
        ent.sprint_rem = max(0.0, ent.sprint_rem - self.DT)
        if ent.sprint_rem <= 1e-4:
            ent.sprint_active = False
        for i in range(len(ent.cooldowns)):
            ent.cooldowns[i] = max(0.0, ent.cooldowns[i] - self.DT)

        if ent.shield_rem > 0.0:
            ent.shield_rem = max(0.0, ent.shield_rem - self.DT)
            if ent.shield_rem <= 1e-4:
                ent.shield_hp = 0.0

        # Tick Auras + 2.0s HoT / DoT periodic effects
        for aura in list(ent.active_auras.values()):
            aura.duration_rem = max(0.0, aura.duration_rem - self.DT)
            if aura.hot_per_2s > 0.0 or aura.dot_per_2s > 0.0:
                aura.tick_accum += self.DT
                if aura.tick_accum >= 2.0 - 1e-4:
                    aura.tick_accum -= 2.0
                    if aura.hot_per_2s > 0.0 and ent.is_alive and ent.hp < ent.max_hp:
                        healed = min(ent.max_hp - ent.hp, aura.hot_per_2s)
                        ent.hp += healed
                        src = self.player_by_id.get(aura.source_id)
                        if src is not None and src.ent_id != ent.ent_id:
                            src.step_ally_heal_done += healed
                        else:
                            ent.step_self_heal_done += healed
                    if aura.dot_per_2s > 0.0 and ent.is_alive:
                        dmg = aura.dot_per_2s
                        src = self.player_by_id.get(aura.source_id)
                        self._apply_damage(src, ent, dmg)

        # Objective penalty if 5s Prepared Strike expires with BOTH charges completely unused!
        ps_aura = ent.active_auras.get("Prepared Strike")
        if ps_aura is not None and ps_aura.duration_rem <= 0.0 and ps_aura.crit_charges >= 2:
            ent.step_wasted_buff_pen -= 1.50
        ent.active_auras = {k: v for k, v in ent.active_auras.items() if v.duration_rem > 0.0}

        ent.time_since_combat += self.DT
        ent.in_combat = ent.time_since_combat < 10.0

        # v6.1 Tick human target-reacquisition locks, sticky switch timers, pile-up window & 10s tactical disengage timer
        if ent.tactical_break_cd > 0.0:
            ent.tactical_break_cd = max(0.0, ent.tactical_break_cd - self.DT)
        if ent.sparring_sticky_rem > 0.0:
            ent.sparring_sticky_rem = max(0.0, ent.sparring_sticky_rem - self.DT)
            if ent.sparring_sticky_rem <= 1e-4:
                ent.sparring_sticky_target_id = ""
        if ent.target_reacq_lock:
            ent.target_reacq_lock = {k: v - self.DT for k, v in ent.target_reacq_lock.items() if v - self.DT > 1e-4}
        if ent.incoming_hits:
            ent.incoming_hits = [h for h in ent.incoming_hits if self.match_time - h[0] <= 2.0]
        if ent.tactical_hop_origin:
            ent.tactical_hop_timer += self.DT
            if ent.tactical_hop_timer >= 10.0:
                if ent.cell in ("Captain0", "Captain1", "Crossupper", "Resource0A", "Resource1A", "Resource0B", "Resource1B"):
                    ent.entered_deadend_cell = ent.cell
                ent.tactical_hop_origin = ""
                ent.tactical_hop_timer = 0.0

        if is_regen_tick and ent.is_player:
            if ent.in_combat:
                ent.sp = RegenerationEngine.process_in_combat_sp_regen(ent.sp, ent.max_sp)
            else:
                ent.hp, ent.sp = RegenerationEngine.process_ooc_regen(ent.hp, ent.max_hp, ent.sp, ent.max_sp)
                ent.mp = min(ent.max_mp, ent.mp + 15.0)

    # --------------------------------------------------------------------------
    # MOVEMENT PHYSICS (EXACT SWF Plate_28 + asset_23 isSolid)
    # --------------------------------------------------------------------------
    def _process_movement(self, ent: TeamEntity, act: TeamActionSpec) -> None:
        ent.used_sprint = False
        ent.attempted_move = False
        ent.hit_solid_wall = False
        ent.scraped_boundary = False
        if not ent.is_active_in_match:
            return
        sz_cell = "Enter0" if ent.team == 0 else "Enter1"

        if ent.cell == sz_cell and ent.is_alive and ent.hp < ent.max_hp:
            ent.is_resting = True
            ent.sprint_active = False
            ent.sprint_rem = 0.0
            ent.is_moving = False
            ent.move_speed = 0.0
            ent.dest_x, ent.dest_y = ent.x, ent.y
            ent.hp = min(ent.max_hp, ent.hp + 0.15 * ent.max_hp * self.DT)
            ent.mp = min(ent.max_mp, ent.mp + 15.0 * self.DT)
            ent.sp = min(ent.max_sp, ent.sp + 25.0 * self.DT)
            if ent.hp >= ent.max_hp - 1e-3:
                ent.hp = ent.max_hp
                ent.is_resting = False
                if ent.sz_reset_pending and ent.can_enter_sz:
                    ent.step_sz_reset_bonus += 8.0
                    ent.sz_reset_pending = False
            return
        ent.is_resting = False

        if not ent.is_alive:
            ent.sprint_active = False
            ent.sprint_rem = 0.0
            ent.is_moving = False
            ent.move_speed = 0.0
            return

        if not ent.is_stunned:
            if act.move_type == 0:
                ent.sprint_active = False
                ent.sprint_rem = 0.0
                ent.is_moving = False
                ent.move_speed = 0.0
                ent.dest_x, ent.dest_y = ent.x, ent.y
                return
            ent.attempted_move = True
            # Deteksi wall-scraping objektif: sudah nempel batas lantai tapi vektor tetap mendorong menembus tembok
            act_norm = math.hypot(act.target_dx, act.target_dy)
            if act_norm > 1e-4:
                ux = act.target_dx / act_norm
                uy = act.target_dy / act_norm
                if (
                    (ent.y <= FLOOR_Y_MIN + 4.0 and uy < -0.15)
                    or (ent.y >= FLOOR_Y_MAX - 4.0 and uy > 0.15)
                    or (ent.x <= FLOOR_X_MIN + 4.0 and ux < -0.15)
                    or (ent.x >= FLOOR_X_MAX - 4.0 and ux > 0.15)
                ):
                    ent.scraped_boundary = True
            target_x = _clamp(ent.x + act.target_dx * MAX_DISP_PX, FLOOR_X_MIN, FLOOR_X_MAX)
            target_y = _clamp(ent.y + act.target_dy * MAX_DISP_PX, FLOOR_Y_MIN, FLOOR_Y_MAX)
            req_dx = target_x - ent.x
            req_dy = target_y - ent.y
            req_dist = math.hypot(req_dx, req_dy)

            # v6.3 1:1 AQW Flash Committed-Dash Sprint Physics (mirrors live main_2v2.ts / main_1v1.ts!):
            # 1x Sprint (50 SP) commits a speed=24 dash to (dest_x, dest_y). While moving roughly same direction
            # (cos_sim > 0.35), avatar rides the dash all the way to dest WITHOUT paying SP again or extending dest;
            # upon arriving at dest, hitting a wall/door, STAND, or turning sharply (cos_sim <= 0.35), sprint ENDS!
            riding_sprint = False
            if ent.sprint_active and ent.is_moving and ent.sprint_rem > 0.0:
                rem_dx = ent.dest_x - ent.x
                rem_dy = ent.dest_y - ent.y
                rem_dist = math.hypot(rem_dx, rem_dy)
                if rem_dist > 1e-4:
                    cos_sim = (
                        (req_dx * rem_dx + req_dy * rem_dy) / (req_dist * rem_dist)
                        if req_dist > 1e-4
                        else 1.0
                    )
                    if cos_sim > 0.35:
                        riding_sprint = True
                        ent.move_speed = BASE_SPEED_PX * SPRINT_MULT
                        ent.used_sprint = True
                    else:
                        ent.sprint_active = False
                        ent.sprint_rem = 0.0
                else:
                    ent.sprint_active = False
                    ent.sprint_rem = 0.0

            if not riding_sprint:
                if req_dist < 1e-4:
                    ent.sprint_active = False
                    ent.sprint_rem = 0.0
                    ent.is_moving = False
                    ent.move_speed = 0.0
                    return
                speed = BASE_SPEED_PX
                if act.move_type == 2 and ent.sp >= SP_SPRINT_COST:
                    ent.sp -= SP_SPRINT_COST
                    ent.sprint_active = True
                    ent.sprint_rem = 1.2
                    speed *= SPRINT_MULT
                    ent.used_sprint = True
                    ent.step_sprint_started = True
                else:
                    ent.sprint_active = False
                    ent.sprint_rem = 0.0
                ent.dest_x, ent.dest_y = target_x, target_y
                ent.move_speed = speed
                ent.is_moving = True
        else:
            if not ent.is_moving or ent.move_speed <= 0.0:
                return

        dx = ent.dest_x - ent.x
        dy = ent.dest_y - ent.y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            ent.sprint_active = False
            ent.sprint_rem = 0.0
            ent.is_moving = False
            ent.move_speed = 0.0
            return

        step_dist = min(dist, ent.move_speed)
        next_x = ent.x + (dx / dist) * step_dist
        next_y = ent.y + (dy / dist) * step_dist

        # SWF asset_23 isSolid corner blocks
        if not point_in_solid(ent.cell, ent.x, ent.y):
            if seg_hits_solid(ent.cell, ent.x, ent.y, next_x, next_y):
                ent.hit_solid_wall = True
                ent.sprint_active = False
                ent.sprint_rem = 0.0
                ent.is_moving = False
                ent.move_speed = 0.0
                ent.dest_x, ent.dest_y = ent.x, ent.y
                return

        doors = [] if (self.arena_colosseum and not self.colosseum_doors) else ROOM_DOORS.get(ent.cell, [])
        for door in doors:
            if door.target_cell == "Enter0" and ent.team != 0:
                continue
            if door.target_cell == "Enter1" and ent.team != 1:
                continue
            if _intersects_door(ent.x, ent.y, next_x, next_y, door):
                prev_cell = ent.cell
                had_enemy_in_prev = any(
                    e.is_active_in_match and e.is_alive and e.team != ent.team and e.cell == prev_cell
                    for e in self.players
                )
                deadend_cells = ("Captain0", "Captain1", "Crossupper", "Resource0A", "Resource1A", "Resource0B", "Resource1B")
                if door.target_cell in ("Enter0", "Enter1"):
                    if not ent.can_enter_sz:
                        ent.illegal_sz_entered = True
                    ent.tactical_hop_origin = ""
                    ent.tactical_hop_timer = 0.0
                elif had_enemy_in_prev:
                    # Generalized Tactical Disengage (<10s) from active battle to ANY adjacent room (incl. Crossupper!):
                    # Exempt from instant deadend fine unless staying in a deadend room >= 10.0s!
                    ent.tactical_hop_origin = prev_cell
                    ent.tactical_hop_timer = 0.0
                    ent.recent_hop_timestamps = [t for t in ent.recent_hop_timestamps if self.match_time - t <= 8.0] + [self.match_time]
                    # Purely objective target-break credit (un-farmable 10s CD): fires ONLY when breaking a genuine
                    # 2-enemy pile-up focus while HP < 58% and ally is alive in prev_cell!
                    if (not self.is_1v1_episode) and ent.tactical_break_cd <= 0.0 and ent.hp < 0.58 * ent.max_hp:
                        recent_atks = {cid for ts, cid, _ in ent.incoming_hits if self.match_time - ts <= 2.0}
                        ally_in_prev = any(
                            a.is_active_in_match and a.is_alive and a.team == ent.team and a.ent_id != ent.ent_id and a.cell == prev_cell
                            for a in self.players
                        )
                        if len(recent_atks) >= 2 and ally_in_prev:
                            ent.step_tactical_break_bonus += 1.2
                            ent.tactical_break_cd = 10.0
                elif ent.tactical_hop_origin and door.target_cell == ent.tactical_hop_origin and ent.tactical_hop_timer < 10.0:
                    # Completed tactical hop-and-rehop within <10s! Clear hop state & suppress +1.50 r_nav farming.
                    ent.tactical_hop_origin = ""
                    ent.tactical_hop_timer = 0.0
                    ent.tactical_hop_reentered_this_step = True
                elif door.target_cell in deadend_cells and not ent.tactical_hop_origin:
                    ent.entered_deadend_cell = door.target_cell

                ent.cell = door.target_cell
                ent.x = door.spawn_x
                ent.y = door.spawn_y
                ent.dest_x, ent.dest_y = ent.x, ent.y
                ent.move_speed = 0.0
                ent.is_moving = False
                ent.sprint_active = False
                ent.sprint_rem = 0.0
                if prev_cell in ("Enter0", "Enter1") and ent.cell not in ("Enter0", "Enter1"):
                    ent.can_enter_sz = False
                    ent.sz_reset_pending = False

                # Real AQW Classic Target-Drop on cell departure + Human Sticky Switch + Re-Acquisition Delay!
                enemies_in_dest = []
                ally_left_in_prev = next(
                    (
                        a for a in self.players
                        if a.is_active_in_match and a.is_alive and a.team == ent.team and a.ent_id != ent.ent_id and a.cell == prev_cell
                    ),
                    None,
                )
                for opp in self.players:
                    if opp.is_active_in_match and opp.team != ent.team:
                        if opp.auto_target_id == ent.ent_id:
                            opp.auto_target_id = ""
                            # Realistic human target-switch: after target drops out of room, enemy clicks onto teammate & sticks ~1.6-2.6s!
                            if opp.is_alive and opp.cell == prev_cell and ally_left_in_prev is not None:
                                opp.sparring_sticky_target_id = ally_left_in_prev.ent_id
                                opp.sparring_sticky_rem = self.rng.uniform(1.6, 2.6)
                        if opp.is_alive and opp.cell == ent.cell:
                            enemies_in_dest.append(opp)
                if enemies_in_dest:
                    if ent.tactical_hop_origin and ent.cell != ent.tactical_hop_origin:
                        ent.tactical_hop_origin = ""
                        ent.tactical_hop_timer = 0.0
                    recent_hops = sum(1 for t in ent.recent_hop_timestamps if self.match_time - t <= 8.0)
                    has_ally_here = any(
                        a.is_active_in_match and a.is_alive and a.team == ent.team and a.ent_id != ent.ent_id and a.cell == ent.cell
                        for a in self.players
                    )
                    if self.is_1v1_episode:
                        base_delay = 0.10
                    elif has_ally_here:
                        # 2v2/3v3 crowded fight: clicking a newly re-hopped player takes humans 0.8-1.3s!
                        base_delay = self.rng.uniform(0.80, 1.30)
                    else:
                        base_delay = self.rng.uniform(0.55, 0.90)
                    # Diminishing return if spamming door-flicks repeatedly within 8s (humans pre-aim the pad!)
                    eff_delay = base_delay / max(1.0, float(recent_hops))
                    for opp in enemies_in_dest:
                        opp.target_reacq_lock[ent.ent_id] = max(opp.target_reacq_lock.get(ent.ent_id, 0.0), eff_delay)

                for m_id, tgt_ent in list(self.npc_aggro.items()):
                    if tgt_ent is ent:
                        self.npc_aggro[m_id] = None
                        self.npc_atk_cd[m_id] = 0.0
                return

        ent.x = _clamp(next_x, FLOOR_X_MIN, FLOOR_X_MAX)
        ent.y = _clamp(next_y, FLOOR_Y_MIN, FLOOR_Y_MAX)
        if dist <= ent.move_speed + 1e-4:
            ent.is_moving = False
            ent.move_speed = 0.0
            ent.sprint_active = False
            ent.sprint_rem = 0.0

    # --------------------------------------------------------------------------
    # MULTI-CLASS COMBAT ENGINE (ALL 6 VERIFIED NON-OP CLASSES)
    # --------------------------------------------------------------------------
    def _apply_damage(self, atk: Optional[TeamEntity], tgt: TeamEntity, raw_dmg: float) -> float:
        if not tgt.is_alive or raw_dmg <= 0.0:
            return 0.0
        dmg = raw_dmg
        # Safeguard (intSG) absorb shield absorbs before HP!
        if tgt.shield_hp > 0.0:
            absorbed = min(tgt.shield_hp, dmg)
            tgt.shield_hp -= absorbed
            dmg -= absorbed
        hp_frac_before = tgt.hp / max(1.0, tgt.max_hp)
        actual_hp_dmg = min(tgt.hp, dmg)
        tgt.hp = max(0.0, tgt.hp - dmg)
        tgt.step_dmg_taken += actual_hp_dmg
        if atk is not None and atk.is_player and atk.team != tgt.team and actual_hp_dmg > 0.0:
            tgt.incoming_hits.append((self.match_time, atk.ent_id, actual_hp_dmg))
        tgt.time_since_combat = 0.0
        tgt.in_combat = True

        # Classic Ninja Thin Air: +5% dodge & haste every time hit (cap +30% / 6 stacks)
        if "Thin Air" in tgt.active_auras:
            ta = tgt.active_auras["Thin Air"]
            if ta.stacks < ta.max_stacks:
                ta.stacks += 1

        # Battle Bard Crescendo scaling DoT: verified +33/hit (114 -> 147 -> 178 -> 211 -> 244)
        if "Crescendo" in tgt.active_auras:
            cr = tgt.active_auras["Crescendo"]
            cr.dot_per_2s = min(280.0, cr.dot_per_2s + 33.0)

        if atk is not None:
            atk.step_dmg_dealt += actual_hp_dmg
            if hp_frac_before < 0.40:
                exec_urg = _clamp((0.40 - hp_frac_before) / 0.40, 0.0, 1.0)
                atk.step_execute_dmg_bonus += actual_hp_dmg * 0.45 * exec_urg
            atk.time_since_combat = 0.0
            atk.in_combat = True
            tgt.last_damaged_by_team = atk.team
            tgt.last_damaged_by_id = atk.ent_id

        if tgt.hp <= 0.0:
            tgt.hp = 0.0
            tgt.is_alive = False
            tgt.respawn_timer = self.RESPAWN_DELAY
            if atk is not None:
                atk.can_enter_sz = True
        return actual_hp_dmg

    def _compute_base_damage(self, atk: TeamEntity, skill: TeamSkillSpec, mp_before_cast: float) -> float:
        """
        Exact Lv100 30-30 Stable Weapon formulas verified to +/-0.8 HP against live AQW server packets
        across all 6 Non-OP classes (Battle Warrior, Battle Healer, Battle Bard, Classic Ninja,
        Classic Defender, Classic Dragonlord).
          - w_base = wDPS - AP/10 (~85.0 at Lv100 stable 30-30)
          - AP2   = 2.0 * wDPS * dmg * $cao * $cpo
          - SP2   = 2.0 * (w_base + SP/10) * dmg * $cao       (Bard Autoplay)
          - SP1   = 1.0 * (w_base + SP/10) * dmg * $cao * $cmo (Bard Cantor's Lament)
          - APSP2 = 2.0 * (w_base + (AP+SP)/10) * dmg * $cao  (Ninja Shadowblade/Shadowburn)
          - HPSteal2 = 2.0 * wDPS * (0.60 + 2.10 * miss_hp) * $cao (Dragonlord Lifestealer)
          - MPd      = 2.0 * wDPS * (0.60 + 2.10 * miss_mp) * $cao (Dragonlord Cursed Blade)
          - cMPm     = 1000.0 * $cmo * $cao                        (Healer Heartbeat, flat)
        """
        w_ap = atk.profile.w_dps
        w_base = w_ap - (atk.profile.attack_power / 10.0)
        w_sp = w_base + (atk.profile.spell_power / 10.0)
        w_apsp = w_base + ((atk.profile.attack_power + atk.profile.spell_power) / 10.0)

        dsrc = skill.dsrc
        if dsrc == "AP2":
            return 2.0 * w_ap * skill.damage_mult * atk.outgoing_dmg_mult
        if dsrc == "SP2":
            return 2.0 * w_sp * skill.damage_mult * atk.all_out_mult
        if dsrc == "SP1":
            return 1.0 * w_sp * skill.damage_mult * atk.magical_out_mult
        if dsrc == "APSP2":
            return 2.0 * w_apsp * skill.damage_mult * atk.all_out_mult
        if dsrc == "HPSteal2":
            missing_frac = max(0.0, (atk.max_hp - atk.hp) / max(1.0, atk.max_hp))
            return 2.0 * w_ap * (0.60 + 2.10 * missing_frac) * atk.outgoing_dmg_mult
        if dsrc == "MPd":
            missing_mp = max(0.0, 1.0 - (mp_before_cast / max(1.0, atk.max_mp)))
            return 2.0 * w_ap * (0.60 + 2.10 * missing_mp) * atk.outgoing_dmg_mult
        if dsrc == "cMPm":
            return 1000.0 * atk.magical_out_mult
        return 2.0 * w_ap * skill.damage_mult * atk.outgoing_dmg_mult

    def _resolve_auto_target(self, atk: TeamEntity, preferred_tgt_idx: int) -> Optional[TeamEntity]:
        aa = atk.profile.skills.get(1)
        if aa is None:
            return None
        # Prefer the agent's selected hostile target if valid & in range (Taunt has no effect in PvP)
        targets = self.get_target_list(atk)
        if 0 <= preferred_tgt_idx < len(targets):
            pref = targets[preferred_tgt_idx]
            if (
                pref.team != atk.team
                and pref.is_active_in_match
                and pref.is_alive
                and atk.target_reacq_lock.get(pref.ent_id, 0.0) <= 0.0
                and skill_in_range(atk, pref, aa)
            ):
                atk.auto_target_id = pref.ent_id
                return pref
        # Otherwise stick to previous auto target or pick nearest enemy in range
        prev = self.player_by_id.get(atk.auto_target_id)
        if (
            prev
            and prev.team != atk.team
            and prev.is_active_in_match
            and prev.is_alive
            and atk.target_reacq_lock.get(prev.ent_id, 0.0) <= 0.0
            and skill_in_range(atk, prev, aa)
        ):
            return prev
        in_rng = [
            e for e in self.players
            if (
                e.team != atk.team
                and e.is_active_in_match
                and e.is_alive
                and atk.target_reacq_lock.get(e.ent_id, 0.0) <= 0.0
                and skill_in_range(atk, e, aa)
            )
        ]
        if not in_rng:
            return None
        chosen = min(in_rng, key=lambda e: math.hypot(e.x - atk.x, e.y - atk.y))
        atk.auto_target_id = chosen.ent_id
        return chosen

    def _process_auto_attack(self, atk: TeamEntity, preferred_tgt_idx: int) -> None:
        if not atk.is_alive or atk.is_stunned or atk.cooldowns[1] > 0.0:
            return
        tgt = self._resolve_auto_target(atk, preferred_tgt_idx)
        if tgt is None:
            return
        self._execute_skill(atk, tgt, skill_idx=1, is_auto=True)

    def _process_manual_skill(self, atk: TeamEntity, combat_act: int, target_act: int) -> None:
        if not atk.is_alive or atk.is_stunned or combat_act < 1 or combat_act > 4:
            return
        targets = self.get_target_list(atk)
        tgt = targets[target_act] if 0 <= target_act < len(targets) else atk
        self._execute_skill(atk, tgt, skill_idx=combat_act + 1, is_auto=False)

    def _execute_skill(self, atk: TeamEntity, primary_tgt: TeamEntity, skill_idx: int, is_auto: bool) -> None:
        skill = atk.profile.skills.get(skill_idx)
        if skill is None or atk.cooldowns[skill_idx] > 0.0:
            return
        if not is_auto and atk.gcd_rem > 0.0:
            return
        cost = skill.mana_cost * atk.mana_cost_mult
        if atk.mp < cost:
            return

        cd_mult = 1.0 - atk.cdr

        # --- SELF BUFF ("s") ---
        if skill.tgt == "s":
            atk.mp -= cost
            atk.cooldowns[skill_idx] = skill.cooldown * cd_mult
            atk.gcd_rem = max(0.75, 1.5 * cd_mult)
            # Pre-buffing in B1 (hops_opp == 1) or same-room (0) is 100% legal & unpenalized;
            # wasting short combat buffs 2+ rooms away (Enter0/B3/B2) gets an objective waste penalty!
            ne_for_buff = self._nearest_alive_enemy(atk)
            hops_opp_now = CELL_GRAPH_DIST.get((atk.cell, ne_for_buff.cell), 5) if ne_for_buff is not None else 5
            if skill.aura_name == "Prepared Strike":
                if hops_opp_now >= 2:
                    atk.step_wasted_buff_pen -= 3.00
                # 1.15x multiplier applies directly to the next 2 Auto Attacks (not flat $cpo on other skills)
                atk.active_auras["Prepared Strike"] = TeamAura(
                    name="Prepared Strike", duration_rem=5.0, crit_charges=2, effects={}, source_id=atk.ent_id
                )
            elif skill.aura_name == "Thin Air":
                if hops_opp_now >= 2:
                    atk.step_wasted_buff_pen -= 3.00
                if "Thin Air" not in atk.active_auras:
                    # Starts immediately with +5% dodge & +5% haste on cast (verified in stu), +5% per hit taken
                    atk.active_auras["Thin Air"] = TeamAura(
                        name="Thin Air", duration_rem=30.0, stacks=1, max_stacks=6,
                        effects={"tdo": 0.05, "tha": 0.05}, source_id=atk.ent_id
                    )
            return

        # --- FRIENDLY / TEAM HEAL / BUFF / SHIELD ("f") ---
        if skill.tgt == "f":
            if primary_tgt.team != atk.team or not primary_tgt.is_active_in_match or not primary_tgt.is_alive or not skill_in_range(atk, primary_tgt, skill):
                primary_tgt = atk
            atk.mp -= cost
            atk.cooldowns[skill_idx] = skill.cooldown * cd_mult
            atk.gcd_rem = max(0.75, 1.5 * cd_mult)

            # Determine friendly recipients (AoE if tgt_max > 1)
            if skill.tgt_max > 1:
                recipients = [
                    p for p in self.players
                    if p.team == atk.team and p.is_active_in_match and p.is_alive and skill_in_range(atk, p, skill)
                ][:skill.tgt_max]
            else:
                recipients = [primary_tgt]

            for rec in recipients:
                # Direct Heal (negative damage_mult)
                if skill.damage_mult < 0.0:
                    if skill.dsrc == "AoE1":
                        # Battle Healer Healing Word: verified 2320 burst in 30-30 stable packet trace
                        heal_amt = 2109.1 * atk.profile.base_cho
                    else:
                        # Defender's Oath: verified 2*wDPS*1.75 = 570.5 base, crit = 2138!
                        heal_amt = 2.0 * atk.profile.w_dps * abs(skill.damage_mult) * atk.profile.base_cho
                        if self.rng.random() < atk.crit_rate:
                            heal_amt *= atk.profile.crit_mult
                    actual_heal = min(rec.max_hp - rec.hp, heal_amt)
                    rec.hp += actual_heal
                    if rec.ent_id == atk.ent_id:
                        atk.step_self_heal_done += actual_heal
                    else:
                        atk.step_ally_heal_done += actual_heal

                # Safeguard Absorb Shield (Defender's Oath: intSG = 784 for 8s)
                if skill.shield_val > 0.0:
                    rec.shield_hp = max(rec.shield_hp, skill.shield_val)
                    rec.shield_rem = skill.aura_dur
                    ne_sh = self._nearest_alive_enemy(atk)
                    hops_sh = CELL_GRAPH_DIST.get((atk.cell, ne_sh.cell), 5) if ne_sh is not None else 5
                    if hops_sh <= 1:
                        if rec.ent_id != atk.ent_id:
                            atk.step_ally_shield_done += skill.shield_val
                        else:
                            atk.step_self_heal_done += skill.shield_val * 0.5

                # Friendly Aura (Drums of War, Healing Reel HoT, Radiance HoT, Clear Mind)
                if skill.aura_name and skill.aura_name != "Safeguard":
                    hot_scale = atk.all_out_mult if skill.aura_name == "Healing Reel" else 1.0
                    rec.active_auras[skill.aura_name] = TeamAura(
                        name=skill.aura_name,
                        duration_rem=skill.aura_dur,
                        effects=dict(skill.aura_effects),
                        hot_per_2s=skill.hot_per_2s * atk.profile.base_cho * hot_scale,
                        source_id=atk.ent_id,
                    )
            return

        # --- HOSTILE ATTACK / DEBUFF ("h") --- (Taunt has no effect in AQW PvP)
        if (
            primary_tgt.team == atk.team
            or not primary_tgt.is_active_in_match
            or not primary_tgt.is_alive
            or atk.target_reacq_lock.get(primary_tgt.ent_id, 0.0) > 0.0
            or not skill_in_range(atk, primary_tgt, skill)
        ):
            return

        # Gather AoE hostile targets (primary first, then nearest secondary enemies in range)
        hit_targets = [primary_tgt]
        if skill.tgt_max > 1:
            extras = [
                e for e in self.players
                if e.team != atk.team and e.is_active_in_match and e.is_alive and e.ent_id != primary_tgt.ent_id and skill_in_range(atk, e, skill)
            ]
            extras.sort(key=lambda e: math.hypot(e.x - atk.x, e.y - atk.y))
            hit_targets.extend(extras[: skill.tgt_max - 1])

        mp_before_cast = atk.mp
        atk.mp -= cost
        atk.cooldowns[skill_idx] = skill.cooldown * cd_mult
        if not is_auto:
            atk.gcd_rem = max(0.75, 1.5 * cd_mult)
            atk.auto_target_id = primary_tgt.ent_id

        # Non-damage debuff skills (Battle Bard Dissonance, Battle Healer Energy Flow)
        if skill.damage_mult == 0.0:
            for tgt in hit_targets:
                if skill.aura_name:
                    tgt.active_auras[skill.aura_name] = TeamAura(
                        name=skill.aura_name,
                        duration_rem=skill.aura_dur,
                        effects=dict(skill.aura_effects),
                        source_id=atk.ent_id,
                    )
                if atk.role_name == "Battle Healer" and skill.ref == "a3":
                    atk.active_auras["Energy Flow"] = TeamAura(
                        name="Energy Flow", duration_rem=12.0, source_id=atk.ent_id
                    )
                atk.time_since_combat = 0.0
                tgt.time_since_combat = 0.0
                atk.in_combat = True
                tgt.in_combat = True
            return

        # Damaging hostile skills
        for ti_idx, tgt in enumerate(hit_targets):
            prep = atk.active_auras.get("Prepared Strike")
            ps_mult = 1.0
            if is_auto and ti_idx == 0 and prep and prep.duration_rem > 0.0 and prep.crit_charges > 0:
                is_miss = False
                is_dodge = False
                is_crit = True
                ps_mult = 1.15
                prep.crit_charges -= 1
                if prep.crit_charges <= 0:
                    del atk.active_auras["Prepared Strike"]
            elif skill.force_hit:
                # Battle Healer Heartbeat: unavoidable, cannot crit (verified in stable packets)
                is_miss = False
                is_dodge = False
                is_crit = False if skill.dsrc == "cMPm" else (self.rng.random() < atk.crit_rate)
            else:
                # v6.3 Exact AQW 2-Roll Combat Engine (independent Miss check then Evasion check!):
                # Check A (Miss): depends ONLY on attacker Hit Chance (base 0.90 + $thi; Shadowblade -1.0 -> ~0% hit!)
                # Check B (Dodge): depends ONLY on defender Evasion ($tdo, clamped [0, 0.86]), independent of Hit Chance!
                total_hit = _clamp(0.90 + atk.hit_rate, 0.0, 1.0)
                is_miss = self.rng.random() >= total_hit
                is_dodge = (not is_miss) and (self.rng.random() < _clamp(tgt.dodge_rate, 0.0, 0.86))
                is_crit = (not is_miss) and (not is_dodge) and (self.rng.random() < atk.crit_rate)

            if is_miss or is_dodge:
                continue

            base_dmg = self._compute_base_damage(atk, skill, mp_before_cast)
            # Verified: $cmi magical resistance applies ONLY to pure magical typ=="m" (NOT typ=="pm" or "aa")
            in_mult = tgt.incoming_dmg_mult * (tgt.profile.base_cmi if skill.typ == "m" else 1.0)
            crit_mult = atk.profile.crit_mult if is_crit else 1.0
            # Stable 30-30 base -> apply 0-60 unstable weapon roll U(0.0, 2.0) when weapon_rng_mode == "unstable"
            if self.weapon_rng_mode == "stable" or skill.dsrc == "cMPm":
                rng_roll = 1.0
            else:
                rng_roll = self.rng.uniform(0.0, 2.0)
            raw_dmg = base_dmg * in_mult * crit_mult * ps_mult * rng_roll

            dealt = self._apply_damage(atk, tgt, raw_dmg)

            # Dragonlord Lifestealer self-heal: verified ~15% of damage dealt (+247 on 1753, +325 on 2057)
            if skill.dsrc == "HPSteal2" and dealt > 0.0 and atk.is_alive:
                lifesteal = min(atk.max_hp - atk.hp, dealt * 0.15)
                atk.hp += lifesteal
                atk.step_self_heal_done += lifesteal

            # On-hit Self Buffs (Warrior On Guard)
            if skill.aura_name == "On Guard":
                atk.active_auras["On Guard"] = TeamAura(
                    name="On Guard", duration_rem=skill.aura_dur, effects={"cai": -0.50}, source_id=atk.ent_id
                )
            # Classic Ninja Shadowburn: stun 3s if target has Shadowblade, else return +20 MP!
            elif skill.requires_aura_for_stun:
                if skill.requires_aura_for_stun in tgt.active_auras:
                    tgt.active_auras[skill.aura_name] = TeamAura(
                        name=skill.aura_name, duration_rem=skill.aura_dur, is_stun=True, source_id=atk.ent_id
                    )
                    atk.step_cc_applied += 1
                elif skill.else_return_mp > 0.0:
                    atk.mp = min(atk.max_mp, atk.mp + skill.else_return_mp)
            # Target Stun / Debuff / Scaling DoT (Focus applies debuff icon only; Taunt has no PvP effect)
            elif skill.aura_name and tgt.is_alive:
                if skill.max_stacks > 1 and skill.aura_name in tgt.active_auras:
                    existing = tgt.active_auras[skill.aura_name]
                    existing.duration_rem = skill.aura_dur
                    existing.stacks = min(skill.max_stacks, existing.stacks + 1)
                else:
                    tgt.active_auras[skill.aura_name] = TeamAura(
                        name=skill.aura_name,
                        duration_rem=skill.aura_dur,
                        is_stun=skill.aura_is_stun,
                        is_taunt=False,
                        max_stacks=skill.max_stacks,
                        effects=dict(skill.aura_effects),
                        dot_per_2s=114.0 if skill.is_dot_scaling else 0.0,
                        dot_scaling=skill.is_dot_scaling,
                        source_id=atk.ent_id,
                    )
                if skill.aura_is_stun:
                    atk.step_cc_applied += 1

            # Mana Recovery Model (100% server-verified per class)
            if ti_idx == 0:
                mp_gain = ManaRecoveryModel.calc_on_hit(
                    atk.role_name,
                    is_crit=is_crit,
                    has_energy_flow=("Energy Flow" in atk.active_auras),
                    dmg_dealt=dealt,
                    self_max_hp=atk.max_hp,
                    target_has_dissonance=("Dissonance" in tgt.active_auras),
                )
                atk.mp = min(atk.max_mp, atk.mp + mp_gain)
            tgt.mp = min(tgt.max_mp, tgt.mp + ManaRecoveryModel.calc_on_struck(tgt.role_name))

    def _process_npcs(self) -> None:
        for m_id, tgt_player in list(self.npc_aggro.items()):
            npc = self.npcs.get(m_id)
            if not npc or not tgt_player or not tgt_player.is_alive or tgt_player.cell != npc.cell:
                self.npc_aggro[m_id] = None
                self.npc_atk_cd[m_id] = 0.0
                continue
            self.npc_atk_cd[m_id] = max(0.0, self.npc_atk_cd.get(m_id, 0.0) - self.DT)
            if self.npc_atk_cd[m_id] <= 1e-4:
                self.npc_atk_cd[m_id] = 2.0
                npc_dmg = self.rng.uniform(1000.0, 1250.0) * tgt_player.incoming_dmg_mult
                self._apply_damage(None, tgt_player, npc_dmg)
                if not tgt_player.is_alive:
                    self.npc_aggro[m_id] = None
                    self.npc_atk_cd[m_id] = 0.0

    # --------------------------------------------------------------------------
    # TEAM-COORDINATED MARKOVIAN REWARD ENGINE
    # --------------------------------------------------------------------------
    def _compute_zone_reward(self, me: TeamEntity) -> float:
        cell = me.cell
        if any(e.is_alive and e.cell == cell for e in self.players if e.team != me.team) and cell not in ("Enter0", "Enter1"):
            return 0.0
        opp_touched = any(e.touched_mid for e in self.players if e.team != me.team)
        my_side = "0" if me.team == 0 else "1"
        opp_side = "1" if me.team == 0 else "0"
        nearest_e = self._nearest_alive_enemy(me)
        e_dist = CELL_GRAPH_DIST.get((cell, nearest_e.cell), 9) if nearest_e else 9

        if cell == "Crosslower":
            ratio = 0.0
        elif cell == "Crossupper":
            ratio = -0.3
        elif cell in ("Enter0", "Enter1"):
            ratio = -1.5
        elif cell in ("Captain0", "Captain1", "Resource0B", "Resource1B"):
            ratio = -5.0
        elif cell in ("Resource0A", "Resource1A"):
            ratio = -2.0
        elif cell == f"Morale{my_side}C":
            ratio = -1.2
        elif cell == f"Morale{my_side}B":
            ratio = -0.9
        elif cell == f"Morale{my_side}A":
            ratio = -0.5 if e_dist <= 1 else -2.0
        elif cell == f"Morale{opp_side}A":
            ratio = 0.5 if not opp_touched else (-0.5 if e_dist <= 1 else -2.0)
        elif cell == f"Morale{opp_side}B":
            ratio = -3.0 if opp_touched else 1.0
        elif cell == f"Morale{opp_side}C":
            ratio = -4.0 if opp_touched else 1.5
        else:
            ratio = 0.0

        if not opp_touched and me.can_enter_sz and ratio < 0.0:
            ratio = 0.0
        # Zero zone penalty on own side when legally retreating to Safezone to reset critical HP / 1v2!
        ally_alive_now = self._active_alive_ally(me)
        on_own_retreat_lane = cell in (f"Morale{my_side}A", f"Morale{my_side}B", f"Morale{my_side}C")
        want_sz_reset = me.can_enter_sz and (
            me.hp < 0.65 * me.max_hp
            or (not self.is_1v1_episode and ally_alive_now is None)
            or (me.sz_reset_pending and on_own_retreat_lane and me.hp < 0.80 * me.max_hp)
        )
        if want_sz_reset and cell in (f"Enter{my_side}", f"Morale{my_side}C", f"Morale{my_side}B", f"Morale{my_side}A"):
            ratio = 0.0
        # Zero zone penalty during active <10s tactical disengage hop so brief Crossupper/B1 re-hop isn't taxed!
        if me.tactical_hop_origin and me.tactical_hop_timer < 10.0 and cell in ("Crossupper", f"Morale{my_side}A", f"Morale{opp_side}A"):
            ratio = 0.0
        return ratio * 0.10 * self.DT

    def _compute_agent_reward(
        self,
        me: TeamEntity,
        prev_cell: str,
        prev_opp_goal: str,
        prev_opp_hops: int,
        prev_door_dist: float,
        prev_ally_goal: str,
        prev_ally_hops: int,
        prev_ally_door_dist: float,
        prev_sz_hops: int,
        prev_sz_door_dist: float,
        me_disp: float,
        died_this_step: bool,
        got_kill: bool,
        team_kills_step: int,
        team_deaths_step: int,
    ) -> float:
        # Team kill/death shared credit (70% shared team + 30% direct killer/victim)
        r_kill = (team_kills_step * 7.0 + (3.0 if got_kill else 0.0)) - (
            team_deaths_step * 7.0 + (3.0 if died_this_step else 0.0)
        )
        if not me.is_alive:
            return r_kill

        # EHP + Execute-Focus + Support Trade
        norm_hp = max(1.0, me.max_hp)
        r_ehp = (
            (1.12 * me.step_dmg_dealt + me.step_execute_dmg_bonus - me.step_dmg_taken) / norm_hp * 4.0
            + (me.step_ally_heal_done + 0.7 * me.step_ally_shield_done + 0.8 * me.step_self_heal_done) / norm_hp * 4.0
        )

        # Zone, Non-OP Round Regulations, Buff/Sprint Economy, Safezone Reset & Objective Pile-Up Break Bonus
        r_reg = self._compute_zone_reward(me) + me.step_wasted_buff_pen + me.step_sz_reset_bonus + me.step_tactical_break_bonus
        if me.illegal_sz_entered:
            r_reg -= 10.0
            me.illegal_sz_entered = False
        if me.entered_deadend_cell:
            if not any(e.is_active_in_match and e.is_alive and e.cell == me.entered_deadend_cell for e in self.players if e.team != me.team):
                r_reg -= 2.5
            me.entered_deadend_cell = ""
        if me.cell in ("Enter0", "Enter1") and prev_cell not in ("Enter0", "Enter1") and me.hp > 0.75 * me.max_hp and not me.sz_reset_pending:
            r_reg -= 0.8

        # Regroup Status (2v2 only): front ally waiting at B1/Mid for lagging teammate is ALWAYS exempt from stalling & idle fines!
        ally = self._active_alive_ally(me)
        unregrouped = ally is not None and ally.cell != me.cell
        my_hops_mid = CELL_GRAPH_DIST.get((me.cell, "Crosslower"), 5)
        ally_hops_mid = CELL_GRAPH_DIST.get((ally.cell, "Crosslower"), 5) if ally is not None else my_hops_mid
        is_front_waiting = unregrouped and (my_hops_mid <= ally_hops_mid) and (my_hops_mid <= 1)
        is_lagging_ally = unregrouped and (my_hops_mid > ally_hops_mid)
        is_far_lagging = unregrouped and (my_hops_mid - ally_hops_mid >= 2)

        # Progressive Official Non-OP Stalling Fine ("didenda") during active round -> kills B1/SZ camping!
        # Exempts is_front_waiting unconditionally so front ally can wait for respawning/lagging teammate (lagging ally gets fined if slow!).
        if self.round_active and self.round_stall_timer > 20.0 and not is_front_waiting:
            if me.cell != "Crosslower":
                r_reg -= 0.20 if self.round_stall_timer > 30.0 else 0.08
            elif self.round_stall_timer > 35.0:
                r_reg -= 0.08

        # Determine legal low-HP / 1v2 Safezone retreat intent up front (shared cleanly between r_idle & r_nav!)
        nearest_e = self._nearest_alive_enemy(me)
        my_sz = "Enter0" if me.team == 0 else "Enter1"
        my_side = "0" if me.team == 0 else "1"
        on_own_retreat_lane = me.cell in (f"Morale{my_side}A", f"Morale{my_side}B", f"Morale{my_side}C")
        enemy_one_hit_here = (
            nearest_e is not None
            and me.cell == nearest_e.cell
            and nearest_e.hp < 0.25 * nearest_e.max_hp
        )
        want_sz_reset = (
            me.can_enter_sz
            and me.cell != my_sz
            and (
                me.hp < 0.55 * me.max_hp
                or (not self.is_1v1_episode and ally is None)
                or (me.sz_reset_pending and on_own_retreat_lane and me.hp < 0.78 * me.max_hp)
            )
            and (not enemy_one_hit_here)
        )

        # Anti-Idle: unconditional -0.08/tick when STANDing during want_sz_reset (eliminates Stand=52% trap!)
        r_idle = 0.0
        if not me.is_stunned and not me.is_resting:
            if want_sz_reset:
                if me_disp < 2.0:
                    r_idle = -0.080
            elif nearest_e is not None:
                engage_rx = RANGED_RANGE_X if me.profile.is_ranged else MELEE_RANGE_X
                engage_ry = RANGED_RANGE_Y if me.profile.is_ranged else MELEE_RANGE_Y
                in_engage = (
                    me.cell == nearest_e.cell
                    and abs(me.x - nearest_e.x) <= engage_rx
                    and abs(me.y - nearest_e.y) <= engage_ry
                )
                is_ooc_heal = (not me.in_combat) and (me.hp < 0.80 * me.max_hp)
                holding_mid = (me.cell == "Crosslower") and all(
                    e.cell in ("Enter0", "Enter1") for e in self.players if e.team != me.team and e.is_active_in_match and e.is_alive
                )
                if is_lagging_ally:
                    if (not in_engage) and (not is_ooc_heal) and me_disp < 2.0:
                        r_idle = -0.045
                elif is_front_waiting:
                    r_idle = 0.0
                elif (not in_engage) and (not is_ooc_heal) and (not holding_mid) and me_disp < 2.0:
                    r_idle = -0.045

                # Anti-micro-wiggle stall guard: melee same-room with enemy refusing to close in or exit for >3s
                if me.cell == nearest_e.cell and (not me.profile.is_ranged) and (not in_engage) and (not is_ooc_heal) and me.step_dmg_dealt <= 0.0:
                    me.same_room_out_rng_sec += self.DT
                    if me.same_room_out_rng_sec > 3.0 and me.hp > 0.35 * me.max_hp:
                        r_idle -= 0.015
                else:
                    me.same_room_out_rng_sec = 0.0
            else:
                me.same_room_out_rng_sec = 0.0
        else:
            me.same_room_out_rng_sec = 0.0

        # Anti-Wall-Push / Wall-Scraping / Solid-Corner-Push (objektif: nol batas strategi, hanya hukum dorong tembok/sudut)
        r_wall = 0.0
        if me.attempted_move and me.cell == prev_cell and not me.is_stunned and not me.is_resting:
            if me_disp < 2.0 or me.hit_solid_wall:
                r_wall = -0.060
            elif me.scraped_boundary:
                r_wall = -0.040

        # Potential-Based Cross-Room Door Progress Shaping (respects legal low-HP / 1v2 Safezone resets even when all enemies are dead!)
        r_nav = 0.0
        doors_active = not (self.arena_colosseum and not self.colosseum_doors)
        if doors_active and not me.is_stunned and not me.is_resting:
            is_ooc_heal = (not me.in_combat) and (me.hp < 0.80 * me.max_hp)
            holding_mid = (me.cell == "Crosslower") and (nearest_e is not None) and all(
                e.cell in ("Enter0", "Enter1") for e in self.players if e.team != me.team and e.is_active_in_match and e.is_alive
            )
            if want_sz_reset:
                # Strictly potential-based legal SZ escape shaping (symmetric +/-2.50 prevents door oscillation!)
                if me.cell != prev_cell and prev_sz_hops > 0:
                    new_sz_hops = CELL_GRAPH_DIST.get((me.cell, my_sz), 9)
                    if new_sz_hops < prev_sz_hops:
                        r_nav += 2.50
                    elif new_sz_hops > prev_sz_hops:
                        r_nav -= 2.50
                elif me.cell == prev_cell and prev_sz_door_dist > 0.0:
                    cur_sz_door = self._best_door_to_goal(me, my_sz)
                    if cur_sz_door is not None:
                        sdx, sdy = self._door_rel_vec(me, cur_sz_door)
                        cur_sz_dist = math.hypot(sdx * FLOOR_WIDTH, sdy * FLOOR_HEIGHT)
                        r_nav += 0.012 * _clamp(prev_sz_door_dist - cur_sz_dist, -60.0, 60.0)
            elif nearest_e is not None and is_lagging_ally and not is_ooc_heal:
                # Lagging ally gets regroup door progress toward front ally's cell (suppress on <10s tactical re-hop!)
                if me.cell != prev_cell and prev_ally_hops > 0 and (not me.tactical_hop_reentered_this_step):
                    new_a_hops = CELL_GRAPH_DIST.get((me.cell, prev_ally_goal), 9)
                    if new_a_hops < prev_ally_hops:
                        r_nav += 1.50
                    elif new_a_hops > prev_ally_hops:
                        r_nav -= 1.50
                elif me.cell == prev_cell and me.cell != prev_ally_goal and prev_ally_door_dist > 0.0:
                    cur_a_door = self._best_door_to_goal(me, prev_ally_goal)
                    if cur_a_door is not None:
                        adx, ady = self._door_rel_vec(me, cur_a_door)
                        cur_a_dist = math.hypot(adx * FLOOR_WIDTH, ady * FLOOR_HEIGHT)
                        r_nav += 0.010 * _clamp(prev_ally_door_dist - cur_a_dist, -60.0, 60.0)
            elif nearest_e is not None and (not is_front_waiting) and (not is_ooc_heal) and (not holding_mid):
                if me.cell != prev_cell and prev_opp_hops > 0 and (not me.tactical_hop_reentered_this_step):
                    new_hops = CELL_GRAPH_DIST.get((me.cell, prev_opp_goal), 9)
                    if new_hops < prev_opp_hops:
                        r_nav += 1.50
                    elif new_hops > prev_opp_hops and me.hp > 0.65 * me.max_hp and not me.can_enter_sz:
                        r_nav -= 1.50
                elif me.cell == prev_cell and me.cell != prev_opp_goal and prev_door_dist > 0.0:
                    cur_door = self._best_door_to_goal(me, prev_opp_goal)
                    if cur_door is not None:
                        ddx, ddy = self._door_rel_vec(me, cur_door)
                        cur_door_dist = math.hypot(ddx * FLOOR_WIDTH, ddy * FLOOR_HEIGHT)
                        progress_px = _clamp(prev_door_dist - cur_door_dist, -60.0, 60.0)
                        r_nav += 0.010 * progress_px

        return r_kill + r_ehp + r_reg + r_idle + r_wall + r_nav
