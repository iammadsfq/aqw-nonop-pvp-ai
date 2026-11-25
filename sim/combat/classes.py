#!/usr/bin/env python3
"""
sim/combat/classes.py
Data-Driven Non-OP Class Registry loaded directly from sim/data/aqw_classes_spec.json.
Supports all 6 verified Non-OP classes:
  0: Battle Warrior
  1: Battle Healer
  2: Battle Bard
  3: Classic Ninja
  4: Classic Defender
  5: Classic Dragonlord
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CLASS_ORDER: Tuple[str, ...] = (
    "Battle Warrior",
    "Battle Healer",
    "Battle Bard",
    "Classic Ninja",
    "Classic Defender",
    "Classic Dragonlord",
)
NUM_CLASSES = len(CLASS_ORDER)
CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_ORDER)}

# Compact alias map so CLI flags like "Warrior", "Ninja", "Defender", "Dragonlord", "Healer", "Bard" work seamlessly
CLASS_ALIASES: Dict[str, str] = {
    "warrior": "Battle Warrior",
    "battle warrior": "Battle Warrior",
    "healer": "Battle Healer",
    "battle healer": "Battle Healer",
    "bard": "Battle Bard",
    "battle bard": "Battle Bard",
    "ninja": "Classic Ninja",
    "classic ninja": "Classic Ninja",
    "defender": "Classic Defender",
    "classic defender": "Classic Defender",
    "dragonlord": "Classic Dragonlord",
    "classic dragonlord": "Classic Dragonlord",
}

# Legal 2v2 Non-OP Roster: Battle Healer BELUM diperbolehkan di 2v2 (baru masuk 3v3+),
# dan class yang sama tidak boleh duplikat di dalam satu tim.
LEGAL_2V2_CLASSES: tuple[str, ...] = (
    "Battle Warrior",
    "Battle Bard",
    "Classic Ninja",
    "Classic Defender",
    "Classic Dragonlord",
)

# Seluruh 10 kombinasi legal 2v2 Non-OP (tanpa Battle Healer, tanpa duplikat class)
COMP_POOL_2V2: List[tuple[str, str]] = [
    ("Battle Warrior", "Battle Bard"),
    ("Battle Warrior", "Classic Ninja"),
    ("Battle Warrior", "Classic Defender"),
    ("Battle Warrior", "Classic Dragonlord"),
    ("Battle Bard", "Classic Ninja"),
    ("Battle Bard", "Classic Defender"),
    ("Battle Bard", "Classic Dragonlord"),
    ("Classic Ninja", "Classic Defender"),
    ("Classic Ninja", "Classic Dragonlord"),
    ("Classic Defender", "Classic Dragonlord"),
]


def resolve_class_name(name: str) -> str:
    key = name.strip().lower()
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for canonical in CLASS_ORDER:
        if canonical.lower() == key:
            return canonical
    raise ValueError(f"Unknown Non-OP class '{name}'. Valid: {list(CLASS_ORDER)}")


def validate_team_comp(classes: Sequence[str], team_size: int) -> List[str]:
    resolved = [resolve_class_name(c) for c in classes]
    if len(resolved) != team_size:
        raise ValueError(f"Expected {team_size} classes for team, got {len(resolved)}: {resolved}")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"Duplicate class in same team is forbidden in Non-OP PvP: {resolved}")
    if team_size in (1, 2) and "Battle Healer" in resolved:
        raise ValueError(f"Battle Healer is not allowed in 1v1/2v2 Non-OP PvP (3v3+ only): {resolved}")
    return resolved


@dataclass(frozen=True)
class TeamSkillSpec:
    idx: int                 # 1=aa, 2=a1, 3=a2, 4=a3, 5=a4
    ref: str                 # "aa", "a1".."a4"
    name: str
    typ: str                 # "aa", "p", "m", "pm"
    tgt: str                 # "h" (hostile), "f" (friendly), "s" (self)
    tgt_max: int             # 1 for single-target, >=2 for AoE
    range_px: float          # 301, 401, 808, 3000
    mana_cost: float
    cooldown: float          # seconds
    damage_mult: float       # positive=damage, negative=heal, 0=buff/debuff
    dsrc: str                # "AP2", "SP1", "SP2", "APSP2", "HPSteal2", "MPd", "cMPm", "AoE1"
    force_hit: bool = False
    is_taunt: bool = False
    aura_name: str = ""
    aura_dur: float = 0.0
    aura_is_stun: bool = False
    aura_effects: Dict[str, float] = field(default_factory=dict)
    requires_aura_for_stun: str = ""
    else_return_mp: float = 0.0
    shield_val: float = 0.0
    hot_per_2s: float = 0.0
    is_dot_scaling: bool = False
    max_stacks: int = 1


@dataclass(frozen=True)
class ClassProfile:
    class_id: int
    name: str
    max_hp: float
    max_mp: float
    w_dps: float
    attack_power: float
    spell_power: float
    dodge_rate: float
    hit_rate: float
    crit_rate: float
    crit_mult: float
    base_haste: float
    base_cpo: float
    base_cmo: float
    base_cao: float
    base_cai: float
    base_cmi: float
    base_cho: float
    is_support: bool         # Battle Healer / Battle Bard
    is_ranged: bool          # Primarily 808px ranged kit
    is_tank: bool            # Classic Defender / Battle Warrior
    skills: Dict[int, TeamSkillSpec]


_CACHE: Optional[Dict[str, ClassProfile]] = None
EMBEDDED_CLASSES_SPEC_JSON: str = ""


def _spec_path() -> Optional[Path]:
    try:
        here = Path(__file__).resolve()
        candidates = [
            here.parent.parent / "data" / "aqw_classes_spec.json",
            Path("sim/data/aqw_classes_spec.json"),
            Path("data/aqw_classes_spec.json"),
        ]
    except NameError:
        candidates = [
            Path("sim/data/aqw_classes_spec.json"),
            Path("data/aqw_classes_spec.json"),
        ]
    for p in candidates:
        if p.exists():
            return p
    return None


def load_class_profiles() -> Dict[str, ClassProfile]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    if EMBEDDED_CLASSES_SPEC_JSON:
        raw = json.loads(EMBEDDED_CLASSES_SPEC_JSON)
    else:
        sp = _spec_path()
        if sp is None:
            raise FileNotFoundError("Could not find aqw_classes_spec.json and EMBEDDED_CLASSES_SPEC_JSON is empty")
        raw = json.loads(sp.read_text(encoding="utf-8"))
    classes_raw = raw["classes"]
    auras_raw = raw.get("aurasCatalog", {})

    ref_to_idx = {"aa": 1, "a1": 2, "a2": 3, "a3": 4, "a4": 5}
    profiles: Dict[str, ClassProfile] = {}

    for name in CLASS_ORDER:
        c = classes_raw[name]
        cs = c.get("computedStats", {})
        rs = c.get("rawSta", {})

        skills: Dict[int, TeamSkillSpec] = {}
        for sk in c.get("skills", []):
            ref = sk.get("ref", "")
            if ref not in ref_to_idx:
                continue
            idx = ref_to_idx[ref]
            aura_name = sk.get("aura", "")
            aura_dur = float(sk.get("dur", 0.0))
            aura_effects: Dict[str, float] = dict(sk.get("effects", {}))
            aura_is_stun = False
            hot_per_2s = float(sk.get("hotPer2sBase", 0.0))
            is_dot_scaling = False

            # Handle Battle Warrior & Battle Healer special catalog auras
            if name == "Battle Warrior":
                if ref == "a2":
                    aura_name, aura_dur, aura_is_stun = "Off Balance", 4.0, True
                elif ref == "a3":
                    aura_name, aura_dur = "Prepared Strike", 5.0
                    aura_effects = {"cpo": 0.15}
                elif ref == "a4":
                    aura_name, aura_dur = "On Guard", 10.0
                    aura_effects = {"cai": -0.50}
            elif name == "Battle Healer":
                if ref == "a2":
                    hot_per_2s = 175.5  # Radiance HoT * 1.1 cho = 193/2s (verified 30-30 stable packets)
                elif ref == "a3":
                    aura_name, aura_dur = "Inhibition", 8.0
                    aura_effects = {"cao": -0.30}
            elif name == "Battle Bard":
                if ref == "a2":
                    is_dot_scaling = True
            elif name == "Classic Ninja":
                if ref == "a3":
                    aura_name, aura_dur, aura_is_stun = "Shadowburn", 3.0, True

            if aura_name and aura_name in auras_raw:
                cat = auras_raw[aura_name]
                if cat.get("category") == "stun":
                    aura_is_stun = True
                if not aura_effects and isinstance(cat.get("effects"), dict):
                    aura_effects = dict(cat["effects"])
                if aura_dur <= 0.0:
                    aura_dur = float(cat.get("duration", 0.0))

            skills[idx] = TeamSkillSpec(
                idx=idx,
                ref=ref,
                name=sk.get("nam", ref),
                typ=sk.get("typ", "p"),
                tgt=sk.get("tgt", "h"),
                tgt_max=int(sk.get("tgtMax", 1)),
                range_px=float(sk.get("range", 301)),
                mana_cost=float(sk.get("mp", 0.0)),
                cooldown=float(sk.get("cd", 2000.0)) / 1000.0,
                damage_mult=float(sk.get("damage", 0.0)),
                dsrc=str(sk.get("dsrc", "AP2")),
                force_hit=(sk.get("forceResult") == "hit"),
                is_taunt=bool(sk.get("Taunt", 0)),
                aura_name=aura_name,
                aura_dur=aura_dur,
                aura_is_stun=aura_is_stun,
                aura_effects=aura_effects,
                requires_aura_for_stun=str(sk.get("requiresAuraForStun", "")),
                else_return_mp=float(sk.get("elseReturnMp", 0.0)),
                shield_val=float(sk.get("shieldVal", 0.0)),
                hot_per_2s=hot_per_2s,
                is_dot_scaling=is_dot_scaling,
                max_stacks=int(sk.get("maxStacks", 1)),
            )

        is_support = name in ("Battle Healer", "Battle Bard")
        is_ranged = name in ("Battle Healer", "Battle Bard")
        is_tank = name in ("Classic Defender", "Battle Warrior")

        profiles[name] = ClassProfile(
            class_id=CLASS_TO_ID[name],
            name=name,
            max_hp=float(c.get("maxHealth", 8455.0)),
            max_mp=float(c.get("maxMana", 100.0)),
            w_dps=float(c.get("wDPS", 163.0)),
            attack_power=float(cs.get("attackPower", rs.get("$ap", 784.0))),
            spell_power=float(cs.get("spellPower", rs.get("$sp", 200.0))),
            dodge_rate=float(cs.get("evasionChance", rs.get("$tdo", 0.22))),
            hit_rate=float(cs.get("hitChance", rs.get("$thi", 0.10))),
            crit_rate=float(cs.get("criticalChance", rs.get("$tcr", 0.28))),
            crit_mult=float(cs.get("criticalMultiplier", rs.get("$scm", 3.5))),
            base_haste=float(cs.get("haste", rs.get("$tha", 0.15))),
            base_cpo=float(rs.get("$cpo", 1.0)),
            base_cmo=float(cs.get("magicalOut", rs.get("$cmo", 1.0))),
            base_cao=float(cs.get("outgoingDmgMult", rs.get("$cao", 1.0))),
            base_cai=float(cs.get("incomingDmgMult", rs.get("$cai", 1.0))),
            base_cmi=float(cs.get("magicalIn", rs.get("$cmi", 0.85))),
            base_cho=float(cs.get("healingOutMult", rs.get("$cho", 1.0))),
            is_support=is_support,
            is_ranged=is_ranged,
            is_tank=is_tank,
            skills=skills,
        )

    _CACHE = profiles
    return profiles


def get_class_profile(name: str) -> ClassProfile:
    return load_class_profiles()[resolve_class_name(name)]
