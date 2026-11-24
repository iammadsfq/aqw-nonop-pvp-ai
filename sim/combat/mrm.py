#!/usr/bin/env python3
"""
sim/combat/mrm.py
Ground Truth Formula Regenerasi HP, Mana, dan SP AQW dari Hasil Intercept Paket Server.
Mendukung seluruh 6 class Non-OP terverifikasi:
  Battle Warrior, Battle Healer, Battle Bard, Classic Ninja, Classic Defender, Classic Dragonlord.
"""


class ManaRecoveryModel:
    @staticmethod
    def calc_on_hit(
        role: str,
        is_crit: bool,
        has_energy_flow: bool = False,
        dmg_dealt: float = 0.0,
        self_max_hp: float = 8000.0,
        target_has_dissonance: bool = False,
    ) -> float:
        """Kalkulasi pemulihan mana saat pemain menyerang target (server-verified packets)."""
        bonus = 3.0 if target_has_dissonance else 0.0
        r = role.lower()
        if "warrior" in r or "defender" in r:
            # Warrior / M1 model (Defender verified: +6 hit, +9..+12 crit)
            return (11.0 if is_crit else 6.0) + bonus
        if "ninja" in r:
            # M3 Ninja model (verified ct trace: +1..+2 normal, +4 crit; Shadowburn without Shadowblade gives +20 separately)
            return (4.0 if is_crit else 2.0) + bonus
        if "dragonlord" in r:
            # M4 Dragonlord model: proportional to damage relative to own max HP (verified +4..+17 on big crits)
            ratio = dmg_dealt / max(1.0, self_max_hp)
            mp_gain = max(2.0, min(20.0, ratio * (48.0 if is_crit else 28.0)))
            return mp_gain + bonus
        if "healer" in r or "bard" in r:
            # Caster MRM (verified: +1..+2 normal, +5 crit; Energy Flow adds +2)
            base = 5.0 if is_crit else 2.0
            return base + (2.0 if has_energy_flow else 0.0) + bonus
        if "rogue" in r:
            return (15.0 if is_crit else 3.0) + bonus
        return 4.0 + bonus

    @staticmethod
    def calc_on_struck(role: str) -> float:
        """Kalkulasi pemulihan mana saat terkena pukulan musuh."""
        r = role.lower()
        if "warrior" in r or "defender" in r:
            return 3.0
        if "healer" in r or "bard" in r:
            return 1.0
        return 0.0


class RegenerationEngine:
    TICK_INTERVAL = 5.0  # Telemetri server AQW: tick regen setiap ~5.0 detik (+25 SP OOC, +5 SP In-Combat)

    @staticmethod
    def process_ooc_regen(current_hp: float, max_hp: float, current_sp: float, max_sp: float) -> tuple[float, float]:
        """Regen out-of-combat: HP +15% MaxHP, SP +25 per regen tick."""
        new_hp = min(max_hp, current_hp + (max_hp * 0.15))
        new_sp = min(max_sp, current_sp + 25.0)
        return new_hp, new_sp

    @staticmethod
    def process_in_combat_sp_regen(current_sp: float, max_sp: float) -> float:
        """Regen SP saat in-combat: +5 SP per regen tick."""
        return min(max_sp, current_sp + 5.0)
