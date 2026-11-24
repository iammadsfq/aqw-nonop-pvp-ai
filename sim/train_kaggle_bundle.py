#!/usr/bin/env python3
"""
sim/train_kaggle_bundle.py
Self-contained PPO Training Pipeline untuk Kaggle GPU & Local Training.
Mendukung:
  1. Continuous 10-Kill Match dengan 4.0s Respawn Delay
  2. Bounding Box Melee Range Flash AQW (dx <= 340.0, dy <= 32.0 px)
  3. Dynamic ActiveAura domain model & passive buffs
  4. Regulasi Safezone (penalti masuk ilegal vs izin keluar pasca kill)
  5. 30-dim observation parity (17 self + 13 opp)
  6. Recurrent Multi-Head Actor-Critic (Compound Actions)
  7. Export bobot langsung ke src/ai/weights.ts (zero npm runtime)
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Setup path agar import lokal selalu aman di Kaggle maupun lokal
CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))
ROOT_DIR = CUR_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from sim.bludrut_env import (
        BludrutBrawlEnv,
        ActionSpec,
        Entity,
        ActiveAura,
        MELEE_RANGE_X,
        MELEE_RANGE_Y,
        MAX_DISP_PX,
        SP_SPRINT_COST,
        WARRIOR_PROFILE,
        FLOOR_WIDTH,
        FLOOR_HEIGHT,
        ROOM_DOORS,
        CELL_GRAPH_DIST,
    )
except ImportError:
    from bludrut_env import (
        BludrutBrawlEnv,
        ActionSpec,
        Entity,
        ActiveAura,
        MELEE_RANGE_X,
        MELEE_RANGE_Y,
        MAX_DISP_PX,
        SP_SPRINT_COST,
        WARRIOR_PROFILE,
        FLOOR_WIDTH,
        FLOOR_HEIGHT,
        ROOM_DOORS,
        CELL_GRAPH_DIST,
    )


# ==============================================================================
# 1. NEURAL NETWORK ARCHITECTURE
# ==============================================================================

NUM_MOVE_DIRS = 16
DIR_DX = [math.cos(2.0 * math.pi * k / NUM_MOVE_DIRS) for k in range(NUM_MOVE_DIRS)]
DIR_DY = [math.sin(2.0 * math.pi * k / NUM_MOVE_DIRS) for k in range(NUM_MOVE_DIRS)]

NUM_MOVE_DISTS = 4
MOVE_DIST_PX = [45.0, 120.0, 250.0, 450.0]
MOVE_DIST_SCALE = [d / MAX_DISP_PX for d in MOVE_DIST_PX]

SELF_OBS_DIM = 25
ENT_OBS_DIM = 15
ACTOR_OBS_DIM = SELF_OBS_DIM + ENT_OBS_DIM  # 40
CRITIC_OBS_DIM = ACTOR_OBS_DIM + 5          # 45


def load_warmstart_compatible(policy: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    """
    Function-preserving warm-start:
    - Jika shape identik -> strict load.
    - Jika bobot lama 17-dim self / 37-dim critic (v46) -> salin kolom lama & zero-init
      8 kolom sensor pintu baru (17..24) sehingga policy Update 0 identik 100% dengan v46!
    """
    cur_sd = policy.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    adapted = []
    for k, target_t in cur_sd.items():
        if k not in sd:
            raise KeyError(f"Missing key in warm-start: {k}")
        src_t = sd[k].to(target_t.device)
        if src_t.shape == target_t.shape:
            new_sd[k] = src_t
        elif k == "self_encoder.0.weight" and src_t.shape == (64, 17) and target_t.shape == (64, SELF_OBS_DIM):
            padded = torch.zeros_like(target_t)
            padded[:, :17] = src_t
            new_sd[k] = padded
            adapted.append(f"{k}: 17->{SELF_OBS_DIM}")
        elif k == "critic.0.weight" and src_t.shape == (target_t.shape[0], 37) and target_t.shape[1] == CRITIC_OBS_DIM:
            padded = torch.zeros_like(target_t)
            padded[:, :17] = src_t[:, :17]          # self 0..16
            padded[:, SELF_OBS_DIM:] = src_t[:, 17:]  # opp (15) + priv (5)
            new_sd[k] = padded
            adapted.append(f"{k}: 37->{CRITIC_OBS_DIM}")
        else:
            raise RuntimeError(f"Incompatible shape for {k}: src={tuple(src_t.shape)} vs dst={tuple(target_t.shape)}")
    policy.load_state_dict(new_sd, strict=True)
    if adapted:
        print(f"[✓] Function-preserving warm-start adapted: {', '.join(adapted)}")


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class EntityCompoundActorCritic(nn.Module):
    """
    Clean-Slate Entity-Set Recurrent Actor-Critic (Siap 1v1 -> 2v2 -> 3v3):
    - Self Encoder: 17 -> 64 (Orthogonal Init)
    - Shared Entity Encoder: 15 -> 64 per entity + Masked Mean Pool (order-invariant)
    - Fusion: 128 -> 128 -> Fast cuDNN GRU(128, 128)
    - 100% Discrete Compound Heads (Zero Continuous Gaussian Clipping Bugs):
      * combat_head: 256 -> 5 (NONE, S1..S4; AA otomatis)
      * move_head:   256 -> 3 (STAND, WALK, SPRINT)
      * dir_head:    256 -> 16 (16 arah diskret 22.5°, log_prob & entropy di-mask saat STAND)
    - Separate Asymmetric Critic: 37 -> 128 -> 128 -> 1
    """
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.self_encoder = nn.Sequential(
            _ortho_init(nn.Linear(SELF_OBS_DIM, 64)),
            nn.LayerNorm(64),
            nn.Tanh(),
        )
        self.entity_encoder = nn.Sequential(
            _ortho_init(nn.Linear(ENT_OBS_DIM, 64)),
            nn.LayerNorm(64),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            _ortho_init(nn.Linear(128, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)

        # 100% Discrete Actor Heads (Orthogonal std=0.01 -> uniform initial exploration)
        self.combat_head = _ortho_init(nn.Linear(hidden_dim * 2, 5), std=0.01)
        self.move_head = _ortho_init(nn.Linear(hidden_dim * 2, 3), std=0.01)
        self.dir_head = _ortho_init(nn.Linear(hidden_dim * 2, NUM_MOVE_DIRS), std=0.01)
        self.dist_head = _ortho_init(nn.Linear(hidden_dim * 2, NUM_MOVE_DISTS), std=0.01)

        # Separate Asymmetric Critic (45-dim: 40 Actor obs + 5 privileged opponent state)
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(CRITIC_OBS_DIM, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def encode_backbone(
        self,
        obs: torch.Tensor,                       # [B, T, 40] (1v1) atau [B, T, 25 + N*15] (2v2/3v3)
        h_in: torch.Tensor,                      # [1, B, H]
        dones: Optional[torch.Tensor] = None,    # [B, T]; 1 => obs[:, t] awal episode baru
    ):
        B, T, D = obs.shape
        self_feat = self.self_encoder(obs[:, :, :SELF_OBS_DIM])

        # Variable Entity Set Encoding + Masked Mean Pooling (1v1: N=1, 3v3: N=5..8)
        n_ent = (D - SELF_OBS_DIM) // ENT_OBS_DIM
        ent_raw = obs[:, :, SELF_OBS_DIM:SELF_OBS_DIM + n_ent * ENT_OBS_DIM].view(B, T, n_ent, ENT_OBS_DIM)
        ent_valid = ent_raw[:, :, :, 0:1].clamp(0.0, 1.0)  # feature 0 = is_valid
        ent_emb = self.entity_encoder(ent_raw) * ent_valid
        ent_pooled = ent_emb.sum(dim=2) / ent_valid.sum(dim=2).clamp(min=1.0)

        fused = self.fusion(torch.cat([self_feat, ent_pooled], dim=-1))

        if dones is None:
            gru_out, h_out = self.gru(fused, h_in)
        elif T == 1 or (dones[:, 1:].sum() == 0):
            # Fast C++/cuDNN path (~95% of chunks have no mid-chunk reset!)
            h0 = h_in * (1.0 - dones[:, 0]).view(1, -1, 1)
            gru_out, h_out = self.gru(fused, h0)
        else:
            outs = []
            h = h_in
            for t in range(T):
                h = h * (1.0 - dones[:, t]).view(1, -1, 1)
                o, h = self.gru(fused[:, t:t + 1], h)
                outs.append(o)
            gru_out = torch.cat(outs, dim=1)
            h_out = h

        head_in = torch.cat([fused, gru_out], dim=-1)
        return head_in, h_out

    def act_deterministic(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        m_mask: torch.Tensor,
    ):
        head_in, h_out = self.encode_backbone(obs, h_in)
        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)
        combat_logits = self.combat_head(head_in).masked_fill(~c_mask, -1e9)
        move_logits = self.move_head(head_in).masked_fill(~m_mask, -1e9)
        dir_logits = self.dir_head(head_in)
        dist_logits = self.dist_head(head_in)

        c_act = combat_logits.argmax(dim=-1)
        m_act = move_logits.argmax(dim=-1)
        dir_act = dir_logits.argmax(dim=-1)
        dist_act = dist_logits.argmax(dim=-1)
        return c_act, m_act, dir_act, dist_act, combat_logits, move_logits, h_out

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        m_mask: torch.Tensor,
        c_act: Optional[torch.Tensor] = None,
        m_act: Optional[torch.Tensor] = None,
        dir_act: Optional[torch.Tensor] = None,
        dist_act: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        critic_obs: Optional[torch.Tensor] = None,
    ):
        head_in, h_out = self.encode_backbone(obs, h_in, dones)

        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)

        c_dist = torch.distributions.Categorical(logits=self.combat_head(head_in).masked_fill(~c_mask, -1e9))
        m_dist = torch.distributions.Categorical(logits=self.move_head(head_in).masked_fill(~m_mask, -1e9))
        dir_dist = torch.distributions.Categorical(logits=self.dir_head(head_in))
        dist_dist = torch.distributions.Categorical(logits=self.dist_head(head_in))

        if c_act is None:
            c_act = c_dist.sample()
        elif c_act.dim() == 1:
            c_act = c_act.unsqueeze(1)
        if m_act is None:
            m_act = m_dist.sample()
        elif m_act.dim() == 1:
            m_act = m_act.unsqueeze(1)
        if dir_act is None:
            dir_act = dir_dist.sample()
        elif dir_act.dim() == 1:
            dir_act = dir_act.unsqueeze(1)
        if dist_act is None:
            dist_act = dist_dist.sample()
        elif dist_act.dim() == 1:
            dist_act = dist_act.unsqueeze(1)

        # Conditional Action Masking: dir_act & dist_act hanya berkontribusi saat m_act > 0 (WALK/SPRINT)
        is_moving = (m_act > 0).float()
        log_prob = (
            c_dist.log_prob(c_act)
            + m_dist.log_prob(m_act)
            + (dir_dist.log_prob(dir_act) + dist_dist.log_prob(dist_act)) * is_moving
        )
        entropy = (
            c_dist.entropy()
            + m_dist.entropy()
            + (dir_dist.entropy() + dist_dist.entropy()) * is_moving
        )

        c_in = critic_obs if critic_obs is not None else torch.zeros((*obs.shape[:2], CRITIC_OBS_DIM), device=obs.device)
        value = self.critic(c_in).squeeze(-1)

        if obs.size(1) == 1:
            return (
                c_act.squeeze(1), m_act.squeeze(1), dir_act.squeeze(1), dist_act.squeeze(1),
                log_prob.squeeze(1), entropy.squeeze(1), value.squeeze(1), h_out,
            )
        return c_act, m_act, dir_act, dist_act, log_prob, entropy, value, h_out


# ==============================================================================
# 2. ACTION MASKS & GREEDY SPARRING BOT
# ==============================================================================

def compute_masks(ent: Entity, opp: Entity) -> Tuple[np.ndarray, np.ndarray]:
    combat_mask = np.ones(5, dtype=bool)
    move_mask = np.ones(3, dtype=bool)

    if ent.is_stunned or not ent.is_alive:
        combat_mask[1:] = False
        move_mask[1:] = False
        return combat_mask, move_mask

    if ent.sp < SP_SPRINT_COST:
        move_mask[2] = False  # cannot sprint

    same_room = ent.cell == opp.cell
    in_range = same_room and opp.is_alive and (abs(ent.x - opp.x) <= MELEE_RANGE_X and abs(ent.y - opp.y) <= MELEE_RANGE_Y)

    for act_idx in range(1, 5):
        skill_idx = act_idx + 1
        skill = ent.skills.get(skill_idx)
        if not skill:
            combat_mask[act_idx] = False
            continue
        if ent.cooldowns[skill_idx] > 0.0 or ent.gcd_rem > 0.0 or ent.mp < skill.mana_cost:
            combat_mask[act_idx] = False
            continue
        if not skill.is_self_buff and not in_range:
            combat_mask[act_idx] = False

    return combat_mask, move_mask


def select_greedy_sparring_action(ent: Entity, opp: Entity) -> ActionSpec:
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    same_room = ent.cell == opp.cell and opp.is_alive
    move_type = 0
    target_dx = 0.0
    target_dy = 0.0

    if same_room:
        dist_x = opp.x - ent.x
        dist_y = opp.y - ent.y
        in_range = abs(dist_x) <= MELEE_RANGE_X and abs(dist_y) <= MELEE_RANGE_Y
        if not in_range:
            move_type = 2 if m_mask[2] else 1
            scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
            target_dx = float(dist_x / (MAX_DISP_PX * scale))
            target_dy = float(dist_y / (MAX_DISP_PX * scale))
    else:
        # Navigasi Invarian menuju Mid (Crosslower):
        # Selama lawan tidak berada di ruangan yang sama (not same_room), setiap ruangan di luar
        # Crosslower selalu mengarahkan agen melalui rute terpendek menuju Mid (Crosslower) tanpa
        # pernah tersesat ke Captain0/1 atau berbalik arah saat baru respawn.
        if ent.cell != "Crosslower":
            goal_cell = "Crosslower"
        elif not opp.is_alive or opp.cell in ("Enter0", "Enter1", "Captain0", "Captain1"):
            goal_cell = "Crosslower"
        else:
            goal_cell = opp.cell

        if ent.cell == goal_cell:
            # Sudah di cell tujuan (misal menunggu lawan di Crosslower)
            dist_x = 488.0 - ent.x
            dist_y = 351.0 - ent.y
            if math.hypot(dist_x, dist_y) > 25.0:
                move_type = 1
                scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
                target_dx = float(dist_x / (MAX_DISP_PX * scale))
                target_dy = float(dist_y / (MAX_DISP_PX * scale))
        else:
            doors = ROOM_DOORS.get(ent.cell, [])
            best_door = None
            min_hops = 999
            for door in doors:
                # Jangan masuk safezone atau ruang Captain saat menuju Mid/lawan
                if door.target_cell in ("Enter0", "Enter1"):
                    continue
                if door.target_cell in ("Captain0", "Captain1") and goal_cell != door.target_cell:
                    continue
                hops = CELL_GRAPH_DIST.get((door.target_cell, goal_cell), 99)
                if hops < min_hops:
                    min_hops = hops
                    best_door = door

            if best_door is not None:
                door_x = 0.5 * (best_door.x_min + best_door.x_max)
                door_y = 0.5 * (best_door.y_min + best_door.y_max)
                # Pintu bawah penuh (Captain0, Captain1, Crossupper -> y=[455..500]):
                # cukup turun vertikal dengan komponen dy tajam menuju y=495
                if best_door.y_min >= 450.0:
                    door_x = float(np.clip(ent.x, 260.0, 700.0))
                    door_y = 495.0
                    dist_x = door_x - ent.x
                    dist_y = (door_y - ent.y) * 2.2
                # Hindari menyenggol pintu Captain0/Captain1 (x=[401..573], y=[275..300]) saat melintasi Morale0C/1C
                # tanpa pernah memberi vektor dy > 0 (turun): cukup jaga y >= 306 sampai melewati x pintu Captain.
                elif ent.cell == "Morale0C" and best_door.target_cell == "Morale0B" and ent.x < 575.0:
                    door_x = 650.0
                    door_y = min(ent.y, 306.0)
                    dist_x = door_x - ent.x
                    dist_y = door_y - ent.y
                elif ent.cell == "Morale1C" and best_door.target_cell == "Morale1B" and ent.x > 395.0:
                    door_x = 320.0
                    door_y = min(ent.y, 306.0)
                    dist_x = door_x - ent.x
                    dist_y = door_y - ent.y
                else:
                    # Pintu koridor atas (y=[255..300]): tarik vertikal lebih kuat (2.2x) ke y=268
                    # agar agen sudah berada di y=268..285 sebelum mencapai batas x pintu (765 / 220).
                    door_y = 268.0
                    dist_x = door_x - ent.x
                    dist_y = (door_y - ent.y) * 2.2
                move_type = 2 if m_mask[2] else 1
                scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
                target_dx = float(dist_x / (MAX_DISP_PX * scale))
                target_dy = float(dist_y / (MAX_DISP_PX * scale))

    combat_act = 0
    if c_mask[4] and (ent.hp / max(1.0, ent.max_hp)) < 0.70:
        combat_act = 4  # On Guard (S4)
    elif c_mask[2] and not opp.is_stunned:
        combat_act = 2  # Imbalancing Strike (S2 - Stun)
    elif c_mask[3] and c_mask[1]:
        combat_act = 3  # Prepared Strike (S3 - Crit buff)
    elif c_mask[1]:
        combat_act = 1  # Decisive Strike (S1)

    return ActionSpec(combat_act, move_type, target_dx, target_dy)


def get_combo_2341(ent: Entity, opp: Entity, c_mask: np.ndarray) -> int:
    """Urutan kombo S1..S3: Decisive Strike (1) -> Stun (2) -> Prepared Strike (3); AA otomatis."""
    if c_mask[1]:
        return 1
    elif c_mask[2] and not opp.is_stunned:
        return 2
    elif c_mask[3]:
        return 3
    return 0


def select_kiter1_action(ent: Entity, opp: Entity) -> ActionSpec:
    """
    Kiter 1:
    Kombo 2341 lalu retreat melawan arah vektor agent.
    Sama sekali TIDAK menggunakan sprint (move_type = 1 / walk only).
    """
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    dist_x = opp.x - ent.x
    dist_y = opp.y - ent.y
    in_range = abs(dist_x) <= MELEE_RANGE_X and abs(dist_y) <= MELEE_RANGE_Y
    combat_act = get_combo_2341(ent, opp, c_mask)

    # Combo spent jika Decisive Strike (2) dan Stun (3) cooldown atau dalam GCD
    combo_spent = (ent.cooldowns[2] > 0.0 and ent.cooldowns[3] > 0.0) or (in_range and combat_act == 0)

    move_type = 1  # WALK ONLY
    if combo_spent:
        # Retreat menjauh melawan arah vektor agent
        away_x = -dist_x
        away_y = -dist_y
        dist = math.hypot(away_x, away_y)
        if dist < 1.0:
            away_x = 1.0 if ent.x < 500.0 else -1.0
            away_y = 0.0
            dist = 1.0
        target_dx = float(np.clip(away_x / dist, -1.0, 1.0))
        target_dy = float(np.clip(away_y / dist, -1.0, 1.0))
    else:
        # Maju mendekati agent
        scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
        target_dx = float(dist_x / (MAX_DISP_PX * scale))
        target_dy = float(dist_y / (MAX_DISP_PX * scale))

    return ActionSpec(combat_act, move_type, target_dx, target_dy)


def select_kiter2_action(ent: Entity, opp: Entity) -> ActionSpec:
    """
    Kiter 2:
    Mirip kiter1, tetapi hanya retreat jika On Guard habis/cooldown.
    Selama On Guard aktif/ready, maju dan bertarung di melee range (walk only).
    """
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    dist_x = opp.x - ent.x
    dist_y = opp.y - ent.y
    in_range = abs(dist_x) <= MELEE_RANGE_X and abs(dist_y) <= MELEE_RANGE_Y

    combat_act = 4 if c_mask[4] else get_combo_2341(ent, opp, c_mask)
    on_guard_active = "On Guard" in ent.active_auras
    on_guard_ready = ent.cooldowns[5] <= 0.0 and ent.mp >= 30.0

    move_type = 1  # WALK ONLY
    if not on_guard_active and not on_guard_ready:
        # On Guard habis & cooldown -> retreat menjauh
        away_x = -dist_x
        away_y = -dist_y
        dist = math.hypot(away_x, away_y)
        if dist < 1.0:
            away_x = 1.0 if ent.x < 500.0 else -1.0
            away_y = 0.0
            dist = 1.0
        target_dx = float(np.clip(away_x / dist, -1.0, 1.0))
        target_dy = float(np.clip(away_y / dist, -1.0, 1.0))
    else:
        # On Guard aktif atau ready -> maju tempel dan hajar
        scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
        target_dx = float(dist_x / (MAX_DISP_PX * scale))
        target_dy = float(dist_y / (MAX_DISP_PX * scale))

    return ActionSpec(combat_act, move_type, target_dx, target_dy)


def select_kiter3_action(ent: Entity, opp: Entity, strafe_dir: float = 1.0) -> ActionSpec:
    """
    Kiter 3:
    Hanya bergerak atas-bawah (osilasi vertikal), spam auto attack (1) dan decisive strike (2).
    """
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    combat_act = 1 if c_mask[1] else 0

    dist_x = opp.x - ent.x
    # Jaga jarak horizontal agar tetap di jangkauan melee jika terlalu jauh
    dx = dist_x if abs(dist_x) > 200.0 else 0.0
    dy = strafe_dir * 150.0

    scale = max(1.0, math.hypot(dx, dy) / MAX_DISP_PX)
    return ActionSpec(combat_act, 1, float(dx / (MAX_DISP_PX * scale)), float(dy / (MAX_DISP_PX * scale)))


def select_kiter4_action(ent: Entity, opp: Entity) -> ActionSpec:
    """
    Kiter 4:
    Kombo 2341, pintar retreat setiap kali agent masih memiliki buff Prepared Strike atau On Guard!
    """
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    dist_x = opp.x - ent.x
    dist_y = opp.y - ent.y
    in_range = abs(dist_x) <= MELEE_RANGE_X and abs(dist_y) <= MELEE_RANGE_Y

    combat_act = 4 if (c_mask[4] and (ent.hp / max(1.0, ent.max_hp)) < 0.6) else get_combo_2341(ent, opp, c_mask)
    agent_has_buff = ("Prepared Strike" in opp.active_auras) or ("On Guard" in opp.active_auras)

    if agent_has_buff:
        # Retreat menjauh saat agent menyalakan buff
        move_type = 2 if m_mask[2] else 1
        away_x = -dist_x
        away_y = -dist_y
        dist = math.hypot(away_x, away_y)
        if dist < 1.0:
            away_x = 1.0 if ent.x < 500.0 else -1.0
            away_y = 0.0
            dist = 1.0
        target_dx = float(np.clip(away_x / dist, -1.0, 1.0))
        target_dy = float(np.clip(away_y / dist, -1.0, 1.0))
    else:
        # Maju saat agent tidak ada buff
        move_type = 2 if m_mask[2] else 1
        scale = max(1.0, math.hypot(dist_x, dist_y) / MAX_DISP_PX)
        target_dx = float(dist_x / (MAX_DISP_PX * scale))
        target_dy = float(dist_y / (MAX_DISP_PX * scale))

    return ActionSpec(combat_act, move_type, target_dx, target_dy)


def select_kiter5_door_action(ent: Entity, opp: Entity) -> ActionSpec:
    """
    Kiter 5 (Door-Kiter + OOC-Healer untuk Stage 2/3):
    - Saat lawan menyalakan On Guard/Prepared Strike ATAU HP < 55%: sengaja kabur lewat pintu
      terdekat (Crossupper atau MoraleA tim sendiri).
    - Begitu berhasil kabur ke ruangan lain (ent.cell != opp.cell), BERTAHAN di sana sampai
      OOC regen memulihkan HP > 85% (menghukum agent yang pasif diam menunggu di Mid!).
    - Jika agent mengejar masuk ke ruangan yang sama, langsung bertarung / re-engage!
    """
    c_mask, m_mask = compute_masks(ent, opp)
    if not ent.is_alive or ent.is_stunned:
        return ActionSpec(0, 0, 0.0, 0.0)

    hp_ratio = ent.hp / max(1.0, ent.max_hp)
    agent_has_buff = ("Prepared Strike" in opp.active_auras) or ("On Guard" in opp.active_auras)
    want_door_kite = agent_has_buff or (hp_ratio < 0.55)

    combat_act = 4 if (c_mask[4] and hp_ratio < 0.65) else get_combo_2341(ent, opp, c_mask)

    if ent.cell == "Crosslower":
        if want_door_kite and opp.cell == "Crosslower" and opp.is_alive:
            own_morale = "Morale0A" if ent.team == 0 else "Morale1A"
            doors = [d for d in ROOM_DOORS.get("Crosslower", []) if d.target_cell in ("Crossupper", own_morale)]
            if doors:
                # Jika berada di area tengah (x 330..650), prioritaskan kabur ke Crossupper
                # agar agent terlatih mengejar lewat pintu atas-tengah (Crosslower -> Crossupper)!
                if 330.0 <= ent.x <= 650.0:
                    cu_doors = [d for d in doors if d.target_cell == "Crossupper"]
                    best_door = cu_doors[0] if cu_doors else doors[0]
                else:
                    best_door = min(
                        doors,
                        key=lambda d: math.hypot(0.5 * (d.x_min + d.x_max) - ent.x, 268.0 - ent.y),
                    )
                dx = 0.5 * (best_door.x_min + best_door.x_max) - ent.x
                dy = (268.0 - ent.y) * 2.2
                move_type = 2 if m_mask[2] else 1
                scale = max(1.0, math.hypot(dx, dy) / MAX_DISP_PX)
                return ActionSpec(combat_act, move_type, float(dx / (MAX_DISP_PX * scale)), float(dy / (MAX_DISP_PX * scale)))
        if opp.cell == "Crosslower" and opp.is_alive:
            dx = opp.x - ent.x
            dy = opp.y - ent.y
            move_type = 2 if (m_mask[2] and math.hypot(dx, dy) > 250.0) else 1
            scale = max(1.0, math.hypot(dx, dy) / MAX_DISP_PX)
            return ActionSpec(combat_act, move_type, float(dx / (MAX_DISP_PX * scale)), float(dy / (MAX_DISP_PX * scale)))
        return select_greedy_sparring_action(ent, opp)
    elif ent.cell == "Crossupper" and opp.cell == "Crossupper" and opp.is_alive and hp_ratio < 0.45:
        # Jika dikejar ke Crossupper dengan HP kritis, kabur ke Resource0A/1A untuk melatih upper-map chase
        own_res = "Resource0A" if ent.team == 0 else "Resource1A"
        r_doors = [d for d in ROOM_DOORS.get("Crossupper", []) if d.target_cell == own_res]
        if r_doors:
            d = r_doors[0]
            dx = 0.5 * (d.x_min + d.x_max) - ent.x
            dy = (268.0 - ent.y) * 2.2
            move_type = 2 if m_mask[2] else 1
            scale = max(1.0, math.hypot(dx, dy) / MAX_DISP_PX)
            return ActionSpec(combat_act, move_type, float(dx / (MAX_DISP_PX * scale)), float(dy / (MAX_DISP_PX * scale)))
        return select_greedy_sparring_action(ent, opp)
    else:
        # Di luar Crosslower: jika tidak dikejar dan HP < 85% atau lawan masih buff, tunggu OOC regen!
        if ent.cell != opp.cell and (hp_ratio < 0.85 or agent_has_buff):
            dx = 488.0 - ent.x
            dy = 365.0 - ent.y
            if math.hypot(dx, dy) > 35.0:
                scale = max(1.0, math.hypot(dx, dy) / MAX_DISP_PX)
                return ActionSpec(combat_act, 1, float(dx / (MAX_DISP_PX * scale)), float(dy / (MAX_DISP_PX * scale)))
            return ActionSpec(combat_act, 0, 0.0, 0.0)
        return select_greedy_sparring_action(ent, opp)


def select_sparring_opponent_action(
    archetype_idx: int, ent: Entity, opp: Entity, strafe_dir: float = 1.0, colosseum_doors: bool = False
) -> ActionSpec:
    """Dispatcher lawan tanding berbasis archetype index (0..4)."""
    if archetype_idx == 4:
        return select_kiter5_door_action(ent, opp)

    if ent.cell != opp.cell:
        return select_greedy_sparring_action(ent, opp)

    if archetype_idx == 0:
        act = select_kiter1_action(ent, opp)
    elif archetype_idx == 1:
        act = select_kiter2_action(ent, opp)
    elif archetype_idx == 2:
        act = select_kiter3_action(ent, opp, strafe_dir)
    elif archetype_idx == 3:
        act = select_kiter4_action(ent, opp)
    else:
        act = select_greedy_sparring_action(ent, opp)

    if colosseum_doors and ent.cell == "Crosslower" and act.move_type > 0 and ent.y < 325.0 and act.target_dy < 0.0:
        return ActionSpec(act.combat_act, act.move_type, act.target_dx, 0.15)
    return act


# ==============================================================================
# ==============================================================================
# 3. TRAINING PIPELINE & PARAMETER CONFIGURATION
# ==============================================================================
# Parameter yang dapat diterima (via CLI flags maupun Environment Variables):
#   --matches / BB_MATCHES         : Target jumlah match selesai untuk menghentikan training (default: 500; 0 = gunakan --updates)
#   --kills / BB_TARGET_KILLS      : Target kill per match untuk menang (default: 10 kill)
#   --max-time / BB_MAX_MATCH_TIME : Batas durasi maksimum 1 match dalam detik (default: 1200.0s / 20 menit)
#   --updates / BB_UPDATES         : Batas maksimum iterasi PPO update (default: 5000 sebagai safety cap)
#   --envs / BB_NUM_ENVS           : Jumlah environment paralel (default: 16; minimal 4)
#   --rollout-steps / BB_ROLLOUT   : Jumlah step per rollout buffer sebelum PPO update (default: 128)
#   --chunk-len / BB_CHUNK_LEN     : Panjang sekuens BPTT GRU per chunk (default: 16)
#   --lr / BB_LR                   : Learning rate Adam optimizer (default: 3e-4)
#   --gamma / BB_GAMMA             : Discount factor GAE/PPO (default: 0.99)
#   --ent-coef / BB_ENT_COEF       : Koefisien entropy bonus untuk eksplorasi (default: 0.01)
#   --seed / BB_SEED               : Random seed (default: 0)

import argparse


def parse_train_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AQW Bludrut Brawl PPO Training Pipeline")
    parser.add_argument("--matches", type=int, default=int(os.environ.get("BB_MATCHES", 500)),
                        help="Target total match selesai (0 = hanya berhenti berdasarkan --updates)")
    parser.add_argument("--kills", type=int, default=int(os.environ.get("BB_TARGET_KILLS", 10)),
                        help="Target kill untuk memenangkan 1 match (default: 10)")
    parser.add_argument("--max-time", type=float, default=float(os.environ.get("BB_MAX_MATCH_TIME", 1200.0)),
                        help="Batas waktu maksimum per match dalam detik (default: 1200.0)")
    parser.add_argument("--updates", type=int, default=int(os.environ.get("BB_UPDATES", 5000)),
                        help="Batas maksimum PPO update iterations (default: 5000)")
    parser.add_argument("--envs", type=int, default=int(os.environ.get("BB_NUM_ENVS", 16)),
                        help="Jumlah environment paralel (default: 16)")
    parser.add_argument("--rollout-steps", type=int, default=int(os.environ.get("BB_ROLLOUT", 128)),
                        help="Jumlah step per rollout (default: 128)")
    parser.add_argument("--chunk-len", type=int, default=int(os.environ.get("BB_CHUNK_LEN", 16)),
                        help="Panjang chunk BPTT GRU (default: 16)")
    parser.add_argument("--lr", type=float, default=float(os.environ.get("BB_LR", 3e-4)),
                        help="Learning rate Adam (default: 3e-4)")
    parser.add_argument("--gamma", type=float, default=float(os.environ.get("BB_GAMMA", 0.99)),
                        help="Discount factor gamma (default: 0.99)")
    parser.add_argument("--ent-coef", type=float, default=float(os.environ.get("BB_ENT_COEF", 0.01)),
                        help="Entropy coefficient (default: 0.01)")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("BB_SEED", 0)),
                        help="Random seed (default: 0)")
    parser.add_argument("--colosseum", action="store_true",
                        default=bool(int(os.environ.get("BB_COLOSSEUM", "0"))),
                        help="Aktifkan Colosseum Mode (Mid spawn & respawn)")
    parser.add_argument("--colosseum-doors", action="store_true",
                        default=bool(int(os.environ.get("BB_COLOSSEUM_DOORS", "0"))),
                        help="Aktifkan pintu pada Colosseum Mode (Stage 2: Mid duel dengan pintu aktif)")
    parser.add_argument("--stage", type=int,
                        default=int(os.environ.get("BB_STAGE", "0")),
                        help="Curriculum Stage: 1 (Colosseum no doors), 2 (Colosseum doors active), 3 (Full map)")
    parser.add_argument("--warmstart", type=str,
                        default=os.environ.get("BB_WARMSTART", ""),
                        help="Path ke file .pt untuk warm-start training lokal")
    args, _ = parser.parse_known_args()
    return args


def evaluate_watchdog_probes(
    pol: EntityCompoundActorCritic, device: torch.device
) -> Tuple[float, int, float, float, float, float]:
    pol.eval()
    with torch.no_grad():
        # Probe 1: P(STAND | out-of-range, dx=550px > MELEE_RANGE_X=340px)
        p_env = BludrutBrawlEnv(seed=9999, target_kills=1, max_match_time=90.0, arena_colosseum=True, colosseum_doors=False)
        p_env.reset()
        p_env.p0.cell = "Crosslower"; p_env.p1.cell = "Crosslower"
        p_env.p0.x, p_env.p0.y = 200.0, 360.0; p_env.p1.x, p_env.p1.y = 750.0, 360.0
        c_m, m_m = compute_masks(p_env.p0, p_env.p1)
        t_o = torch.tensor(p_env._get_obs(p_env.p0, p_env.p1), dtype=torch.float32, device=device).view(1, 1, ACTOR_OBS_DIM)
        cm_t = torch.tensor(c_m, device=device).view(1, 1, 5)
        mm_t = torch.tensor(m_m, device=device).view(1, 1, 3)
        _, _, _, _, _, m_l, _ = pol.act_deterministic(t_o, torch.zeros(1, 1, pol.gru.hidden_size, device=device), cm_t, mm_t)
        probs = torch.softmax(m_l.squeeze(), dim=-1)
        p_stand = float(probs[0].item())

        # Probe 2: Kiter 1 Reaction Latency
        k_env = BludrutBrawlEnv(seed=1000, target_kills=1, max_match_time=90.0, arena_colosseum=True, colosseum_doors=False)
        k_env.reset()
        k_env.p0.cell = "Crosslower"; k_env.p1.cell = "Crosslower"
        k_env.p0.x, k_env.p0.y = 400.0, 360.0; k_env.p1.x, k_env.p1.y = 700.0, 360.0
        h_k = torch.zeros(1, 1, pol.gru.hidden_size, device=device)
        ret_step = None
        move_step = None
        for s in range(45):
            cm, mm = compute_masks(k_env.p0, k_env.p1)
            to = torch.tensor(k_env._get_obs(k_env.p0, k_env.p1), dtype=torch.float32, device=device).view(1, 1, ACTOR_OBS_DIM)
            cm_t = torch.tensor(cm, device=device).view(1, 1, 5)
            mm_t = torch.tensor(mm, device=device).view(1, 1, 3)
            ca, ma, da, ra, _, _, h_k = pol.act_deterministic(to, h_k, cm_t, mm_t)
            c_act = int(ca.item())
            m_act = int(ma.item())
            d_idx = int(da.item())
            r_scale = MOVE_DIST_SCALE[int(ra.item())]
            dx = DIR_DX[d_idx] * r_scale if m_act > 0 else 0.0
            dy = DIR_DY[d_idx] * r_scale if m_act > 0 else 0.0
            act0 = ActionSpec(c_act, m_act, dx, dy)
            act1 = select_sparring_opponent_action(0, k_env.p1, k_env.p0)
            is_retreating = (act1.move_type > 0) and (act1.target_dx * (k_env.p0.x - k_env.p1.x) < -0.1)
            if s > 5 and is_retreating and ret_step is None:
                ret_step = s
            if ret_step is not None and move_step is None and m_act > 0:
                move_step = s
            k_env.step(act0, act1)
        latency = (move_step - ret_step) if (move_step is not None and ret_step is not None) else -1

        # Probe 3: Cross-Cell Door Navigation (SP=100 & SP=20 masked + Upper-Map + SWF Corner-Block!)
        cross_cases = [
            ("Crosslower", 488.0, 400.0, "Crossupper", 488.0, 350.0),  # UP
            ("Crosslower", 488.0, 400.0, "Morale0A", 500.0, 350.0),    # LEFT-UP
            ("Crosslower", 488.0, 400.0, "Morale1A", 500.0, 350.0),    # RIGHT-UP
            ("Crosslower", 905.0, 315.0, "Morale1A", 500.0, 350.0),    # CORNER-AVOID (Uma screenshot!)
            ("Crossupper", 488.0, 350.0, "Resource1A", 488.0, 350.0),  # UPPER RIGHT-UP
            ("Crossupper", 488.0, 350.0, "Resource0A", 488.0, 350.0),  # UPPER LEFT-UP
            ("Captain0", 488.0, 350.0, "Crosslower", 488.0, 350.0),    # DOWN (exit Captain)
            ("Resource1B", 600.0, 350.0, "Crosslower", 488.0, 350.0),  # LEFT-UP (exit dead-end)
            ("Resource0B", 350.0, 350.0, "Crosslower", 488.0, 350.0),  # RIGHT-UP (exit dead-end)
        ]
        cc_stands_100, cc_stands_20, cc_aligns = [], [], []
        for c0, x0, y0, c1, x1, y1 in cross_cases:
            c_env = BludrutBrawlEnv(seed=999, target_kills=1, max_match_time=90.0, arena_colosseum=True, colosseum_doors=True)
            c_env.reset()
            c_env.p0.cell, c_env.p0.x, c_env.p0.y, c_env.p0.sp = c0, x0, y0, 100.0
            c_env.p1.cell, c_env.p1.x, c_env.p1.y = c1, x1, y1
            cm, mm = compute_masks(c_env.p0, c_env.p1)
            obs_np = c_env._get_obs(c_env.p0, c_env.p1)
            to = torch.tensor(obs_np, dtype=torch.float32, device=device).view(1, 1, ACTOR_OBS_DIM)
            _, _, da, _, _, ml, _ = pol.act_deterministic(
                to, torch.zeros(1, 1, pol.gru.hidden_size, device=device),
                torch.tensor(cm, device=device).view(1, 1, 5),
                torch.tensor(mm, device=device).view(1, 1, 3),
            )
            cc_stands_100.append(float(torch.softmax(ml.squeeze(), dim=-1)[0].item()))
            d_idx = int(da.item())
            tx, ty = float(obs_np[19]), float(obs_np[20])  # opp_door_dx, opp_door_dy
            tnorm = math.hypot(tx, ty)
            if tnorm > 1e-6:
                cc_aligns.append((DIR_DX[d_idx] * tx + DIR_DY[d_idx] * ty) / tnorm)

            # Uji ulang pada SP=20 (SPRINT di-mask -> cek apakah STAND > WALK!)
            c_env.p0.sp = 20.0
            cm2, mm2 = compute_masks(c_env.p0, c_env.p1)
            obs_np2 = c_env._get_obs(c_env.p0, c_env.p1)
            to2 = torch.tensor(obs_np2, dtype=torch.float32, device=device).view(1, 1, ACTOR_OBS_DIM)
            _, _, _, _, _, ml2, _ = pol.act_deterministic(
                to2, torch.zeros(1, 1, pol.gru.hidden_size, device=device),
                torch.tensor(cm2, device=device).view(1, 1, 5),
                torch.tensor(mm2, device=device).view(1, 1, 3),
            )
            cc_stands_20.append(float(torch.softmax(ml2.squeeze(), dim=-1)[0].item()))

        cc_p_stand = float(np.mean(cc_stands_100))
        cc_p_stand_lowsp = float(np.mean(cc_stands_20))
        door_align = float(np.mean(cc_aligns)) if cc_aligns else 0.0

        # Probe 4: Same-Cell Out-of-Range 4-Direction Chase Alignment (SP=20 -> anti catastrophic forgetting!)
        sc_aligns = []
        for mx, my, ox, oy in [
            (700.0, 350.0, 250.0, 350.0),  # Opp LEFT (-450, 0)
            (250.0, 350.0, 700.0, 350.0),  # Opp RIGHT (+450, 0)
            (500.0, 450.0, 500.0, 300.0),  # Opp UP (0, -150)
            (500.0, 280.0, 500.0, 430.0),  # Opp DOWN (0, +150)
        ]:
            s_env = BludrutBrawlEnv(seed=998, target_kills=1, max_match_time=90.0, arena_colosseum=True, colosseum_doors=True)
            s_env.reset()
            s_env.p0.cell = s_env.p1.cell = "Crosslower"
            s_env.p0.x, s_env.p0.y, s_env.p0.sp, s_env.p0.in_combat = mx, my, 20.0, True
            s_env.p1.x, s_env.p1.y = ox, oy
            cm, mm = compute_masks(s_env.p0, s_env.p1)
            obs_s = s_env._get_obs(s_env.p0, s_env.p1)
            to_s = torch.tensor(obs_s, dtype=torch.float32, device=device).view(1, 1, ACTOR_OBS_DIM)
            _, _, da_s, _, _, _, _ = pol.act_deterministic(
                to_s, torch.zeros(1, 1, pol.gru.hidden_size, device=device),
                torch.tensor(cm, device=device).view(1, 1, 5),
                torch.tensor(mm, device=device).view(1, 1, 3),
            )
            di = int(da_s.item())
            vx, vy = ox - mx, oy - my
            vn = math.hypot(vx, vy)
            sc_aligns.append((DIR_DX[di] * vx + DIR_DY[di] * vy) / max(1e-6, vn))
        chase_align = float(np.mean(sc_aligns))

    pol.train()
    return p_stand, latency, cc_p_stand, cc_p_stand_lowsp, door_align, chase_align


def evaluate_deterministic_kiters(
    pol: EntityCompoundActorCritic,
    device: torch.device,
    n_matches: int = 20,
    base_seed: int = 7000,
    colosseum_doors: bool = False,
    full_map: bool = False,
) -> List[float]:
    """
    Evaluasi deterministik ter-batch & simetris Dual-Side (50% Blue p0 + 50% Red p1)
    agar seleksi model terbaik bebas bias kiri-kanan!
    """
    pol.eval()
    n_kiters = 5 if (colosseum_doors or full_map) else 4
    total_envs = n_kiters * n_matches
    eval_envs: List[BludrutBrawlEnv] = []
    k_ids: List[int] = []
    agent_sides: List[int] = []
    max_t = 150.0 if full_map else 90.0
    max_steps = int(max_t / 0.10)

    for k_id in range(n_kiters):
        for m in range(n_matches):
            e = BludrutBrawlEnv(
                seed=base_seed + k_id * 100 + m,
                target_kills=1,
                max_match_time=max_t,
                arena_colosseum=(not full_map),
                colosseum_doors=(colosseum_doors and not full_map),
            )
            e.reset()
            eval_envs.append(e)
            k_ids.append(k_id)
            agent_sides.append(0 if m < (n_matches // 2) else 1)

    alive_mask = [True] * total_envs
    strafe_dirs = [1.0] * total_envs
    cell_counts: Dict[str, int] = {}
    door_crossings = 0
    h = torch.zeros(1, total_envs, pol.gru.hidden_size, device=device)

    with torch.no_grad():
        for _ in range(max_steps):
            active_idx = [idx for idx, act in enumerate(alive_mask) if act]
            if not active_idx:
                break
            obs_batch = np.array(
                [
                    eval_envs[i]._get_obs(eval_envs[i].p0, eval_envs[i].p1)
                    if agent_sides[i] == 0
                    else eval_envs[i]._get_obs(eval_envs[i].p1, eval_envs[i].p0)
                    for i in active_idx
                ],
                dtype=np.float32,
            )
            masks = [
                compute_masks(eval_envs[i].p0, eval_envs[i].p1)
                if agent_sides[i] == 0
                else compute_masks(eval_envs[i].p1, eval_envs[i].p0)
                for i in active_idx
            ]
            cm_batch = np.array([m[0] for m in masks], dtype=bool)
            mm_batch = np.array([m[1] for m in masks], dtype=bool)

            idx_t = torch.tensor(active_idx, dtype=torch.long, device=device)
            to = torch.tensor(obs_batch, dtype=torch.float32, device=device).unsqueeze(1)
            cm_t = torch.tensor(cm_batch, dtype=torch.bool, device=device).unsqueeze(1)
            mm_t = torch.tensor(mm_batch, dtype=torch.bool, device=device).unsqueeze(1)
            ca, ma, da, ra, _, _, h_sub = pol.act_deterministic(to, h[:, idx_t, :], cm_t, mm_t)
            h[:, idx_t, :] = h_sub

            ca_np = ca.squeeze(1).cpu().numpy()
            ma_np = ma.squeeze(1).cpu().numpy()
            da_np = da.squeeze(1).cpu().numpy()
            ra_np = ra.squeeze(1).cpu().numpy()

            for pos, env_i in enumerate(active_idx):
                e = eval_envs[env_i]
                k_id = k_ids[env_i]
                side = agent_sides[env_i]
                m_act = int(ma_np[pos])
                d_idx = int(da_np[pos])
                r_scale = MOVE_DIST_SCALE[int(ra_np[pos])]
                agent_act = ActionSpec(
                    int(ca_np[pos]),
                    m_act,
                    DIR_DX[d_idx] * r_scale if m_act > 0 else 0.0,
                    DIR_DY[d_idx] * r_scale if m_act > 0 else 0.0,
                )
                opp_ent = e.p1 if side == 0 else e.p0
                me_ent = e.p0 if side == 0 else e.p1
                if k_id == 2:
                    if opp_ent.y >= 420.0:
                        strafe_dirs[env_i] = -1.0
                    elif opp_ent.y <= (325.0 if (colosseum_doors or full_map) else 280.0):
                        strafe_dirs[env_i] = 1.0
                opp_act = select_sparring_opponent_action(
                    k_id, opp_ent, me_ent, strafe_dir=strafe_dirs[env_i], colosseum_doors=(colosseum_doors or full_map)
                )
                prev_cell = me_ent.cell
                if side == 0:
                    _, _, done, _ = e.step(agent_act, opp_act)
                else:
                    _, _, done, _ = e.step(opp_act, agent_act)
                cell_counts[me_ent.cell] = cell_counts.get(me_ent.cell, 0) + 1
                if me_ent.cell != prev_cell:
                    door_crossings += 1
                if done:
                    alive_mask[env_i] = False

    if colosseum_doors or full_map:
        total_ticks = max(1, sum(cell_counts.values()))
        top_cells = sorted(cell_counts.items(), key=lambda kv: -kv[1])[:4]
        cells_str = " | ".join([f"{c}:{cnt / total_ticks * 100:.1f}%" for c, cnt in top_cells])
        print(f"   ↳ [NAV TRACE] Doors/match: {door_crossings / float(total_envs):.2f} | Cells: {cells_str}")

    wrs: List[float] = []
    for k_id in range(n_kiters):
        wins = sum(
            1
            for i in range(k_id * n_matches, (k_id + 1) * n_matches)
            if (eval_envs[i].p0_kills > eval_envs[i].p1_kills if agent_sides[i] == 0 else eval_envs[i].p1_kills > eval_envs[i].p0_kills)
        )
        wrs.append(wins / float(n_matches))
    return wrs


def train():
    args = parse_train_args()
    NUM_ENVS = max(4, args.envs)
    COLOSSEUM_MODE = args.colosseum or (args.stage in (1, 2))
    COLOSSEUM_DOORS = args.colosseum_doors or (args.stage == 2)
    # Stage 1 (no doors): 75% sparring vs Kiters (37.5% Blue + 37.5% Red), 25% Self-Play/League
    # Stage 2/3 (doors active / full map): 50% sparring (25% Blue + 25% Red, k1..k5 termasuk OOC Door-Kiter),
    #                                      25% League Fictitious Self-Play, 25% Live Self-Play
    if COLOSSEUM_MODE and not COLOSSEUM_DOORS:
        n_quarter = max(1, (NUM_ENVS * 3) // 8)
    else:
        n_quarter = max(1, NUM_ENVS // 4)
    n_league_end = min(NUM_ENVS, 2 * n_quarter + max(0, (NUM_ENVS - 2 * n_quarter) // 2))
    STREAM_MAP: List[Tuple[int, int]] = (
        [(i, 0) for i in range(0, n_quarter)]
        + [(i, 1) for i in range(n_quarter, 2 * n_quarter)]
        + [(i, 0) for i in range(2 * n_quarter, n_league_end)]
        + [(i, 0) for i in range(n_league_end, NUM_ENVS)]
        + [(i, 1) for i in range(n_league_end, NUM_ENVS)]
    )
    NUM_STREAMS = len(STREAM_MAP)
    STREAM_IDX_LOOKUP: Dict[Tuple[int, int], int] = {
        pair: idx for idx, pair in enumerate(STREAM_MAP)
    }

    ROLLOUT_STEPS = args.rollout_steps
    CHUNK_LEN = args.chunk_len
    TARGET_MATCHES = args.matches
    TOTAL_UPDATES = args.updates
    LR = args.lr
    GAMMA = args.gamma
    GAE_LAMBDA = 0.95
    CLIP_COEF = 0.2
    ENT_COEF = args.ent_coef
    VF_COEF = 0.5
    MAX_GRAD_NORM = 0.5
    TARGET_KL = 0.03
    UPDATE_EPOCHS = 4
    TARGET_KILLS = args.kills
    if COLOSSEUM_MODE and args.max_time == 1200.0:
        MAX_MATCH_TIME = 300.0
    else:
        MAX_MATCH_TIME = args.max_time
    HIDDEN = 128
    assert ROLLOUT_STEPS % CHUNK_LEN == 0

    SEED = args.seed
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR = Path("/kaggle/working/weights") if os.path.exists("/kaggle/working") else (CUR_DIR / "weights")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    envs = [
        BludrutBrawlEnv(
            seed=42 + SEED + i,
            target_kills=TARGET_KILLS,
            max_match_time=MAX_MATCH_TIME,
            arena_colosseum=COLOSSEUM_MODE,
            colosseum_doors=COLOSSEUM_DOORS,
        )
        for i in range(NUM_ENVS)
    ]
    policy = EntityCompoundActorCritic(hidden_dim=HIDDEN).to(DEVICE)

    # Clean-Slate Initialization (Orthogonal Init dari nol; warmstart hanya jika eksplisit diberikan & cocok)
    loaded_warmstart = False
    if args.warmstart and Path(args.warmstart).is_file():
        try:
            ckpt = torch.load(args.warmstart, map_location=DEVICE, weights_only=False)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            load_warmstart_compatible(policy, sd)
            print(f"[✓] Warm-start initialized from file: {args.warmstart}")
            loaded_warmstart = True
        except Exception as e:
            print(f"[!] Info: File warm-start dilewati (mulai bersih dari Orthogonal Init): {e}")
    elif "BASE_WEIGHTS_B64" in globals() and globals()["BASE_WEIGHTS_B64"].strip():
        try:
            w_bytes = base64.b64decode(globals()["BASE_WEIGHTS_B64"].strip())
            ckpt = torch.load(io.BytesIO(w_bytes), map_location=DEVICE, weights_only=False)
            sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            load_warmstart_compatible(policy, sd)
            print(f"[✓] Warm-start initialized from embedded weights ({len(w_bytes):,} bytes).")
            loaded_warmstart = True
        except Exception as e:
            print(f"[!] Info: Embedded warm-start dilewati (mulai bersih dari Orthogonal Init): {e}")

    if not loaded_warmstart:
        print("[✓] Clean-Slate Training initialized from scratch (Orthogonal Init, Discrete 16-Dir Entity-Set).")

    optimizer = optim.Adam(policy.parameters(), lr=LR, eps=1e-5)

    obs_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS, ACTOR_OBS_DIM), device=DEVICE)
    critic_obs_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS, CRITIC_OBS_DIM), device=DEVICE)
    c_act_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), dtype=torch.long, device=DEVICE)
    m_act_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), dtype=torch.long, device=DEVICE)
    dir_act_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), dtype=torch.long, device=DEVICE)
    dist_act_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), dtype=torch.long, device=DEVICE)
    c_mask_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS, 5), dtype=torch.bool, device=DEVICE)
    m_mask_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS, 3), dtype=torch.bool, device=DEVICE)
    logprob_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), device=DEVICE)
    rew_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), device=DEVICE)
    done_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), device=DEVICE)
    val_buf = torch.zeros((ROLLOUT_STEPS, NUM_STREAMS), device=DEVICE)
    h_buf = torch.zeros((ROLLOUT_STEPS, 1, NUM_STREAMS, HIDDEN), device=DEVICE)

    env_init_obs = [env.reset() for env in envs]
    init_stream_obs = [env_init_obs[env_i][side] for (env_i, side) in STREAM_MAP]
    init_stream_cobs = [
        envs[env_i]._get_critic_obs(envs[env_i].p0, envs[env_i].p1)
        if side == 0
        else envs[env_i]._get_critic_obs(envs[env_i].p1, envs[env_i].p0)
        for (env_i, side) in STREAM_MAP
    ]
    next_obs = torch.tensor(np.array(init_stream_obs), dtype=torch.float32, device=DEVICE)
    next_critic_obs = torch.tensor(np.array(init_stream_cobs), dtype=torch.float32, device=DEVICE)
    next_done = torch.zeros(NUM_STREAMS, device=DEVICE)
    next_h = torch.zeros(1, NUM_STREAMS, HIDDEN, device=DEVICE)

    ep_ret = np.zeros(NUM_STREAMS, dtype=np.float64)
    ep_len = np.zeros(NUM_STREAMS, dtype=np.int64)
    recent_ret: deque = deque(maxlen=100)
    recent_len: deque = deque(maxlen=100)
    recent_win: deque = deque(maxlen=100)
    recent_trunc: deque = deque(maxlen=100)
    n_kiters = 5 if (COLOSSEUM_DOORS or not COLOSSEUM_MODE) else 4
    kiter_wins: Dict[int, deque] = {k: deque(maxlen=50) for k in range(n_kiters)}
    env_kiter_idx: List[int] = [i % n_kiters for i in range(NUM_ENVS)]
    kiter3_strafe_dir: Dict[int, float] = {i: 1.0 for i in range(NUM_ENVS)}

    def sample_pfsp_kiter() -> int:
        if rng.random() >= 0.5 and all(len(kiter_wins[k]) >= 8 for k in range(n_kiters)):
            weights = np.array(
                [(1.0 - float(np.mean(kiter_wins[k]))) ** 2 + 0.15 for k in range(n_kiters)],
                dtype=np.float64,
            )
            probs = weights / weights.sum()
            return int(rng.choice(n_kiters, p=probs))
        return int(rng.integers(0, n_kiters))

    league_pool: List[EntityCompoundActorCritic] = []
    if loaded_warmstart:
        seed_snap = EntityCompoundActorCritic(hidden_dim=HIDDEN).to(DEVICE)
        seed_snap.load_state_dict({k: v.clone() for k, v in policy.state_dict().items()})
        seed_snap.eval()
        for p in seed_snap.parameters():
            p.requires_grad = False
        league_pool.append(seed_snap)
        print("[✓] League Pool seeded with initial warm-start champion snapshot.")
    league_opp_idx: Dict[int, int] = {i: 0 for i in range(2 * n_quarter, n_league_end)}
    league_h: Dict[int, torch.Tensor] = {
        i: torch.zeros(1, 1, HIDDEN, device=DEVICE) for i in range(2 * n_quarter, n_league_end)
    }

    start_time = time.time()
    total_steps = 0
    completed_matches = 0
    best_score = -float("inf")
    best_state: Optional[Dict[str, Any]] = None
    fallback_best_score = -float("inf")
    fallback_best_state: Optional[Dict[str, Any]] = None

    print("======================================================================")
    if COLOSSEUM_MODE and not COLOSSEUM_DOORS:
        mode_str = "STAGE 1: COLOSSEUM MID DUEL (NO DOORS)"
    elif COLOSSEUM_MODE and COLOSSEUM_DOORS:
        mode_str = "STAGE 2: COLOSSEUM MID DUEL (DOORS ACTIVE)"
    else:
        mode_str = "STAGE 3: FULL BLUDRUT MAP DUAL-SIDE & SELF-PLAY"
    print(f" [{mode_str}] Multi-Head PPO Compound Policy")
    print(f" Device: {DEVICE} | Envs: {NUM_ENVS} (Streams: {NUM_STREAMS}) | Target Kills: {TARGET_KILLS}")
    print(f" Target Matches: {TARGET_MATCHES if TARGET_MATCHES > 0 else 'Unlimited'} | Max Updates: {TOTAL_UPDATES} | Max Time: {MAX_MATCH_TIME}s")
    print(f" Target Output Directory: {OUT_DIR}")
    print("======================================================================\n")

    for update in range(1, TOTAL_UPDATES + 1):
        if TARGET_MATCHES > 0:
            prog = min(0.95, completed_matches / max(1, TARGET_MATCHES))
            frac = 1.0 - prog
        else:
            frac = 1.0 - (update - 1.0) / TOTAL_UPDATES
        optimizer.param_groups[0]["lr"] = max(1e-5, frac * LR)

        policy.eval()
        for step in range(ROLLOUT_STEPS):
            total_steps += NUM_ENVS
            obs_buf[step] = next_obs
            critic_obs_buf[step] = next_critic_obs
            done_buf[step] = next_done
            h_buf[step] = next_h

            masks = [
                compute_masks(envs[env_i].p0, envs[env_i].p1)
                if side == 0
                else compute_masks(envs[env_i].p1, envs[env_i].p0)
                for (env_i, side) in STREAM_MAP
            ]
            c_masks = torch.tensor(np.array([m[0] for m in masks]), dtype=torch.bool, device=DEVICE)
            m_masks = torch.tensor(np.array([m[1] for m in masks]), dtype=torch.bool, device=DEVICE)
            c_mask_buf[step] = c_masks
            m_mask_buf[step] = m_masks

            with torch.no_grad():
                c_act, m_act, dir_act, dist_act, logp, _, val, next_h = policy.get_action_and_value(
                    next_obs.unsqueeze(1), next_h, c_masks, m_masks,
                    critic_obs=next_critic_obs.unsqueeze(1),
                )

            c_act_buf[step] = c_act
            m_act_buf[step] = m_act
            dir_act_buf[step] = dir_act
            dist_act_buf[step] = dist_act
            logprob_buf[step] = logp
            val_buf[step] = val

            c_np = c_act.cpu().numpy()
            m_np = m_act.cpu().numpy()
            d_np = dir_act.cpu().numpy()
            r_np = dist_act.cpu().numpy()

            def build_stream_act(s_idx: int) -> ActionSpec:
                m_val = int(m_np[s_idx])
                d_idx = int(d_np[s_idx])
                r_scale = MOVE_DIST_SCALE[int(r_np[s_idx])]
                return ActionSpec(
                    combat_act=int(c_np[s_idx]),
                    move_type=m_val,
                    target_dx=DIR_DX[d_idx] * r_scale if m_val > 0 else 0.0,
                    target_dy=DIR_DY[d_idx] * r_scale if m_val > 0 else 0.0,
                )

            def build_sparring_opponent_act(env_idx: int, me_ent: Entity, opp_ent: Entity) -> ActionSpec:
                k_idx = env_kiter_idx[env_idx]
                if k_idx == 2:
                    if me_ent.y >= 420.0:
                        kiter3_strafe_dir[env_idx] = -1.0
                    elif me_ent.y <= (325.0 if COLOSSEUM_DOORS else 280.0):
                        kiter3_strafe_dir[env_idx] = 1.0
                    cur_dir = kiter3_strafe_dir[env_idx]
                else:
                    cur_dir = 1.0

                g = select_sparring_opponent_action(
                    k_idx, me_ent, opp_ent, strafe_dir=cur_dir, colosseum_doors=COLOSSEUM_DOORS
                )
                if g.move_type == 0:
                    return g
                return ActionSpec(
                    combat_act=g.combat_act,
                    move_type=g.move_type,
                    target_dx=float(np.clip(g.target_dx + rng.normal(0.0, 0.02), -1.0, 1.0)),
                    target_dy=float(np.clip(g.target_dy + rng.normal(0.0, 0.02), -1.0, 1.0)),
                )

            step_rewards = [0.0] * NUM_STREAMS
            step_dones = [0.0] * NUM_STREAMS
            next_obs_list: List[Optional[np.ndarray]] = [None] * NUM_STREAMS
            reset_stream_idx: List[int] = []

            for i, env in enumerate(envs):
                if i < n_quarter:
                    # Agent (Blue p0) vs Sparring Kiter (Red p1)
                    s0 = STREAM_IDX_LOOKUP[(i, 0)]
                    act0 = build_stream_act(s0)
                    act1 = build_sparring_opponent_act(i, env.p1, env.p0)
                    (o0, _), (r0, _), done, info = env.step(act0, act1)
                    if done:
                        completed_matches += 1
                        o0, _ = env.reset()
                        is_win = 1.0 if info["p0_kills"] > info["p1_kills"] else 0.0
                        recent_win.append(is_win)
                        kiter_wins[env_kiter_idx[i]].append(is_win)
                        env_kiter_idx[i] = sample_pfsp_kiter()
                        recent_trunc.append(1.0 if info["match_time"] >= env.max_match_time else 0.0)
                    ep_ret[s0] += r0
                    ep_len[s0] += 1
                    if done:
                        recent_ret.append(ep_ret[s0])
                        recent_len.append(ep_len[s0])
                        ep_ret[s0] = 0.0
                        ep_len[s0] = 0
                        reset_stream_idx.append(s0)
                    step_rewards[s0] = r0
                    step_dones[s0] = 1.0 if done else 0.0
                    next_obs_list[s0] = o0

                elif i < 2 * n_quarter:
                    # Sparring Kiter (Blue p0) vs Agent (Red p1)
                    s1 = STREAM_IDX_LOOKUP[(i, 1)]
                    act0 = build_sparring_opponent_act(i, env.p0, env.p1)
                    act1 = build_stream_act(s1)
                    (_, o1), (_, r1), done, info = env.step(act0, act1)
                    if done:
                        completed_matches += 1
                        _, o1 = env.reset()
                        is_win = 1.0 if info["p1_kills"] > info["p0_kills"] else 0.0
                        recent_win.append(is_win)
                        kiter_wins[env_kiter_idx[i]].append(is_win)
                        env_kiter_idx[i] = sample_pfsp_kiter()
                        recent_trunc.append(1.0 if info["match_time"] >= env.max_match_time else 0.0)
                    ep_ret[s1] += r1
                    ep_len[s1] += 1
                    if done:
                        recent_ret.append(ep_ret[s1])
                        recent_len.append(ep_len[s1])
                        ep_ret[s1] = 0.0
                        ep_len[s1] = 0
                        reset_stream_idx.append(s1)
                    step_rewards[s1] = r1
                    step_dones[s1] = 1.0 if done else 0.0
                    next_obs_list[s1] = o1

                elif i < n_league_end:
                    # Fictitious Self-Play: Agent (Blue p0) vs Past-Checkpoint League Opponent (Red p1)
                    s0 = STREAM_IDX_LOOKUP[(i, 0)]
                    act0 = build_stream_act(s0)
                    opp_pol = league_pool[league_opp_idx[i] % len(league_pool)] if league_pool else policy
                    cm1, mm1 = compute_masks(env.p1, env.p0)
                    with torch.no_grad():
                        o1_t = torch.tensor(env._get_obs(env.p1, env.p0), dtype=torch.float32, device=DEVICE).view(1, 1, ACTOR_OBS_DIM)
                        ca1, ma1, da1, ra1, _, _, league_h[i] = opp_pol.act_deterministic(
                            o1_t, league_h[i],
                            torch.tensor(cm1, device=DEVICE).view(1, 1, 5),
                            torch.tensor(mm1, device=DEVICE).view(1, 1, 3),
                        )
                    m1_val = int(ma1.item())
                    d1_idx = int(da1.item())
                    r1_scale = MOVE_DIST_SCALE[int(ra1.item())]
                    act1 = ActionSpec(
                        int(ca1.item()),
                        m1_val,
                        DIR_DX[d1_idx] * r1_scale if m1_val > 0 else 0.0,
                        DIR_DY[d1_idx] * r1_scale if m1_val > 0 else 0.0,
                    )
                    (o0, _), (r0, _), done, info = env.step(act0, act1)
                    if done:
                        completed_matches += 1
                        o0, _ = env.reset()
                        league_h[i].zero_()
                        if league_pool:
                            league_opp_idx[i] = int(rng.integers(0, len(league_pool)))
                        recent_trunc.append(1.0 if info["match_time"] >= env.max_match_time else 0.0)
                    ep_ret[s0] += r0
                    ep_len[s0] += 1
                    if done:
                        recent_ret.append(ep_ret[s0])
                        recent_len.append(ep_len[s0])
                        ep_ret[s0] = 0.0
                        ep_len[s0] = 0.0
                        reset_stream_idx.append(s0)
                    step_rewards[s0] = r0
                    step_dones[s0] = 1.0 if done else 0.0
                    next_obs_list[s0] = o0

                else:
                    # Self-Play: Agent (Blue p0) vs Agent (Red p1)
                    s0 = STREAM_IDX_LOOKUP[(i, 0)]
                    s1 = STREAM_IDX_LOOKUP[(i, 1)]
                    act0 = build_stream_act(s0)
                    act1 = build_stream_act(s1)
                    (o0, o1), (r0, r1), done, info = env.step(act0, act1)
                    if done:
                        completed_matches += 1
                        o0, o1 = env.reset()
                        recent_trunc.append(1.0 if info["match_time"] >= env.max_match_time else 0.0)
                    for s_idx, r_val, o_val in ((s0, r0, o0), (s1, r1, o1)):
                        ep_ret[s_idx] += r_val
                        ep_len[s_idx] += 1
                        if done:
                            recent_ret.append(ep_ret[s_idx])
                            recent_len.append(ep_len[s_idx])
                            ep_ret[s_idx] = 0.0
                            ep_len[s_idx] = 0
                            reset_stream_idx.append(s_idx)
                        step_rewards[s_idx] = r_val
                        step_dones[s_idx] = 1.0 if done else 0.0
                        next_obs_list[s_idx] = o_val

            if reset_stream_idx:
                next_h[:, reset_stream_idx, :] = 0.0

            rew_buf[step] = torch.tensor(step_rewards, dtype=torch.float32, device=DEVICE) * 0.1
            next_obs = torch.tensor(np.array(next_obs_list), dtype=torch.float32, device=DEVICE)
            next_critic_obs = torch.tensor(
                np.array([
                    envs[env_i]._get_critic_obs(envs[env_i].p0, envs[env_i].p1)
                    if side == 0
                    else envs[env_i]._get_critic_obs(envs[env_i].p1, envs[env_i].p0)
                    for (env_i, side) in STREAM_MAP
                ]),
                dtype=torch.float32,
                device=DEVICE,
            )
            next_done = torch.tensor(step_dones, dtype=torch.float32, device=DEVICE)

        # ---------------------------------------------------------- GAE
        with torch.no_grad():
            next_val = policy.critic(next_critic_obs).view(-1)

        advantages = torch.zeros_like(rew_buf)
        lastgaelam = 0.0
        for t in reversed(range(ROLLOUT_STEPS)):
            if t == ROLLOUT_STEPS - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_val
            else:
                nextnonterminal = 1.0 - done_buf[t + 1]
                nextvalues = val_buf[t + 1]
            delta = rew_buf[t] + GAMMA * nextvalues * nextnonterminal - val_buf[t]
            advantages[t] = lastgaelam = delta + GAMMA * GAE_LAMBDA * nextnonterminal * lastgaelam
        returns = advantages + val_buf

        # ----------------------------------------------- batch -> chunks
        policy.train()
        n_chunks = ROLLOUT_STEPS // CHUNK_LEN
        total_chunks = n_chunks * NUM_STREAMS

        def to_chunks(x: torch.Tensor) -> torch.Tensor:
            tail = x.shape[2:]
            x = x.view(n_chunks, CHUNK_LEN, NUM_STREAMS, *tail)
            perm = (0, 2, 1) + tuple(range(3, 3 + len(tail)))
            return x.permute(*perm).reshape(total_chunks, CHUNK_LEN, *tail)

        b_obs = to_chunks(obs_buf)
        b_cobs = to_chunks(critic_obs_buf)
        b_c_act = to_chunks(c_act_buf)
        b_m_act = to_chunks(m_act_buf)
        b_dir_act = to_chunks(dir_act_buf)
        b_dist_act = to_chunks(dist_act_buf)
        b_c_mask = to_chunks(c_mask_buf)
        b_m_mask = to_chunks(m_mask_buf)
        b_logp = to_chunks(logprob_buf)
        b_adv = to_chunks(advantages)
        b_ret = to_chunks(returns)
        b_done = to_chunks(done_buf)
        b_hin = h_buf[0::CHUNK_LEN].permute(1, 0, 2, 3).reshape(1, total_chunks, HIDDEN)

        chunk_indices = np.arange(total_chunks)
        minibatch_chunks = max(1, total_chunks // 4)

        cur_ent_coef = max(0.001, ENT_COEF * frac)

        pg_l = v_l = ent_l = kl_l = clipf = 0.0
        n_mb = 0
        for _ in range(UPDATE_EPOCHS):
            rng.shuffle(chunk_indices)
            epoch_kl = 0.0
            epoch_mb = 0
            for start in range(0, total_chunks, minibatch_chunks):
                mb = torch.as_tensor(chunk_indices[start:start + minibatch_chunks],
                                     dtype=torch.long, device=DEVICE)

                _, _, _, _, new_logp, entropy, v_pred, _ = policy.get_action_and_value(
                    b_obs[mb],
                    b_hin[:, mb, :].contiguous(),
                    b_c_mask[mb],
                    b_m_mask[mb],
                    b_c_act[mb],
                    b_m_act[mb],
                    b_dir_act[mb],
                    b_dist_act[mb],
                    dones=b_done[mb],
                    critic_obs=b_cobs[mb],
                )

                logratio = new_logp - b_logp[mb]
                ratio = torch.exp(logratio)

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1.0 - CLIP_COEF, 1.0 + CLIP_COEF)
                ).mean()
                v_loss = nn.functional.huber_loss(v_pred, b_ret[mb], delta=1.0)
                loss = pg_loss - cur_ent_coef * entropy.mean() + VF_COEF * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()
                    pg_l += pg_loss.item()
                    v_l += v_loss.item()
                    ent_l += entropy.mean().item()
                    kl_l += approx_kl
                    clipf += ((ratio - 1.0).abs() > CLIP_COEF).float().mean().item()
                    n_mb += 1
                    epoch_kl += approx_kl
                    epoch_mb += 1
            if epoch_kl / max(1, epoch_mb) > TARGET_KL:
                break

        if update % 10 == 0 or update == 1 or (TARGET_MATCHES > 0 and completed_matches >= TARGET_MATCHES):
            mret = float(np.mean(recent_ret)) if recent_ret else float("nan")
            mlen = float(np.mean(recent_len)) if recent_len else float("nan")
            wr = float(np.mean(recent_win)) if recent_win else float("nan")
            tr = float(np.mean(recent_trunc)) if recent_trunc else float("nan")
            sps = total_steps / max(1e-6, time.time() - start_time)
            match_str = f"{completed_matches}/{TARGET_MATCHES}" if TARGET_MATCHES > 0 else f"{completed_matches}"
            kw_strs = [
                f"k{k+1}:{np.mean(kiter_wins[k]):.2f}" if len(kiter_wins[k]) > 0 else f"k{k+1}:--"
                for k in range(n_kiters)
            ]
            kw_summary = " ".join(kw_strs)
            print(
                f"[Update {update:04d} | Matches: {match_str}] Steps: {total_steps:,} ({sps:,.0f}/s) | "
                f"EpRet: {mret:.3f} | EpLen: {mlen:.0f} | WinRate: {wr:.2f} [{kw_summary}] | Trunc: {tr:.2f} | "
                f"pg: {pg_l / n_mb:.4f} | v: {v_l / n_mb:.4f} | ent: {ent_l / n_mb:.3f} | "
                f"kl: {kl_l / n_mb:.4f} | clipfrac: {clipf / n_mb:.3f}"
            )
            p_stand, lat, cc_stand, cc_stand_lowsp, door_align, chase_align = evaluate_watchdog_probes(policy, DEVICE)
            print(
                f"   ↳ [WATCHDOG] OOR P(ST): {p_stand:.3f} | Lat: {lat} | "
                f"CC P(ST) SP100/SP20: {cc_stand:.3f}/{cc_stand_lowsp:.3f} | "
                f"DoorAlign: {door_align:+.2f} | SameCellAlign: {chase_align:+.2f}"
            )

            # Deterministic Dual-Side EvalCallback setiap 50 update atau di akhir training (Stage 1, 2, & 3!)
            if update % 50 == 0 or (TARGET_MATCHES > 0 and completed_matches >= TARGET_MATCHES):
                det_wrs = evaluate_deterministic_kiters(
                    policy,
                    DEVICE,
                    n_matches=20,
                    colosseum_doors=COLOSSEUM_DOORS,
                    full_map=(not COLOSSEUM_MODE),
                )
                det_min = min(det_wrs)
                det_mean = float(np.mean(det_wrs))
                det_str = " ".join([f"k{k+1}:{det_wrs[k]:.2f}" for k in range(len(det_wrs))])
                print(f"   ↳ [DET EVAL Dual-Side] Mean: {det_mean*100:.1f}% | Min: {det_min*100:.1f}% [{det_str}]")
                current_score = (0.5 * det_min + 0.5 * det_mean) * 100.0
                if current_score > fallback_best_score:
                    fallback_best_score = current_score
                    fallback_best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}

                # Watchdog Health Gate: hanya terima NEW BEST jika bebas freeze SP<50, Lat>=0, & DoorAlign kuat!
                watchdog_healthy = (cc_stand_lowsp < 0.28) and (lat >= 0) and (door_align >= 0.75)
                if watchdog_healthy and current_score > best_score:
                    best_score = current_score
                    best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}
                    torch.save(best_state, OUT_DIR / "bludrut_ppo_warrior_best.pt")
                    print(
                        f"   ★ [NEW BEST DET MODEL! (Gated)] Score: {best_score:.2f} "
                        f"(Min: {det_min*100:.1f}%, Mean: {det_mean*100:.1f}% | CC_SP20: {cc_stand_lowsp:.3f}, DoorAl: {door_align:+.2f})"
                    )
                    snap = EntityCompoundActorCritic(hidden_dim=HIDDEN).to(DEVICE)
                    snap.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
                    snap.eval()
                    for p in snap.parameters():
                        p.requires_grad = False
                    league_pool.append(snap)
                    if len(league_pool) > 8:
                        league_pool.pop(0)
                elif not watchdog_healthy and current_score > best_score:
                    print(
                        f"   ↳ [GATE SKIPPED] Score {current_score:.2f} dilewati (CC_SP20={cc_stand_lowsp:.3f}, Lat={lat}, DoorAl={door_align:+.2f})"
                    )

            if COLOSSEUM_MODE and len(recent_win) >= 50 and wr >= 0.75:
                tag = "stage2" if COLOSSEUM_DOORS else "stage1"
                champ_pt = OUT_DIR / f"{tag}_colosseum_champion.pt"
                torch.save(policy.state_dict(), champ_pt)
                print(f"   ★ [{tag.upper()} MILESTONE!] WinRate vs Kiters: {wr*100:.1f}% >= 75% | Checkpoint: {champ_pt.name}")

        if update % 20 == 0:
            torch.save(policy.state_dict(), OUT_DIR / "bludrut_ppo_warrior_ckpt.pt")

        if TARGET_MATCHES > 0 and completed_matches >= TARGET_MATCHES:
            print(f"\n[✓] Target {TARGET_MATCHES} matches tercapai ({completed_matches} matches selesai pada update {update}).")
            break

    # 1. Simpan Checkpoint PyTorch (Gunakan gated best_state; fallback jika belum ada yang lolos gate)
    save_state = best_state if best_state is not None else (fallback_best_state if fallback_best_state is not None else policy.state_dict())
    pt_path = OUT_DIR / "bludrut_ppo_warrior.pt"
    torch.save(save_state, pt_path)
    if best_state is not None:
        print(f"\n[✓] Checkpoint saved: {pt_path} (Using Best Model Score: {best_score:.2f})")
    else:
        print(f"\n[✓] Checkpoint saved: {pt_path}")

    # 2. Export ke TypeScript Module
    ts_path = OUT_DIR / "weights.ts"
    state = save_state

    with open(ts_path, "w") as f:
        f.write("/**\n")
        f.write(" * @file weights.ts\n")
        f.write(" * Auto-generated by sim/train_kaggle_bundle.py\n")
        f.write(" * Pure weight matrices for native in-memory inference\n")
        f.write(" */\n\n")
        f.write("export const WEIGHTS: Record<string, any> = {\n")
        for k, v in state.items():
            arr = v.cpu().numpy().tolist()
            f.write(f'  "{k}": {arr},\n')
        f.write("};\n")

    if os.path.exists("/kaggle/working") and OUT_DIR != Path("/kaggle/working"):
        import shutil
        shutil.copy2(pt_path, "/kaggle/working/bludrut_ppo_warrior.pt")
        shutil.copy2(ts_path, "/kaggle/working/weights.ts")
        if (OUT_DIR / "bludrut_ppo_warrior_best.pt").exists():
            shutil.copy2(OUT_DIR / "bludrut_ppo_warrior_best.pt", "/kaggle/working/bludrut_ppo_warrior_best.pt")

    print(f"[✓] Pure TypeScript weights exported: {ts_path}")


if __name__ == "__main__":
    train()
