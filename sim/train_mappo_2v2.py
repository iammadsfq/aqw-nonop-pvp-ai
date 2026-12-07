#!/usr/bin/env python3
"""
sim/train_mappo_2v2.py
Unified Reactive PvP v4 — CTDE MAPPO Trainer, 50/50 Blue+Red Symmetry, PFSP League & TS Exporter.

Key v4 Architecture Upgrades:
  - 2-Layer Pre-LN Multi-Head Self-Attention (Transformer, 4 heads) over 4 Entity Tokens
    [Self, Ally0, Enemy0, Enemy1] -> full pairwise entity reasoning, zero blurry enemy pooling!
  - Contextual Readout + Residual GRU(H=192) with chunk_len=64 (6.4s BPTT memory across stuns/CDs!)
  - Per-Class combat_head[6x5] (zero S2-collapse) + Post-Transformer Entity-Pointer Target Head
  - Role-Split (Melee vs Ranged) Autoregressive Discrete Cartesian Movement:
      move_type(3) -> dx_bin(9: -420..+420) -> dy_bin(9: -160..+160)
      * 100% multimodal Categorical (zero Gaussian logstd issues)
      * Axis-aligned 1:1 with AQW rectangular melee hitbox (|dx|<=340, |dy|<=32) & doors
      * Separate Melee vs Ranged movement banks stop Bard kiting from corrupting Melee spacing!
  - 50/50 Blue + Red Side Training & Eval (destroys left-to-right directional bias)
  - Prioritized Fictitious Self-Play (PFSP) League + Configurable Stable/Unstable Weapon Curriculum
"""
from __future__ import annotations

import argparse
import base64
import io
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))
ROOT_DIR = CUR_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.bludrut_team_env import (
    BludrutTeamEnv,
    TeamActionSpec,
    TeamEntity,
    SELF_OBS_DIM,
    ENT_OBS_DIM,
    MELEE_RANGE_X,
    MELEE_RANGE_Y,
    RANGED_RANGE_X,
    RANGED_RANGE_Y,
    MAX_DISP_PX,
    SP_SPRINT_COST,
    FLOOR_WIDTH,
    FLOOR_HEIGHT,
    FLOOR_X_MIN,
    FLOOR_X_MAX,
    FLOOR_Y_MIN,
    FLOOR_Y_MAX,
    get_obs_dims,
    skill_in_range,
)
from sim.combat.classes import COMP_POOL_2V2, LEGAL_2V2_CLASSES, NUM_CLASSES, resolve_class_name
from sim.world.bludrut_map import CELL_GRAPH_DIST, ROOM_DOORS

# ==============================================================================
# 1. DISCRETE MOVEMENT TABLES (v4 CARTESIAN AUTOREGRESSIVE — 1:1 WITH TS RUNTIME)
# ==============================================================================
MOVE_DX_PX = [-420.0, -240.0, -120.0, -45.0, 0.0, 45.0, 120.0, 240.0, 420.0]
MOVE_DY_PX = [-160.0, -80.0, -40.0, -18.0, 0.0, 18.0, 40.0, 80.0, 160.0]
NUM_DX_BINS = len(MOVE_DX_PX)  # 9 (zero index = 4)
NUM_DY_BINS = len(MOVE_DY_PX)  # 9 (zero index = 4)
ZERO_DX_IDX = 4
ZERO_DY_IDX = 4
NUM_MOVE_ROLES = 2  # 0 = Melee (Warrior, Ninja, Defender, Dragonlord), 1 = Ranged (Healer, Bard)
TF_NUM_HEADS = 4
TF_NUM_LAYERS = 2


def decode_cartesian_move(move_act: int, dx_idx: int, dy_idx: int) -> Tuple[float, float]:
    """Maps discrete (move_act, dx_idx, dy_idx) to normalized (target_dx, target_dy) for TeamActionSpec."""
    if move_act <= 0:
        return 0.0, 0.0
    px = MOVE_DX_PX[dx_idx]
    py = MOVE_DY_PX[dy_idx]
    if move_act == 2:
        dist = math.hypot(px, py)
        if 1e-4 < dist < 120.0:
            scale = 120.0 / dist
            px *= scale
            py *= scale
    return px / MAX_DISP_PX, py / MAX_DISP_PX


def _quantize_vec_to_cartesian_bins(
    dx_px: float, dy_px: float, want_sprint: bool, m_mask: np.ndarray
) -> Tuple[int, int, int]:
    """Maps desired pixel displacement (dx_px, dy_px) to nearest legal discrete Cartesian bins."""
    m_tgt = 2 if (want_sprint and bool(m_mask[2])) else (1 if bool(m_mask[1]) else 0)
    if m_tgt == 0:
        return 0, ZERO_DX_IDX, ZERO_DY_IDX
    dx_tgt = min(range(NUM_DX_BINS), key=lambda i: abs(MOVE_DX_PX[i] - dx_px))
    dy_cands = [j for j in range(NUM_DY_BINS) if not (dx_tgt == ZERO_DX_IDX and j == ZERO_DY_IDX)]
    dy_tgt = min(dy_cands, key=lambda j: abs(MOVE_DY_PX[j] - dy_px))
    return m_tgt, dx_tgt, dy_tgt


def compute_jumpstart_move_target(
    env: BludrutTeamEnv, me: TeamEntity, m_mask: np.ndarray
) -> Tuple[bool, int, int, int]:
    """
    v6.3 Jump-Start RL Mini-Demo target ONLY for the 4 multi-step exploration barriers (annealed to 0.0 early):
      1. Complete Legal SZ Retreat (1v1 & 2v2): can_enter_sz & (HP < 45% or 1v2 or already retreating on own lane < 78% HP)
      2. Pile-Up Hop-Out Escape (2v2): >=2 attackers in last 2s & HP < 56% & ally in Crosslower & near door (<=260px)
      3. Shadowblade Disengage (1v1 & 2v2): blinded by Shadowblade (>2.1s rem) WITHOUT Prepared Strike -> hop safe door or kite away!
      4. Chase Fleeing Weak B vs Healthy Bodyblocker A (2v2): enemy B < 30% HP fleeing up to 2 hops away while A > 55% HP in room
    Never alters inference (pure end-to-end RL weights) and leaves combat_head/target_head 100% untouched.
    """
    if (
        (env.arena_colosseum and not env.colosseum_doors)
        or (not me.is_active_in_match)
        or (not me.is_alive)
        or me.is_stunned
        or me.is_resting
        or (not bool(m_mask[1]))
    ):
        return False, 0, ZERO_DX_IDX, ZERO_DY_IDX

    enemies = [p for p in env.players if p.team != me.team and p.is_active_in_match and p.is_alive]
    same_room_enemies = [e for e in enemies if e.cell == me.cell]
    one_hit_here = any(e.hp < 0.22 * e.max_hp for e in same_room_enemies)
    ally = env._active_alive_ally(me)

    # Tactic 3: Complete Legal SZ Retreat (1v1 & 2v2, works even when all enemies are dead in post_kill_clear!)
    my_sz = "Enter0" if me.team == 0 else "Enter1"
    my_side = "0" if me.team == 0 else "1"
    on_own_retreat_lane = me.cell in (f"Morale{my_side}A", f"Morale{my_side}B", f"Morale{my_side}C")
    in_1v2_now = (not env.is_1v1_episode) and (ally is None)
    if (
        me.can_enter_sz
        and me.cell != my_sz
        and (not one_hit_here)
        and (
            me.hp < 0.45 * me.max_hp
            or in_1v2_now
            or (on_own_retreat_lane and me.hp < 0.78 * me.max_hp)
        )
    ):
        sz_door = env._best_door_to_goal(me, my_sz)
        if sz_door is not None:
            sdx, sdy = env._door_rel_vec(me, sz_door)
            dx_px, dy_px = sdx * FLOOR_WIDTH, sdy * FLOOR_HEIGHT
            dist_px = math.hypot(dx_px, dy_px)
            if dist_px > 1.0:
                m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(dx_px, dy_px, dist_px > 150.0, m_mask)
                return True, m_t, dx_t, dy_t

    if not enemies:
        return False, 0, ZERO_DX_IDX, ZERO_DY_IDX

    # Tactic 1: Pile-Up Hop-Out Escape via nearest door in Crosslower (2v2 only)
    if (
        (not env.is_1v1_episode)
        and me.cell == "Crosslower"
        and ally is not None
        and ally.cell == "Crosslower"
        and len(same_room_enemies) >= 2
        and me.hp < 0.56 * me.max_hp
        and (not one_hit_here)
    ):
        recent_atks = {cid for ts, cid, _ in me.incoming_hits if env.match_time - ts <= 2.0}
        if len(recent_atks) >= 2:
            ndx, ndy = env._nearest_door_vec(me)
            dx_px, dy_px = ndx * FLOOR_WIDTH, ndy * FLOOR_HEIGHT
            dist_px = math.hypot(dx_px, dy_px)
            if 1.0 < dist_px <= 260.0:
                m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(dx_px, dy_px, dist_px > 120.0, m_mask)
                return True, m_t, dx_t, dy_t

    # Tactic 4: Shadowblade Disengage (1v1 & 2v2) — disengage ONLY when blinded >2.1s AND NO Prepared Strike!
    # If Warrior has Prepared Strike (guaranteed crit AAs!) or Shadowblade <= 2.1s left, do NOT disengage.
    sb_aura = me.active_auras.get("Shadowblade")
    has_ps = "Prepared Strike" in me.active_auras
    if (
        sb_aura is not None
        and sb_aura.duration_rem > 2.1
        and (not has_ps)
        and (not one_hit_here)
        and len(same_room_enemies) >= 1
    ):
        legal_esc_doors = [
            d for d in ROOM_DOORS.get(me.cell, [])
            if d.target_cell not in ("Captain0", "Captain1", "Resource0A", "Resource1A", "Resource0B", "Resource1B")
            and (d.target_cell != "Enter0" or (me.team == 0 and me.can_enter_sz))
            and (d.target_cell != "Enter1" or (me.team == 1 and me.can_enter_sz))
        ]
        best_esc_dx, best_esc_dy, best_esc_dist = 0.0, 0.0, float("inf")
        for d in legal_esc_doors:
            vx, vy = env._door_rel_vec(me, d, avoid_center_door=False)
            dpx, dpy = vx * FLOOR_WIDTH, vy * FLOOR_HEIGHT
            dd = math.hypot(dpx, dpy)
            if dd < best_esc_dist:
                best_esc_dist = dd
                best_esc_dx, best_esc_dy = dpx, dpy
        if 1.0 < best_esc_dist <= 260.0:
            m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(best_esc_dx, best_esc_dy, best_esc_dist > 140.0, m_mask)
            return True, m_t, dx_t, dy_t
        # Too far from any legal escape door -> kite away from nearest enemy in room!
        ne_here = min(same_room_enemies, key=lambda e: math.hypot(e.x - me.x, e.y - me.y))
        kx = me.x - ne_here.x
        ky = me.y - ne_here.y
        if abs(kx) < 30.0:
            kx = 240.0 if me.x < 488.0 else -240.0
        if me.x < FLOOR_X_MIN + 95.0:
            kx = abs(kx) + 180.0
        elif me.x > FLOOR_X_MAX - 95.0:
            kx = -abs(kx) - 180.0
        if abs(ky) < 25.0:
            ky = 80.0 if me.y < 380.0 else -80.0
        if me.y < FLOOR_Y_MIN + 40.0:
            ky = abs(ky) + 45.0
        elif me.y > FLOOR_Y_MAX - 40.0:
            ky = -abs(ky) - 45.0
        dist_e = math.hypot(ne_here.x - me.x, ne_here.y - me.y)
        m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(kx, ky, dist_e < 200.0, m_mask)
        return True, m_t, dx_t, dy_t

    # Tactic 2: Chase Fleeing Critical Enemy B (<30% HP) past Healthy Bodyblocker A (>55% HP), up to 2 hops away (2v2 only)
    if (not env.is_1v1_episode) and me.hp > 0.45 * me.max_hp and len(enemies) >= 2:
        crit_es = [e for e in enemies if e.hp < 0.30 * e.max_hp]
        healthy_here = [e for e in same_room_enemies if e.hp > 0.55 * e.max_hp]
        if crit_es and healthy_here:
            eb = min(crit_es, key=lambda e: (CELL_GRAPH_DIST.get((me.cell, e.cell), 9), e.hp / max(1.0, e.max_hp)))
            hops_b = CELL_GRAPH_DIST.get((me.cell, eb.cell), 9)
            if eb.cell == me.cell:
                dx_px, dy_px = eb.x - me.x, eb.y - me.y
                dist_px = math.hypot(dx_px, dy_px)
                if dist_px > 160.0:
                    m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(dx_px, dy_px, dist_px > 180.0, m_mask)
                    return True, m_t, dx_t, dy_t
            elif 1 <= hops_b <= 2:
                chase_door = env._best_door_to_goal(me, eb.cell)
                if chase_door is not None:
                    ddx, ddy = env._door_rel_vec(me, chase_door)
                    dx_px, dy_px = ddx * FLOOR_WIDTH, ddy * FLOOR_HEIGHT
                    dist_px = math.hypot(dx_px, dy_px)
                    if dist_px > 1.0:
                        m_t, dx_t, dy_t = _quantize_vec_to_cartesian_bins(dx_px, dy_px, dist_px > 150.0, m_mask)
                        return True, m_t, dx_t, dy_t

    return False, 0, ZERO_DX_IDX, ZERO_DY_IDX


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ValueNormalizer:
    """RunningMeanStd normalizer for critic returns (prevents VF blow-up across sparse +50/-50 rewards)."""
    def __init__(self, eps: float = 1e-5):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4
        self.eps = eps

    def update(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        b_mean = float(np.mean(x))
        b_var = float(np.var(x))
        b_count = float(x.size)
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * b_count / tot
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + (delta ** 2) * self.count * b_count / tot
        self.mean = new_mean
        self.var = max(1e-4, m2 / tot)
        self.count = tot

    @property
    def std(self) -> float:
        return math.sqrt(self.var + self.eps)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


# ==============================================================================
# 2. UNIFIED REACTIVE PvP v4 ACTOR-CRITIC (TRANSFORMER + CARTESIAN AUTOREGRESSIVE)
# ==============================================================================
class EntityTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + SiLU FFN over [Self, Ally0, Enemy0, Enemy1]."""
    def __init__(self, embed_dim: int = 96, num_heads: int = TF_NUM_HEADS):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.ln1 = nn.LayerNorm(embed_dim)
        self.qkv = _ortho_init(nn.Linear(embed_dim, embed_dim * 3), std=1.0)
        self.out_proj = _ortho_init(nn.Linear(embed_dim, embed_dim), std=0.5)

        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff1 = _ortho_init(nn.Linear(embed_dim, embed_dim * 2), std=math.sqrt(2.0))
        self.ff2 = _ortho_init(nn.Linear(embed_dim * 2, embed_dim), std=0.5)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N_tok, E], valid_mask: [B, T, N_tok] bool
        B, T, N, E = x.shape
        H = self.num_heads
        D = self.head_dim

        xn = self.ln1(x)
        qkv = self.qkv(xn).view(B, T, N, 3, H, D)
        q = qkv[:, :, :, 0].permute(0, 1, 3, 2, 4)  # [B, T, H, N, D]
        k = qkv[:, :, :, 1].permute(0, 1, 3, 2, 4)
        v = qkv[:, :, :, 2].permute(0, 1, 3, 2, 4)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(D))  # [B, T, H, N, N]
        k_mask = valid_mask.unsqueeze(2).unsqueeze(3)  # [B, T, 1, 1, N]
        scores = scores.masked_fill(~k_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * k_mask.float()

        ctx = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).contiguous().view(B, T, N, E)
        x = x + self.out_proj(ctx)
        x = x + self.ff2(F.silu(self.ff1(self.ln2(x))))
        return x * valid_mask.unsqueeze(-1).float()


class TeamEntityPointerActorCritic(nn.Module):
    def __init__(self, team_size: int = 2, hidden_dim: int = 192, embed_dim: int = 96):
        super().__init__()
        self.team_size = team_size
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.n_slots, self.actor_obs_dim, self.critic_obs_dim = get_obs_dims(team_size)

        self.self_encoder = nn.Sequential(
            _ortho_init(nn.Linear(SELF_OBS_DIM, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.entity_encoder = nn.Sequential(
            _ortho_init(nn.Linear(ENT_OBS_DIM, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        # 2-Layer Entity Self-Attention Transformer (full pairwise interaction over [Self, Ally0, Enemy0, Enemy1])
        self.tf_blocks = nn.ModuleList([
            EntityTransformerBlock(embed_dim=embed_dim, num_heads=TF_NUM_HEADS)
            for _ in range(TF_NUM_LAYERS)
        ])

        # Fusion of [self_ctx (E), ally_ctx (E), enemy_ctx (E)] -> hidden_dim (H)
        self.fusion = nn.Sequential(
            _ortho_init(nn.Linear(embed_dim * 3, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)

        head_dim = hidden_dim * 2
        # Per-Class Combat Head: 6 dedicated 5-logit heads packed into [6*5, 2H] -> ZERO S2-collapse!
        self.combat_head = _ortho_init(nn.Linear(head_dim, NUM_CLASSES * 5), std=0.01)
        self.target_query = _ortho_init(nn.Linear(head_dim, embed_dim), std=0.01)
        self.target_key_proj = _ortho_init(nn.Linear(embed_dim, embed_dim), std=1.0)

        # Role-Split (0=Melee, 1=Ranged) Autoregressive Discrete Cartesian Movement Heads
        self.move_head = _ortho_init(nn.Linear(head_dim, NUM_MOVE_ROLES * 3), std=0.01)
        self.dx_head = _ortho_init(nn.Linear(head_dim + 3, NUM_MOVE_ROLES * NUM_DX_BINS), std=0.01)
        self.dy_head = _ortho_init(nn.Linear(head_dim + 3 + NUM_DX_BINS, NUM_MOVE_ROLES * NUM_DY_BINS), std=0.01)

        # Centralized Recurrent Entity-Attention CTDE Critic (training-only, 0 live TS overhead!)
        self.priv_dim = self.critic_obs_dim - self.actor_obs_dim
        self.critic_self_enc = nn.Sequential(
            _ortho_init(nn.Linear(SELF_OBS_DIM + self.priv_dim, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.critic_ent_enc = nn.Sequential(
            _ortho_init(nn.Linear(ENT_OBS_DIM, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.critic_tf = EntityTransformerBlock(embed_dim=embed_dim, num_heads=TF_NUM_HEADS)
        self.critic_fusion = nn.Sequential(
            _ortho_init(nn.Linear(embed_dim * 3, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.critic_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        for name, param in self.critic_gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        self.critic_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim * 2, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _get_cls_and_role(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cls_id = obs[:, :, 37:43].argmax(dim=-1)  # [B, T] in 0..5
        # Role 1 = Ranged (Battle Healer=1, Battle Bard=2); Role 0 = Melee (Warrior=0, Ninja=3, Defender=4, Dragonlord=5)
        role_id = ((cls_id == 1) | (cls_id == 2)).long()
        return cls_id, role_id

    def _select_class_combat_logits(self, head_in: torch.Tensor, cls_id: torch.Tensor) -> torch.Tensor:
        B, T, _ = head_in.shape
        all_logits = self.combat_head(head_in).view(B, T, NUM_CLASSES, 5)
        gather_idx = cls_id.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, 5)
        return all_logits.gather(dim=2, index=gather_idx).squeeze(2)

    def _select_role_logits(self, raw_logits: torch.Tensor, role_id: torch.Tensor, n_bins: int) -> torch.Tensor:
        B, T, _ = raw_logits.shape
        v = raw_logits.view(B, T, NUM_MOVE_ROLES, n_bins)
        gather_idx = role_id.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, n_bins)
        return v.gather(dim=2, index=gather_idx).squeeze(2)

    def _compute_dx_logits(self, head_in: torch.Tensor, m_act: torch.Tensor, role_id: torch.Tensor) -> torch.Tensor:
        m_oh = F.one_hot(m_act.clamp(0, 2), num_classes=3).float()
        raw = self.dx_head(torch.cat([head_in, m_oh], dim=-1))
        return self._select_role_logits(raw, role_id, NUM_DX_BINS)

    def _compute_dy_logits(
        self,
        head_in: torch.Tensor,
        m_act: torch.Tensor,
        dx_act: torch.Tensor,
        role_id: torch.Tensor,
    ) -> torch.Tensor:
        m_oh = F.one_hot(m_act.clamp(0, 2), num_classes=3).float()
        dx_oh = F.one_hot(dx_act.clamp(0, NUM_DX_BINS - 1), num_classes=NUM_DX_BINS).float()
        raw = self.dy_head(torch.cat([head_in, m_oh, dx_oh], dim=-1))
        logits = self._select_role_logits(raw, role_id, NUM_DY_BINS)
        # Prevent WALK/SPRINT from outputting zero displacement (0, 0)
        forbid_zero_dy = (m_act > 0) & (dx_act == ZERO_DX_IDX)
        if forbid_zero_dy.any():
            mask_zero = torch.zeros_like(logits, dtype=torch.bool)
            mask_zero[:, :, ZERO_DY_IDX] = forbid_zero_dy
            logits = logits.masked_fill(mask_zero, -1e9)
        return logits

    def encode_backbone(
        self,
        obs: torch.Tensor,                      # [B, T, 43 + N*32]
        h_in: torch.Tensor,                     # [1, B, H]
        dones: Optional[torch.Tensor] = None,   # [B, T]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = obs.shape
        self_feat = self.self_encoder(obs[:, :, :SELF_OBS_DIM])  # [B, T, E]

        n_ent = (D - SELF_OBS_DIM) // ENT_OBS_DIM
        ent_raw = obs[:, :, SELF_OBS_DIM:SELF_OBS_DIM + n_ent * ENT_OBS_DIM].view(B, T, n_ent, ENT_OBS_DIM)
        ent_valid = ent_raw[:, :, :, 0:1].clamp(0.0, 1.0)
        ent_is_ally = ent_raw[:, :, :, 2:3].clamp(0.0, 1.0)
        ent_emb = self.entity_encoder(ent_raw)  # [B, T, N, E]

        # Stack tokens: [Self, Ally0, Enemy0, Enemy1] -> [B, T, 1+N, E]
        tok = torch.cat([self_feat.unsqueeze(2), ent_emb], dim=2)
        self_valid = torch.ones((B, T, 1), dtype=torch.bool, device=obs.device)
        tok_mask = torch.cat([self_valid, ent_valid.squeeze(-1) > 0.5], dim=2)  # [B, T, 1+N]

        for blk in self.tf_blocks:
            tok = blk(tok, tok_mask)

        self_ctx = tok[:, :, 0]        # [B, T, E]
        ent_ctx = tok[:, :, 1:]        # [B, T, N, E]
        ally_w = ent_valid * ent_is_ally
        enemy_w = ent_valid * (1.0 - ent_is_ally)
        ally_pool = (ent_ctx * ally_w).sum(dim=2) / ally_w.sum(dim=2).clamp(min=1.0)
        enemy_pool = (ent_ctx * enemy_w).sum(dim=2) / enemy_w.sum(dim=2).clamp(min=1.0)

        fused = self.fusion(torch.cat([self_ctx, ally_pool, enemy_pool], dim=-1))

        if dones is None:
            gru_out, h_out = self.gru(fused, h_in)
        elif T == 1 or (dones[:, 1:].sum() == 0):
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

        head_in = torch.cat([fused, gru_out], dim=-1)  # [B, T, 2H]
        return head_in, tok, h_out

    def encode_critic(
        self,
        critic_obs: torch.Tensor,               # [B, T, critic_obs_dim]
        hc_in: torch.Tensor,                    # [1, B, H]
        dones: Optional[torch.Tensor] = None,   # [B, T]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = critic_obs.shape
        c_self_in = torch.cat(
            [critic_obs[:, :, :SELF_OBS_DIM], critic_obs[:, :, self.actor_obs_dim:]], dim=-1
        )
        c_self_feat = self.critic_self_enc(c_self_in)
        n_ent = (self.actor_obs_dim - SELF_OBS_DIM) // ENT_OBS_DIM
        c_ent_raw = critic_obs[:, :, SELF_OBS_DIM:self.actor_obs_dim].view(B, T, n_ent, ENT_OBS_DIM)
        ent_valid = c_ent_raw[:, :, :, 0:1].clamp(0.0, 1.0)
        ent_is_ally = c_ent_raw[:, :, :, 2:3].clamp(0.0, 1.0)
        c_ent_emb = self.critic_ent_enc(c_ent_raw)

        tok = torch.cat([c_self_feat.unsqueeze(2), c_ent_emb], dim=2)
        self_valid = torch.ones((B, T, 1), dtype=torch.bool, device=critic_obs.device)
        tok_mask = torch.cat([self_valid, ent_valid.squeeze(-1) > 0.5], dim=2)
        tok = self.critic_tf(tok, tok_mask)

        c_self_ctx = tok[:, :, 0]
        c_ent_ctx = tok[:, :, 1:]
        ally_w = ent_valid * ent_is_ally
        enemy_w = ent_valid * (1.0 - ent_is_ally)
        ally_pool = (c_ent_ctx * ally_w).sum(dim=2) / ally_w.sum(dim=2).clamp(min=1.0)
        enemy_pool = (c_ent_ctx * enemy_w).sum(dim=2) / enemy_w.sum(dim=2).clamp(min=1.0)
        c_fused = self.critic_fusion(torch.cat([c_self_ctx, ally_pool, enemy_pool], dim=-1))

        if dones is None:
            cgru_out, hc_out = self.critic_gru(c_fused, hc_in)
        elif T == 1 or (dones[:, 1:].sum() == 0):
            hc0 = hc_in * (1.0 - dones[:, 0]).view(1, -1, 1)
            cgru_out, hc_out = self.critic_gru(c_fused, hc0)
        else:
            outs = []
            h = hc_in
            for t in range(T):
                h = h * (1.0 - dones[:, t]).view(1, -1, 1)
                o, h = self.critic_gru(c_fused[:, t:t + 1], h)
                outs.append(o)
            cgru_out = torch.cat(outs, dim=1)
            hc_out = h

        val = self.critic_head(torch.cat([c_fused, cgru_out], dim=-1)).squeeze(-1)
        return val, hc_out

    def _compute_target_logits(self, head_in: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        q = self.target_query(head_in)                 # [B, T, E]
        k = self.target_key_proj(cand_emb)             # [B, T, 1+N, E]
        return (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(float(self.embed_dim))

    @torch.no_grad()
    def act_deterministic(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        t_mask: torch.Tensor,
        m_mask: torch.Tensor,
    ):
        head_in, cand_emb, h_out = self.encode_backbone(obs, h_in)
        cls_id, role_id = self._get_cls_and_role(obs)
        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if t_mask.dim() == 3:
            t_mask = t_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)

        c_logits = self._select_class_combat_logits(head_in, cls_id).masked_fill(~c_mask, -1e9)
        c_act = c_logits.argmax(dim=-1)

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = self._compute_target_logits(head_in, cand_emb).masked_fill(~active_t_mask, -1e9)
        t_act = t_logits.argmax(dim=-1)

        m_logits = self._select_role_logits(self.move_head(head_in), role_id, 3).masked_fill(~m_mask, -1e9)
        m_act = m_logits.argmax(dim=-1)
        dx_logits = self._compute_dx_logits(head_in, m_act, role_id)
        dx_act = dx_logits.argmax(dim=-1)
        dy_logits = self._compute_dy_logits(head_in, m_act, dx_act, role_id)
        dy_act = dy_logits.argmax(dim=-1)
        return c_act, t_act, m_act, dx_act, dy_act, c_logits, m_logits, h_out

    @torch.no_grad()
    def act_stochastic(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        t_mask: torch.Tensor,
        m_mask: torch.Tensor,
        temperature: float = 0.65,
    ):
        """Stochastic sampling for diverse PFSP Self-Play league opponents."""
        head_in, cand_emb, h_out = self.encode_backbone(obs, h_in)
        cls_id, role_id = self._get_cls_and_role(obs)
        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if t_mask.dim() == 3:
            t_mask = t_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)

        inv_t = 1.0 / max(0.05, temperature)
        c_logits = (self._select_class_combat_logits(head_in, cls_id) * inv_t).masked_fill(~c_mask, -1e9)
        c_act = torch.distributions.Categorical(logits=c_logits).sample()

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = (self._compute_target_logits(head_in, cand_emb) * inv_t).masked_fill(~active_t_mask, -1e9)
        t_act = torch.distributions.Categorical(logits=t_logits).sample()

        m_logits = (self._select_role_logits(self.move_head(head_in), role_id, 3) * inv_t).masked_fill(~m_mask, -1e9)
        m_act = torch.distributions.Categorical(logits=m_logits).sample()
        dx_logits = self._compute_dx_logits(head_in, m_act, role_id) * inv_t
        dx_act = torch.distributions.Categorical(logits=dx_logits).sample()
        dy_logits = self._compute_dy_logits(head_in, m_act, dx_act, role_id)
        dy_logits = torch.where(dy_logits <= -1e8, dy_logits, dy_logits * inv_t)
        dy_act = torch.distributions.Categorical(logits=dy_logits).sample()
        return c_act, t_act, m_act, dx_act, dy_act, h_out

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        t_mask: torch.Tensor,
        m_mask: torch.Tensor,
        critic_obs: torch.Tensor,
        hc_in: Optional[torch.Tensor] = None,
        c_act: Optional[torch.Tensor] = None,
        t_act: Optional[torch.Tensor] = None,
        m_act: Optional[torch.Tensor] = None,
        dx_act: Optional[torch.Tensor] = None,
        dy_act: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        demo_m: Optional[torch.Tensor] = None,
        demo_dx: Optional[torch.Tensor] = None,
        demo_dy: Optional[torch.Tensor] = None,
    ):
        head_in, cand_emb, h_out = self.encode_backbone(obs, h_in, dones)
        cls_id, role_id = self._get_cls_and_role(obs)

        c_logits = self._select_class_combat_logits(head_in, cls_id).masked_fill(~c_mask, -1e9)
        c_dist = torch.distributions.Categorical(logits=c_logits)
        if c_act is None:
            c_act = c_dist.sample()

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = self._compute_target_logits(head_in, cand_emb).masked_fill(~active_t_mask, -1e9)
        t_dist = torch.distributions.Categorical(logits=t_logits)
        if t_act is None:
            t_act = t_dist.sample()

        m_logits = self._select_role_logits(self.move_head(head_in), role_id, 3).masked_fill(~m_mask, -1e9)
        m_dist = torch.distributions.Categorical(logits=m_logits)
        if m_act is None:
            m_act = m_dist.sample()

        dx_logits = self._compute_dx_logits(head_in, m_act, role_id)
        dx_dist = torch.distributions.Categorical(logits=dx_logits)
        if dx_act is None:
            dx_act = dx_dist.sample()

        dy_logits = self._compute_dy_logits(head_in, m_act, dx_act, role_id)
        dy_dist = torch.distributions.Categorical(logits=dy_logits)
        if dy_act is None:
            dy_act = dy_dist.sample()

        # v5: target_head trains on ALL ticks with >=2 legal targets (both manual skills AND AA NONE ticks!)
        t_active = (active_t_mask.sum(dim=-1) > 1).float()
        c_active = (c_mask.sum(dim=-1) > 1).float()
        # Zero empty-room entropy bribe: only apply combat_head entropy when enemy <= 1 hop (B1 pre-buff or same room!)
        near_enemy_ent = (obs[:, :, 24] <= 0.25).float()
        is_moving = (m_act > 0).float()

        log_prob = (
            c_dist.log_prob(c_act) * c_active
            + t_dist.log_prob(t_act) * t_active
            + m_dist.log_prob(m_act)
            + dx_dist.log_prob(dx_act) * is_moving
            + dy_dist.log_prob(dy_act) * is_moving
        )
        # Per-head normalized entropy (zero back-room self-buff bribe, strong target & Cartesian coverage)
        entropy = (
            (c_dist.entropy() / math.log(5.0)) * c_active * near_enemy_ent
            + 0.60 * (t_dist.entropy() / math.log(float(t_logits.shape[-1]))) * t_active
            + (m_dist.entropy() / math.log(3.0))
            + 0.50 * (dx_dist.entropy() / math.log(float(NUM_DX_BINS))) * is_moving
            + 0.50 * (dy_dist.entropy() / math.log(float(NUM_DY_BINS))) * is_moving
        )
        if hc_in is None:
            hc_in = torch.zeros_like(h_in)
        value, hc_out = self.encode_critic(critic_obs, hc_in, dones)
        if demo_m is not None and demo_dx is not None and demo_dy is not None:
            # Teacher-forced Cartesian move BC NLL per timestep (zero extra backbone forward pass!)
            bc_ce_m = F.cross_entropy(m_logits.reshape(-1, 3), demo_m.reshape(-1), reduction="none").view_as(demo_m)
            bc_dx_logits = self._compute_dx_logits(head_in, demo_m, role_id)
            bc_ce_dx = F.cross_entropy(bc_dx_logits.reshape(-1, NUM_DX_BINS), demo_dx.reshape(-1), reduction="none").view_as(demo_dx)
            bc_dy_logits = self._compute_dy_logits(head_in, demo_m, demo_dx, role_id)
            bc_ce_dy = F.cross_entropy(bc_dy_logits.reshape(-1, NUM_DY_BINS), demo_dy.reshape(-1), reduction="none").view_as(demo_dy)
            bc_moving = (demo_m > 0).float()
            bc_nll = bc_ce_m + 0.50 * bc_ce_dx * bc_moving + 0.50 * bc_ce_dy * bc_moving
            return c_act, t_act, m_act, dx_act, dy_act, log_prob, entropy, value, h_out, hc_out, bc_nll
        return c_act, t_act, m_act, dx_act, dy_act, log_prob, entropy, value, h_out, hc_out


# ==============================================================================
# 3. MULTI-ARCHETYPE 2v2 SPARRING OPPONENTS (ALL 6 VERIFIED CLASSES)
# ==============================================================================
def _vec_to_dir_dist(dx: float, dy: float) -> Tuple[float, float]:
    norm = math.hypot(dx, dy)
    if norm < 1e-4:
        return 0.0, 0.0
    scale = min(1.0, norm / MAX_DISP_PX)
    return (dx / norm) * scale, (dy / norm) * scale


def select_sparring_team_action(
    env: BludrutTeamEnv,
    me: TeamEntity,
    archetype: str = "FocusRushers",
) -> TeamActionSpec:
    if not me.is_active_in_match or not me.is_alive or me.is_stunned or me.is_resting:
        return TeamActionSpec(0, 0, 0, 0.0, 0.0)
    c_mask, t_mask, m_mask = env.compute_masks(me)

    targets = env.get_target_list(me)
    allies = [p for p in env.players if p.team == me.team and p.is_active_in_match and p.is_alive]
    enemies = [p for p in env.players if p.team != me.team and p.is_active_in_match and p.is_alive]
    if not enemies:
        return TeamActionSpec(0, 0, 0, 0.0, 0.0)

    same_room_enemies = [e for e in enemies if e.cell == me.cell]
    if same_room_enemies:
        clickable_here = [e for e in same_room_enemies if me.target_reacq_lock.get(e.ent_id, 0.0) <= 0.0]
        pool_here = clickable_here if clickable_here else same_room_enemies
        sticky_ent = (
            next((e for e in pool_here if e.ent_id == me.sparring_sticky_target_id), None)
            if (me.sparring_sticky_rem > 0.0 and me.sparring_sticky_target_id)
            else None
        )
        if sticky_ent is not None:
            focus_enemy = sticky_ent
        elif archetype in ("ReactiveCounter", "TacticalMacro"):
            def _rc_key(e: TeamEntity) -> float:
                pen_og = 0.45 if ("On Guard" in e.active_auras and e.hp > 0.30 * e.max_hp) else 0.0
                pen_dodge = 0.55 * max(0.0, e.dodge_rate - 0.22) if e.hp > 0.25 * e.max_hp else 0.0
                sup_bonus = -0.15 if e.profile.is_support else 0.0
                return (e.hp / e.max_hp) + pen_og + pen_dodge + sup_bonus
            focus_enemy = min(pool_here, key=_rc_key)
        elif archetype == "FocusRushers":
            focus_enemy = min(pool_here, key=lambda e: (e.hp / e.max_hp) - (0.15 if e.profile.is_support else 0.0))
        else:
            focus_enemy = min(pool_here, key=lambda e: math.hypot(e.x - me.x, e.y - me.y))
    else:
        focus_enemy = min(enemies, key=lambda e: CELL_GRAPH_DIST.get((me.cell, e.cell), 9))

    focus_idx = targets.index(focus_enemy)
    hops_to_focus = CELL_GRAPH_DIST.get((me.cell, focus_enemy.cell), 5)
    wounded_ally = min(
        [a for a in allies if a.cell == me.cell],
        key=lambda a: a.hp / a.max_hp,
        default=me,
    )
    wounded_ally_idx = targets.index(wounded_ally)

    combat_act = 0
    target_act = focus_idx
    cls = me.role_name
    enemy_has_og = ("On Guard" in focus_enemy.active_auras) and (focus_enemy.hp > 0.30 * focus_enemy.max_hp)
    hold_nuke = (archetype in ("ReactiveCounter", "TacticalMacro")) and enemy_has_og
    allow_self_buff = (hops_to_focus <= 1) or (archetype not in ("ReactiveCounter", "TacticalMacro"))

    def _try_cast(act_i: int, preferred_ti: int) -> bool:
        nonlocal combat_act, target_act
        if not c_mask[act_i]:
            return False
        if t_mask[act_i, preferred_ti]:
            combat_act, target_act = act_i, preferred_ti
            return True
        valid_tis = np.where(t_mask[act_i])[0]
        if len(valid_tis) > 0:
            combat_act, target_act = act_i, int(valid_tis[0])
            return True
        return False

    if cls == "Battle Warrior":
        if me.hp < 0.85 * me.max_hp and _try_cast(4, focus_idx):
            pass
        elif (not focus_enemy.is_stunned) and (not hold_nuke) and _try_cast(2, focus_idx):
            pass
        elif allow_self_buff and ("Prepared Strike" not in me.active_auras) and _try_cast(3, 0):
            pass
        elif _try_cast(1, focus_idx):
            pass
    elif cls == "Battle Healer":
        if wounded_ally.hp < 0.80 * wounded_ally.max_hp and _try_cast(2, wounded_ally_idx):
            pass
        elif me.mp < 55.0 and _try_cast(4, 0):
            pass
        elif ("Inhibition" not in focus_enemy.active_auras) and _try_cast(3, focus_idx):
            pass
        elif _try_cast(1, focus_idx):
            pass
    elif cls == "Battle Bard":
        if wounded_ally.hp < 0.85 * wounded_ally.max_hp and _try_cast(3, wounded_ally_idx):
            pass
        elif allow_self_buff and ("Drums of War" not in me.active_auras) and _try_cast(1, 0):
            pass
        elif ("Dissonance" not in focus_enemy.active_auras) and _try_cast(4, focus_idx):
            pass
        elif _try_cast(2, focus_idx):
            pass
    elif cls == "Classic Ninja":
        if allow_self_buff and ("Thin Air" not in me.active_auras) and me.mp >= 45.0 and _try_cast(4, 0):
            pass
        elif ("Shadowblade" in focus_enemy.active_auras) and (not focus_enemy.is_stunned) and _try_cast(3, focus_idx):
            pass
        elif me.mp < 30.0 and ("Shadowblade" not in focus_enemy.active_auras) and _try_cast(3, focus_idx):
            pass
        elif ("Shadowblade" not in focus_enemy.active_auras) and _try_cast(2, focus_idx):
            pass
        elif _try_cast(1, focus_idx):
            pass
    elif cls == "Classic Defender":
        if wounded_ally.hp < 0.78 * wounded_ally.max_hp and _try_cast(4, wounded_ally_idx):
            pass
        elif (not hold_nuke) and _try_cast(3, focus_idx):
            pass
        elif ("Crushed" not in focus_enemy.active_auras) and _try_cast(2, focus_idx):
            pass
        elif _try_cast(1, focus_idx):
            pass
    elif cls == "Classic Dragonlord":
        if me.hp < 0.75 * me.max_hp and _try_cast(3, focus_idx):
            pass
        elif (not hold_nuke) and (me.mp < 55.0 or "Cursed Blood" not in focus_enemy.active_auras) and _try_cast(4, focus_idx):
            pass
        elif _try_cast(1, focus_idx):
            pass
        elif _try_cast(2, focus_idx):
            pass

    # Higher-Order Safezone Reset & Human-Like Tactical Disengage / Fleeing Weak Targets:
    # 1. Sprint back to Safezone when legally allowed & critical HP (now across 4/5 archetypes so RL trains chasing fleeing B!).
    # 2. Tactical Hop-Rehop (<10s) to nearest door when pile-up focused by 2 enemies in Mid!
    my_sz = "Enter0" if me.team == 0 else "Enter1"
    one_hit_enemy = bool(same_room_enemies) and (focus_enemy.hp < 0.22 * focus_enemy.max_hp)
    in_1v2 = (not env.is_1v1_episode) and (len(allies) == 1)
    flee_thresh = 0.48 if archetype in ("ReactiveCounter", "TacticalMacro") else 0.30
    if (
        archetype in ("ReactiveCounter", "TacticalMacro", "KiteAndPoke", "ProtectSupport")
        and me.can_enter_sz
        and me.cell != my_sz
        and (me.hp < flee_thresh * me.max_hp or (in_1v2 and me.hp < 0.80 * me.max_hp))
        and (not one_hit_enemy)
    ):
        sz_door = env._best_door_to_goal(me, my_sz)
        if sz_door is not None:
            dx_n, dy_n = env._door_rel_vec(me, sz_door)
            tx, ty = _vec_to_dir_dist(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT)
            mv = 2 if (m_mask[2] and math.hypot(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT) > 130.0) else 1
            return TeamActionSpec(combat_act, target_act, mv, tx, ty)

    # Live-2v2 Critical-HP Tactical Disengage (even when round_active=True / can_enter_sz=False!):
    # Mirrors real AQW players sprinting out through their own B1 door when <28% HP to escape & OOC heal!
    doors_live = not (env.arena_colosseum and not env.colosseum_doors)
    my_side = "0" if me.team == 0 else "1"
    if (
        doors_live
        and (not env.is_1v1_episode)
        and archetype in ("ReactiveCounter", "TacticalMacro", "KiteAndPoke", "ProtectSupport")
        and me.hp < 0.28 * me.max_hp
        and (not one_hit_enemy)
        and same_room_enemies
        and me.cell in ("Crosslower", f"Morale{my_side}A")
    ):
        esc_goal = f"Morale{my_side}A" if me.cell == "Crosslower" else f"Morale{my_side}B"
        esc_door = env._best_door_to_goal(me, esc_goal)
        if esc_door is not None:
            dx_n, dy_n = env._door_rel_vec(me, esc_door)
            tx, ty = _vec_to_dir_dist(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT)
            mv = 2 if (m_mask[2] and math.hypot(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT) > 100.0) else 1
            return TeamActionSpec(combat_act, target_act, mv, tx, ty)

    # Tactical Pile-Up Hop-Out by TacticalMacro / ReactiveCounter when focused by 2+ enemies in Mid!
    if (
        archetype in ("TacticalMacro", "ReactiveCounter")
        and (not env.is_1v1_episode)
        and doors_live
        and me.cell == "Crosslower"
        and len(same_room_enemies) >= 2
        and len(allies) >= 2
        and me.hp < 0.52 * me.max_hp
        and (not one_hit_enemy)
    ):
        recent_atks = {cid for ts, cid, _ in me.incoming_hits if env.match_time - ts <= 2.0}
        if len(recent_atks) >= 2:
            ndx, ndy = env._nearest_door_vec(me)
            if abs(ndx) > 1e-4 or abs(ndy) > 1e-4:
                tx, ty = _vec_to_dir_dist(ndx * FLOOR_WIDTH, ndy * FLOOR_HEIGHT)
                mv = 2 if (m_mask[2] and math.hypot(ndx * FLOOR_WIDTH, ndy * FLOOR_HEIGHT) > 110.0) else 1
                return TeamActionSpec(combat_act, target_act, mv, tx, ty)

    if me.cell != focus_enemy.cell:
        # If escaped out of Mid at critical HP (<32%) without enemy in room, briefly recover OOC before re-entering
        if (
            doors_live
            and (not env.is_1v1_episode)
            and archetype in ("ReactiveCounter", "TacticalMacro", "KiteAndPoke", "ProtectSupport")
            and me.cell in (f"Morale{my_side}A", f"Morale{my_side}B")
            and me.hp < 0.32 * me.max_hp
            and env.round_stall_timer < 18.0
        ):
            return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
        other_allies = [a for a in allies if a.ent_id != me.ent_id]
        if other_allies and archetype in ("ReactiveCounter", "ProtectSupport", "TacticalMacro"):
            ally = other_allies[0]
            my_h = CELL_GRAPH_DIST.get((me.cell, "Crosslower"), 5)
            al_h = CELL_GRAPH_DIST.get((ally.cell, "Crosslower"), 5)
            b1_cell = "Morale0A" if me.team == 0 else "Morale1A"
            if me.cell == b1_cell and al_h > my_h and env.round_stall_timer < 18.0:
                return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
        # Chase fleeing critical enemy with Sprint!
        enemy_fleeing = focus_enemy.can_enter_sz and focus_enemy.hp < 0.45 * focus_enemy.max_hp and hops_to_focus == 1
        if me.cell == "Crosslower" and env.round_stall_timer < 22.0 and not enemy_fleeing:
            if abs(me.x - 488.0) > 140.0 or abs(me.y - 385.0) > 55.0:
                tx, ty = _vec_to_dir_dist(488.0 - me.x, 385.0 - me.y)
                return TeamActionSpec(combat_act, target_act, 1, tx, ty)
            return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
        goal_cell = (
            focus_enemy.cell
            if (enemy_fleeing or env.round_stall_timer >= 22.0)
            else "Crosslower"
        )
        door = env._best_door_to_goal(me, goal_cell)
        if door is not None:
            dx_n, dy_n = env._door_rel_vec(me, door)
            tx, ty = _vec_to_dir_dist(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT)
            # Conserve SP when >= 2 hops away unless chasing a fleeing enemy!
            use_sp = m_mask[2] and math.hypot(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT) > 150.0 and (
                enemy_fleeing or hops_to_focus <= 1 or archetype not in ("ReactiveCounter", "TacticalMacro")
            )
            mv = 2 if use_sp else 1
            return TeamActionSpec(combat_act, target_act, mv, tx, ty)
        return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)

    dx = focus_enemy.x - me.x
    dy = focus_enemy.y - me.y
    dist = math.hypot(dx, dy)
    want_kite = (
        me.profile.is_ranged
        or (archetype == "KiteAndPoke" and me.hp < 0.65 * me.max_hp)
        or (archetype == "ProtectSupport" and me.profile.is_support)
        or (archetype == "ReactiveCounter" and enemy_has_og and not me.profile.is_tank)
    )

    if archetype == "ReactiveCounter" and not me.profile.is_ranged:
        nearest_e = min(same_room_enemies, key=lambda e: math.hypot(e.x - me.x, e.y - me.y))
        if (
            (not nearest_e.is_stunned)
            and (not nearest_e.profile.is_ranged)
            and abs(nearest_e.x - me.x) <= 360.0
            and abs(nearest_e.y - me.y) <= 36.0
            and (me.gcd_rem > 0.25 or enemy_has_og)
        ):
            juke_y = 95.0 if me.y < 380.0 else -95.0
            juke_x = -80.0 if (nearest_e.x > me.x and me.x > 160.0) else (80.0 if me.x < 800.0 else -80.0)
            tx, ty = _vec_to_dir_dist(juke_x, juke_y)
            return TeamActionSpec(combat_act, target_act, 1, tx, ty)

    if want_kite:
        nearest_e = min(same_room_enemies, key=lambda e: math.hypot(e.x - me.x, e.y - me.y))
        ndx, ndy = me.x - nearest_e.x, me.y - nearest_e.y
        ndist = math.hypot(ndx, ndy)
        if ndist < 440.0:
            kx = ndx if abs(ndx) > 25.0 else (180.0 if me.x < 480.0 else -180.0)
            ky = ndy if abs(ndy) > 20.0 else (80.0 if me.y < 380.0 else -80.0)
            if me.x < 120.0:
                kx = abs(kx) + 120.0
            elif me.x > 840.0:
                kx = -abs(kx) - 120.0
            tx, ty = _vec_to_dir_dist(kx, ky)
            mv = 2 if (m_mask[2] and ndist < 260.0) else 1
            return TeamActionSpec(combat_act, target_act, mv, tx, ty)
        elif abs(dx) > RANGED_RANGE_X - 60.0 or abs(dy) > RANGED_RANGE_Y - 30.0:
            tx, ty = _vec_to_dir_dist(dx, dy)
            return TeamActionSpec(combat_act, target_act, 1, tx, ty)
        return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)

    pred_dx = dx + (focus_enemy.vx * 0.25 if archetype == "ReactiveCounter" else 0.0)
    pred_dy = dy + (focus_enemy.vy * 0.25 if archetype == "ReactiveCounter" else 0.0)
    if abs(dx) <= MELEE_RANGE_X - 45.0 and abs(dy) <= MELEE_RANGE_Y - 6.0:
        return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
    tx, ty = _vec_to_dir_dist(pred_dx, pred_dy)
    mv = 2 if (m_mask[2] and dist > 200.0) else 1
    return TeamActionSpec(combat_act, target_act, mv, tx, ty)


# ==============================================================================
# 4. TYPESCRIPT WEIGHT EXPORTER (src/ai/weights_2v2.ts — v4 TRANSFORMER)
# ==============================================================================
def export_weights_2v2_ts(policy: TeamEntityPointerActorCritic, out_path: Path, meta: Dict[str, object]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    actor_keys = [
        "self_encoder.0.weight", "self_encoder.0.bias", "self_encoder.1.weight", "self_encoder.1.bias",
        "entity_encoder.0.weight", "entity_encoder.0.bias", "entity_encoder.1.weight", "entity_encoder.1.bias",
    ]
    for li in range(TF_NUM_LAYERS):
        p = f"tf_blocks.{li}"
        actor_keys.extend([
            f"{p}.ln1.weight", f"{p}.ln1.bias",
            f"{p}.qkv.weight", f"{p}.qkv.bias",
            f"{p}.out_proj.weight", f"{p}.out_proj.bias",
            f"{p}.ln2.weight", f"{p}.ln2.bias",
            f"{p}.ff1.weight", f"{p}.ff1.bias",
            f"{p}.ff2.weight", f"{p}.ff2.bias",
        ])
    actor_keys.extend([
        "fusion.0.weight", "fusion.0.bias", "fusion.1.weight", "fusion.1.bias",
        "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
        "combat_head.weight", "combat_head.bias",
        "target_query.weight", "target_query.bias",
        "target_key_proj.weight", "target_key_proj.bias",
        "move_head.weight", "move_head.bias",
        "dx_head.weight", "dx_head.bias",
        "dy_head.weight", "dy_head.bias",
    ])
    sd = policy.state_dict()
    buf = io.BytesIO()
    manifest = []
    offset = 0
    for k in actor_keys:
        arr = sd[k].detach().cpu().to(torch.float32).contiguous().numpy()
        raw = arr.tobytes()
        manifest.append({"name": k, "shape": list(arr.shape), "offset": offset, "length": int(arr.size)})
        buf.write(raw)
        offset += arr.size
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    lines = [
        "// Auto-generated by sim/train_mappo_2v2.py — Unified Reactive PvP v5 Higher-Order Transformer MAPPO Actor Weights",
        f"// Meta: {meta}",
        "export interface TensorSlice { name: string; shape: number[]; offset: number; length: number; }",
        f"export const TEAM_SELF_OBS_DIM = {SELF_OBS_DIM};",
        f"export const TEAM_ENT_OBS_DIM = {ENT_OBS_DIM};",
        f"export const TEAM_EMBED_DIM = {policy.embed_dim};",
        f"export const TEAM_HIDDEN_DIM = {policy.hidden_dim};",
        "export const TEAM_WEIGHT_MANIFEST: TensorSlice[] = " + str(manifest).replace("'", '"') + ";",
        f'export const TEAM_WEIGHTS_B64 = "{b64}";',
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# 5. SYMMETRIC 50/50 BLUE+RED EVALUATION & ANTI-PASSIVITY WATCHDOG PROBES
# ==============================================================================
@torch.no_grad()
def evaluate_policy_2v2(
    policy: TeamEntityPointerActorCritic,
    device: torch.device,
    archetypes: Sequence[str] = ("FocusRushers", "ProtectSupport", "KiteAndPoke", "ReactiveCounter", "TacticalMacro"),
    episodes_per_arch: int = 4,
    arena_colosseum: bool = True,
    colosseum_doors: bool = False,
    target_kills: int = 1,
    seed_base: int = 9000,
    eval_1v1_eps: int = 10,
    eval_weapon_rng: str = "stable",
) -> Dict[str, float]:
    policy.eval()
    wins = total = 0
    blue_wins = blue_tot = red_wins = red_tot = 0
    total_my_k = total_op_k = 0
    door_aligns: List[float] = []
    wall_stucks = wall_scrapes = bad_doors = 0
    sz_resets = wasted_buffs = empty_sprints = timeouts_2v2 = 0
    together_combat_ticks = total_combat_ticks = 0
    melee_in_rng_ticks = melee_same_room_ticks = 0
    same_room_stand_ticks = same_room_ticks = 0
    per_arch_wr: Dict[str, float] = {}
    cls_wins: Dict[str, int] = {c: 0 for c in LEGAL_2V2_CLASSES}
    cls_total: Dict[str, int] = {c: 0 for c in LEGAL_2V2_CLASSES}

    eval_comps = list(COMP_POOL_2V2)
    for ai, arch in enumerate(archetypes):
        arch_wins = 0
        for ep in range(episodes_per_arch):
            # Alternate 50% Blue (0) / 50% Red (1) to prove zero directional bias!
            my_team = ep % 2
            c_my = list(eval_comps[(ai * 3 + ep) % len(eval_comps)])
            c_op = list(eval_comps[(ai * 3 + ep + 5) % len(eval_comps)])
            b_cls, r_cls = (c_my, c_op) if my_team == 0 else (c_op, c_my)
            env = BludrutTeamEnv(
                team_size=2,
                blue_classes=b_cls,
                red_classes=r_cls,
                seed=seed_base + ai * 100 + ep,
                target_kills=target_kills,
                arena_colosseum=arena_colosseum,
                colosseum_doors=colosseum_doors,
                weapon_rng_mode=eval_weapon_rng,
            )
            obs_list, _ = env.reset()
            h = torch.zeros(1, 2, policy.hidden_dim, device=device)
            done = False
            my_off = 0 if my_team == 0 else 2
            op_off = 2 if my_team == 0 else 0
            my_idxs = (my_off, my_off + 1)

            while not done:
                my_obs = torch.tensor(np.stack([obs_list[my_off], obs_list[my_off + 1]]), dtype=torch.float32, device=device).unsqueeze(1)
                cm0, tm0, mm0 = env.compute_masks(env.players[my_off])
                cm1, tm1, mm1 = env.compute_masks(env.players[my_off + 1])
                c_a, t_a, m_a, dx_a, dy_a, _, _, h = policy.act_deterministic(
                    my_obs, h,
                    torch.tensor(np.stack([cm0, cm1]), dtype=torch.bool, device=device),
                    torch.tensor(np.stack([tm0, tm1]), dtype=torch.bool, device=device),
                    torch.tensor(np.stack([mm0, mm1]), dtype=torch.bool, device=device),
                )
                prev_cells = [env.players[my_off + s].cell for s in range(2)]
                prev_xy = [(env.players[my_off + s].x, env.players[my_off + s].y) for s in range(2)]
                prev_opp_hops_l = []
                for s in range(2):
                    me_p = env.players[my_off + s]
                    ne_p = env._nearest_alive_enemy(me_p)
                    prev_opp_hops_l.append(CELL_GRAPH_DIST.get((me_p.cell, ne_p.cell), 5) if ne_p is not None else 5)
                actions: List[TeamActionSpec] = [TeamActionSpec()] * 4

                for s in range(2):
                    idx = my_off + s
                    ca = int(c_a[s, 0].item())
                    ta = int(t_a[s, 0].item())
                    ma = int(m_a[s, 0].item())
                    dxi = int(dx_a[s, 0].item())
                    dyi = int(dy_a[s, 0].item())
                    tx, ty = decode_cartesian_move(ma, dxi, dyi)
                    actions[idx] = TeamActionSpec(ca, ta, ma, tx, ty)
                    me = env.players[idx]
                    opp = env._nearest_alive_enemy(me)
                    if me.is_alive and not me.is_stunned and opp:
                        if me.cell != opp.cell and ma > 0:
                            mn = math.hypot(tx, ty)
                            if mn > 1e-4:
                                best_al = None
                                door = env._best_door_to_goal(me, opp.cell)
                                if door is not None:
                                    ddx, ddy = env._door_rel_vec(me, door)
                                    dn = math.hypot(ddx * FLOOR_WIDTH, ddy * FLOOR_HEIGHT)
                                    if dn > 1e-3:
                                        best_al = (tx * ddx * FLOOR_WIDTH + ty * ddy * FLOOR_HEIGHT) / (dn * mn)
                                # If legally retreating to Safezone, align against SZ door too so retreats aren't mis-scored as -1!
                                my_sz = "Enter0" if me.team == 0 else "Enter1"
                                if me.can_enter_sz and me.sz_reset_pending and me.cell != my_sz:
                                    sz_d = env._best_door_to_goal(me, my_sz)
                                    if sz_d is not None:
                                        sdx, sdy = env._door_rel_vec(me, sz_d)
                                        sn = math.hypot(sdx * FLOOR_WIDTH, sdy * FLOOR_HEIGHT)
                                        if sn > 1e-3:
                                            sz_al = (tx * sdx * FLOOR_WIDTH + ty * sdy * FLOOR_HEIGHT) / (sn * mn)
                                            best_al = sz_al if best_al is None else max(best_al, sz_al)
                                if best_al is not None:
                                    door_aligns.append(best_al)
                        elif me.cell == opp.cell:
                            same_room_ticks += 1
                            if ma == 0:
                                same_room_stand_ticks += 1
                            ally = env.players[my_off + (1 - s)]
                            if ally.is_alive:
                                total_combat_ticks += 1
                                if ally.cell == me.cell:
                                    together_combat_ticks += 1
                            if not me.profile.is_ranged:
                                melee_same_room_ticks += 1
                                if abs(me.x - opp.x) <= MELEE_RANGE_X and abs(me.y - opp.y) <= MELEE_RANGE_Y:
                                    melee_in_rng_ticks += 1

                for s in range(2):
                    actions[op_off + s] = select_sparring_team_action(env, env.players[op_off + s], arch)

                obs_list, _, _, done, info = env.step(actions, need_obs_indices=my_idxs, need_critic_indices=())
                for s in range(2):
                    p = env.players[my_off + s]
                    if (
                        p.cell == prev_cells[s]
                        and p.attempted_move
                        and (math.hypot(p.x - prev_xy[s][0], p.y - prev_xy[s][1]) < 2.0 or p.hit_solid_wall)
                    ):
                        wall_stucks += 1
                    elif p.cell == prev_cells[s] and p.scraped_boundary:
                        wall_scrapes += 1
                    if p.cell != prev_cells[s] and p.cell in ("Captain0", "Captain1", "Crossupper", "Resource0A", "Resource1A"):
                        if not any(e.is_alive and e.cell == p.cell for e in env.players if e.team != p.team):
                            bad_doors += 1
                    if p.step_sz_reset_bonus > 0.0:
                        sz_resets += 1
                    if p.step_wasted_buff_pen < 0.0:
                        wasted_buffs += 1
                    if p.step_sprint_started and prev_opp_hops_l[s] >= 2 and not p.can_enter_sz:
                        empty_sprints += 1

            total += 1
            if info["blue_kills"] < target_kills and info["red_kills"] < target_kills:
                timeouts_2v2 += 1
            my_k = info["blue_kills"] if my_team == 0 else info["red_kills"]
            op_k = info["red_kills"] if my_team == 0 else info["blue_kills"]
            total_my_k += my_k
            total_op_k += op_k
            won = info["winner"] == my_team
            if won:
                wins += 1
                arch_wins += 1
            if my_team == 0:
                blue_tot += 1
                blue_wins += int(won)
            else:
                red_tot += 1
                red_wins += int(won)
            my_cls_list = info["blue_classes"] if my_team == 0 else info["red_classes"]
            for cname in my_cls_list:
                if cname in cls_total:
                    cls_total[cname] += 1
                    if won:
                        cls_wins[cname] += 1
        per_arch_wr[arch] = arch_wins / max(1, episodes_per_arch)

    # Symmetric 50/50 Blue+Red 1v1 Eval across all 5 legal Non-OP classes
    wins_1v1 = total_1v1 = 0
    n_legal = len(LEGAL_2V2_CLASSES)
    for ci in range(eval_1v1_eps):
        my_team = ci % 2
        my_idx = ci % n_legal
        op_idx = (ci * 2 + 1) % n_legal
        my_c = [LEGAL_2V2_CLASSES[my_idx], LEGAL_2V2_CLASSES[(my_idx + 1) % n_legal]]
        op_c = [LEGAL_2V2_CLASSES[op_idx], LEGAL_2V2_CLASSES[(op_idx + 1) % n_legal]]
        b_c, r_c = (my_c, op_c) if my_team == 0 else (op_c, my_c)
        arch_1v1 = archetypes[ci % len(archetypes)]
        env1 = BludrutTeamEnv(
            team_size=2,
            blue_classes=b_c,
            red_classes=r_c,
            seed=seed_base + 5000 + ci,
            target_kills=target_kills,
            arena_colosseum=arena_colosseum,
            colosseum_doors=colosseum_doors,
            force_1v1=True,
            weapon_rng_mode=eval_weapon_rng,
        )
        obs1, _ = env1.reset()
        h1 = torch.zeros(1, 1, policy.hidden_dim, device=device)
        done = False
        my_p = 0 if my_team == 0 else 2
        op_p = 2 if my_team == 0 else 0
        while not done:
            b_o = torch.tensor(obs1[my_p], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(1)
            cm, tm, mm = env1.compute_masks(env1.players[my_p])
            c_a, t_a, m_a, dx_a, dy_a, _, _, h1 = policy.act_deterministic(
                b_o, h1,
                torch.tensor(cm, dtype=torch.bool, device=device).unsqueeze(0),
                torch.tensor(tm, dtype=torch.bool, device=device).unsqueeze(0),
                torch.tensor(mm, dtype=torch.bool, device=device).unsqueeze(0),
            )
            ma = int(m_a[0, 0].item())
            tx, ty = decode_cartesian_move(ma, int(dx_a[0, 0].item()), int(dy_a[0, 0].item()))
            a_my = TeamActionSpec(int(c_a[0, 0].item()), int(t_a[0, 0].item()), ma, tx, ty)
            a_op = select_sparring_team_action(env1, env1.players[op_p], arch_1v1)
            acts = [TeamActionSpec()] * 4
            acts[my_p] = a_my
            acts[op_p] = a_op
            obs1, _, _, done, info1 = env1.step(acts, need_obs_indices=(my_p,), need_critic_indices=())
        total_1v1 += 1
        if info1["winner"] == my_team:
            wins_1v1 += 1

    policy.train()
    cls_wrs = {f"cwr_{c}": (cls_wins[c] / max(1, cls_total[c])) for c in LEGAL_2V2_CLASSES}
    return {
        "mean_wr": wins / max(1, total),
        "min_wr": min(per_arch_wr.values()) if per_arch_wr else 0.0,
        "blue_wr": blue_wins / max(1, blue_tot),
        "red_wr": red_wins / max(1, red_tot),
        "wr_1v1": wins_1v1 / max(1, total_1v1),
        "my_kills": total_my_k / max(1, total),
        "op_kills": total_op_k / max(1, total),
        "together_pct": together_combat_ticks / max(1, total_combat_ticks),
        "melee_in_rng_pct": melee_in_rng_ticks / max(1, melee_same_room_ticks),
        "stand_pct": same_room_stand_ticks / max(1, same_room_ticks),
        "door_align": (sum(door_aligns) / len(door_aligns)) if door_aligns else 1.0,
        "wall_stuck_per_ep": wall_stucks / max(1, total),
        "wall_scrape_per_ep": wall_scrapes / max(1, total),
        "bad_door_per_ep": bad_doors / max(1, total),
        "sz_resets": float(sz_resets),
        "wasted_buffs": float(wasted_buffs),
        "empty_sprints": float(empty_sprints),
        "timeouts_2v2": float(timeouts_2v2),
        "timeout_rate": timeouts_2v2 / max(1, total),
        **{f"wr_{k}": v for k, v in per_arch_wr.items()},
        **cls_wrs,
    }


# ==============================================================================
# 6. CTDE MAPPO v4 TRAINING LOOP (50/50 BLUE+RED + PFSP SELF-PLAY LEAGUE)
# ==============================================================================
def load_warmstart_compatible(policy: nn.Module, sd: Dict[str, torch.Tensor], copy_sz_doors: bool = True) -> None:
    """Loads actor weights verbatim, expanding self_encoder/entity_encoder input columns via zero padding."""
    cur = policy.state_dict()
    new_sd: Dict[str, torch.Tensor] = {}
    expanded: List[str] = []
    fresh: List[str] = []
    for k, target_t in cur.items():
        if k not in sd:
            new_sd[k] = target_t
            fresh.append(k)
            continue
        src_t = sd[k].to(device=target_t.device, dtype=target_t.dtype)
        if src_t.shape == target_t.shape:
            new_sd[k] = src_t
        elif (
            k in ("self_encoder.0.weight", "entity_encoder.0.weight")
            and src_t.ndim == 2
            and src_t.shape[0] == target_t.shape[0]
            and src_t.shape[1] < target_t.shape[1]
        ):
            merged = target_t.clone()
            with torch.no_grad():
                merged[:, src_t.shape[1]:].zero_()
                merged[:, :src_t.shape[1]] = src_t
                # Exact door-subspace residual transfer to gated sz_door_delta [44:46] ONLY when upgrading from v4 (dim < 46)!
                # When upgrading v5 (50) -> v6 (52), preserve v5's trained [44:46] verbatim and zero-pad ONLY [50:52]!
                if copy_sz_doors and k == "self_encoder.0.weight" and target_t.shape[1] >= 46 and 21 <= src_t.shape[1] < 46:
                    merged[:, 44:46] = 1.0 * (src_t[:, 17:19] + src_t[:, 19:21])
            new_sd[k] = merged
            expanded.append(f"{k}:{tuple(src_t.shape)}->{tuple(target_t.shape)}")
        else:
            new_sd[k] = target_t
            fresh.append(k)
    policy.load_state_dict(new_sd, strict=True)
    print(f"[✓] Warmstart loaded: expanded={expanded} | fresh_critic/new={len(fresh)}")


def _decode_embedded_b64_sd(b64_str: str, device: torch.device) -> Tuple[Dict[str, torch.Tensor], int]:
    import lzma
    import zlib
    raw_bytes = base64.b64decode(b64_str)
    for decomp in (lzma.decompress, zlib.decompress):
        try:
            raw_bytes = decomp(raw_bytes)
            break
        except Exception:
            pass
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location=device, weights_only=False)
    sd_raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    sd: Dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        if isinstance(v, dict) and v.get("_q8"):
            sd[k] = v["w"].float() * v["s"].float()
        elif isinstance(v, dict) and v.get("_q4"):
            packed = v["w"].to(torch.uint8)
            hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
            lo = (packed & 0x0F).to(torch.int16) - 8
            unpacked = torch.stack([hi, lo], dim=-1).reshape(-1)
            shape = tuple(v["shape"])
            n_el = 1
            for d in shape:
                n_el *= d
            sd[k] = unpacked[:n_el].reshape(shape).float() * v["s"].float()
        elif torch.is_floating_point(v):
            sd[k] = v.float()
        else:
            sd[k] = v
    return sd, len(raw_bytes)


def train_mappo_2v2(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    team_size = 2
    n_slots, actor_dim, critic_dim = get_obs_dims(team_size)

    policy = TeamEntityPointerActorCritic(
        team_size=team_size, hidden_dim=args.hidden_dim, embed_dim=args.embed_dim
    ).to(device)
    warmstart_sd: Optional[Dict[str, torch.Tensor]] = None
    if args.warmstart and Path(args.warmstart).exists():
        ckpt = torch.load(args.warmstart, map_location=device, weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        warmstart_sd = sd
        load_warmstart_compatible(policy, sd)
        print(f"[✓] Warmstart source: {args.warmstart}")
    elif globals().get("BASE_WEIGHTS_B64"):
        sd, n_raw = _decode_embedded_b64_sd(globals()["BASE_WEIGHTS_B64"], device)
        warmstart_sd = sd
        load_warmstart_compatible(policy, sd)
        print(f"[✓] Embedded BASE_WEIGHTS_B64 warmstart ({n_raw:,} bytes)")

    if args.reset_door_weights:
        with torch.no_grad():
            nn.init.normal_(policy.self_encoder[0].weight[:, 17:25], mean=0.0, std=0.15)
            nn.init.normal_(policy.self_encoder[0].weight[:, 34:37], mean=0.0, std=0.15)
        print("[✓] Re-initialized self_encoder door columns [17:25, 34:37] (std=0.15)")

    if 0.0 < args.soften_move_heads < 1.0:
        with torch.no_grad():
            sc = float(args.soften_move_heads)
            policy.dx_head.weight.mul_(sc)
            policy.dx_head.bias.mul_(sc)
            policy.dy_head.weight.mul_(sc)
            policy.dy_head.bias.mul_(sc)
        print(f"[✓] Softened dx_head & dy_head logits by {args.soften_move_heads:.2f}x to revive dx=0 / ±45 bins")

    if 0.0 < args.soften_combat_head < 1.0:
        with torch.no_grad():
            sc = float(args.soften_combat_head)
            policy.combat_head.weight.mul_(sc)
            policy.combat_head.bias.mul_(sc)
        print(f"[✓] Softened combat_head logits by {args.soften_combat_head:.2f}x to un-saturate empty-room buff discipline")

    # Uniform 1x LR across actor & critic (prevents 3x LR advantage shock on converged targeting/combat heads!)
    # Split actor vs critic param groups so --critic-warmup freezes actor bit-exact while fresh recurrent critic converges.
    critic_params = [p for name, p in policy.named_parameters() if name.startswith("critic_")]
    actor_params = [p for name, p in policy.named_parameters() if not name.startswith("critic_")]
    optimizer = optim.Adam(
        [
            {"params": actor_params, "lr": args.lr, "lr_mult": 1.0, "role": "actor"},
            {"params": critic_params, "lr": args.lr, "lr_mult": 1.0, "role": "critic"},
        ],
        eps=1e-5,
    )
    if args.critic_warmup > 0:
        print(f"[✓] Critic warmup enabled: Actor frozen bit-exact for U1..U{args.critic_warmup} while Recurrent Critic converges")
    val_norm = ValueNormalizer()

    # PFSP Self-Play League Pool (maxlen=24, tracks win-rate per snapshot!)
    league_pool: List[Dict[str, torch.Tensor]] = []
    league_wins: List[float] = []
    league_games: List[float] = []
    cur_opp_snap_idx = -1
    opp_policy = TeamEntityPointerActorCritic(
        team_size=team_size, hidden_dim=args.hidden_dim, embed_dim=args.embed_dim
    ).to(device)
    opp_policy.load_state_dict(policy.state_dict())
    opp_policy.eval()

    # Optional Frozen League Anchor opponent (e.g., v4.1 U450 pure zero-pad) to prevent 2v2 H2H drift!
    anchor_policy: Optional[TeamEntityPointerActorCritic] = None
    anchor_wins = 0.0
    anchor_games = 0.0
    has_ext_anchor = bool((args.league_anchor and Path(args.league_anchor).exists()) or globals().get("ANCHOR_WEIGHTS_B64"))
    if args.league_anchor_prob > 0.0 and (has_ext_anchor or warmstart_sd is not None):
        anchor_policy = TeamEntityPointerActorCritic(
            team_size=team_size, hidden_dim=args.hidden_dim, embed_dim=args.embed_dim
        ).to(device)
        if args.league_anchor and Path(args.league_anchor).exists():
            ackpt = torch.load(args.league_anchor, map_location=device, weights_only=False)
            asd = ackpt["model"] if isinstance(ackpt, dict) and "model" in ackpt else ackpt
            load_warmstart_compatible(anchor_policy, asd, copy_sz_doors=False)
            print(f"[✓] Frozen League Anchor loaded: {args.league_anchor} (prob={args.league_anchor_prob:.2f})")
        elif globals().get("ANCHOR_WEIGHTS_B64"):
            asd, n_araw = _decode_embedded_b64_sd(globals()["ANCHOR_WEIGHTS_B64"], device)
            load_warmstart_compatible(anchor_policy, asd, copy_sz_doors=False)
            print(f"[✓] Frozen League Anchor embedded ({n_araw:,} bytes, prob={args.league_anchor_prob:.2f})")
        else:
            load_warmstart_compatible(anchor_policy, warmstart_sd, copy_sz_doors=False)
            print(f"[✓] Frozen League Anchor cloned in-RAM from warmstart (0 extra bytes, pure zero-pad, prob={args.league_anchor_prob:.2f})")
        anchor_policy.eval()

    def _select_pfsp_snapshot() -> int:
        if not league_pool:
            return -1
        weights = []
        for w, g in zip(league_wins, league_games):
            wr = w / max(1.0, g)
            weights.append(((1.0 - wr) ** 2) + 0.08)
        tot = sum(weights)
        r = random.random() * tot
        for idx_s, wt in enumerate(weights):
            r -= wt
            if r <= 0.0:
                return idx_s
        return len(league_pool) - 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "bludrut_mappo_2v2_best.pt"
    latest_ckpt_path = out_dir / "bludrut_mappo_2v2_latest.pt"

    blue_fixed = [resolve_class_name(x) for x in args.blue_comp.split(",")] if args.blue_comp else None
    red_fixed = [resolve_class_name(x) for x in args.red_comp.split(",")] if args.red_comp else None

    archetypes = [
        "TacticalMacro", "TacticalMacro", "TacticalMacro", "TacticalMacro", "TacticalMacro",
        "ReactiveCounter", "ReactiveCounter", "ReactiveCounter", "ReactiveCounter", "ReactiveCounter",
        "KiteAndPoke", "KiteAndPoke", "KiteAndPoke", "KiteAndPoke",
        "FocusRushers", "FocusRushers", "FocusRushers",
        "ProtectSupport", "ProtectSupport", "ProtectSupport",
    ]
    envs: List[BludrutTeamEnv] = []
    env_modes: List[str] = []
    env_agent_team: List[int] = []   # 50% Blue (0) / 50% Red (1) per env!
    obs_envs: List[List[np.ndarray]] = []
    cobs_envs: List[List[np.ndarray]] = []

    n_colo_mix = int(round(args.num_envs * args.colosseum_mix)) if (not args.arena_colosseum and args.colosseum_mix > 0.0) else 0
    if n_colo_mix > 0:
        print(f"[✓] Mixed-Stage Rollout active: {args.num_envs - n_colo_mix} Full-Map envs + {n_colo_mix} Pure Colosseum 2v2 envs")
    for ei in range(args.num_envs):
        is_colo_env = args.arena_colosseum or (ei >= args.num_envs - n_colo_mix)
        env = BludrutTeamEnv(
            team_size=team_size,
            blue_classes=blue_fixed,
            red_classes=red_fixed,
            randomize_comps=(blue_fixed is None),
            seed=args.seed + ei * 17,
            target_kills=args.target_kills,
            arena_colosseum=is_colo_env,
            colosseum_doors=args.colosseum_doors if args.arena_colosseum else False,
            prob_1v1=0.0 if (not args.arena_colosseum and is_colo_env) else args.prob_1v1,
            weapon_rng_mode=args.weapon_rng,
        )
        o, co = env.reset()
        envs.append(env)
        if anchor_policy is not None and random.random() < args.league_anchor_prob:
            env_modes.append("LeagueAnchor")
        else:
            env_modes.append(archetypes[ei % len(archetypes)])
        env_agent_team.append(ei % 2)  # exact 50/50 split from update 1!
        obs_envs.append(o)
        cobs_envs.append(co)

    B = args.num_envs * team_size
    T = args.rollout_steps
    n_tgt = 1 + n_slots

    h_me = torch.zeros(1, B, args.hidden_dim, device=device)
    hc_me = torch.zeros(1, B, args.hidden_dim, device=device)
    h_opp = torch.zeros(1, B, args.hidden_dim, device=device)
    prev_dones = np.zeros(B, dtype=np.float32)

    buf_obs = np.zeros((B, T, actor_dim), dtype=np.float32)
    buf_cobs = np.zeros((B, T, critic_dim), dtype=np.float32)
    buf_cmask = np.zeros((B, T, 5), dtype=bool)
    buf_tmask = np.zeros((B, T, 5, n_tgt), dtype=bool)
    buf_mmask = np.zeros((B, T, 3), dtype=bool)
    buf_cact = np.zeros((B, T), dtype=np.int64)
    buf_tact = np.zeros((B, T), dtype=np.int64)
    buf_mact = np.zeros((B, T), dtype=np.int64)
    buf_dx = np.zeros((B, T), dtype=np.int64)
    buf_dy = np.zeros((B, T), dtype=np.int64)
    buf_logp = np.zeros((B, T), dtype=np.float32)
    buf_val = np.zeros((B, T), dtype=np.float32)
    buf_rew = np.zeros((B, T), dtype=np.float32)
    buf_done = np.zeros((B, T), dtype=np.float32)
    buf_active = np.zeros((B, T), dtype=np.float32)
    buf_demo_mask = np.zeros((B, T), dtype=np.float32)
    buf_demo_m = np.zeros((B, T), dtype=np.int64)
    buf_demo_dx = np.zeros((B, T), dtype=np.int64)
    buf_demo_dy = np.zeros((B, T), dtype=np.int64)
    buf_h_init = np.zeros((B, args.hidden_dim), dtype=np.float32)
    buf_hc_init = np.zeros((B, args.hidden_dim), dtype=np.float32)

    best_score = -1.0
    t_start = time.time()
    recent_wins: deque = deque(maxlen=150)

    stage_name = (
        "Stage1-Colosseum-v5"
        if (args.arena_colosseum and not args.colosseum_doors)
        else ("Stage2-Doors-v5" if args.arena_colosseum else "Stage3-FullMap-v5")
    )
    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[MAPPO v5 LongHorizon+RecCritic] {stage_name} | device={device} | params={n_params:,} | "
        f"envs={args.num_envs} (B={B}) | T={T} chunk={args.chunk_len} | gamma={args.gamma:.4f} lam={args.gae_lambda:.3f} | "
        f"updates={args.num_updates} | kills={args.target_kills} rng={args.weapon_rng} prob_1v1={args.prob_1v1:.2f} sp={args.selfplay_prob:.2f}"
    )

    for upd in range(1, args.num_updates + 1):
        frac = (upd - 1) / max(1, args.num_updates - 1)
        cur_lr = args.lr * (1.0 - 0.65 * frac)
        in_critic_warmup = upd <= args.critic_warmup
        for pg in optimizer.param_groups:
            if in_critic_warmup and pg.get("role") == "actor":
                pg["lr"] = 0.0
            else:
                pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
        cur_ent_coef = args.ent_coef * (1.0 - 0.55 * frac)
        cur_sp_prob = args.selfplay_prob if upd >= args.selfplay_warmup else 0.0
        if (not in_critic_warmup) and args.bc_coef > 0.0 and upd <= args.bc_anneal_end:
            bc_span = max(1, args.bc_anneal_end - args.critic_warmup)
            bc_prog = (upd - args.critic_warmup - 1) / float(bc_span)
            cur_bc_coef = args.bc_coef * max(0.0, 1.0 - bc_prog)
        else:
            cur_bc_coef = 0.0
        if cur_bc_coef <= 0.0:
            buf_demo_mask.fill(0.0)

        # Refresh PFSP self-play league pool (snapshot every 15 updates, rotate opp every 5 updates!)
        if cur_sp_prob > 0.0:
            if len(league_pool) == 0 or upd % 15 == 0:
                if len(league_pool) >= 24:
                    league_pool.pop(0)
                    league_wins.pop(0)
                    league_games.pop(0)
                league_pool.append({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()})
                league_wins.append(1.0)
                league_games.append(2.0)
            if cur_opp_snap_idx < 0 or upd % 5 == 0:
                cur_opp_snap_idx = _select_pfsp_snapshot()
                opp_policy.load_state_dict(league_pool[cur_opp_snap_idx])
                opp_policy.eval()

        buf_h_init[:] = h_me[0].detach().cpu().numpy()
        buf_hc_init[:] = hc_me[0].detach().cpu().numpy()

        # ---------------- ROLLOUT COLLECTION (50/50 BLUE+RED) ----------------
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                cur_obs = np.empty((B, actor_dim), dtype=np.float32)
                cur_cobs = np.empty((B, critic_dim), dtype=np.float32)
                cur_cm = np.empty((B, 5), dtype=bool)
                cur_tm = np.empty((B, 5, n_tgt), dtype=bool)
                cur_mm = np.empty((B, 3), dtype=bool)
                for ei, env in enumerate(envs):
                    my_off = 0 if env_agent_team[ei] == 0 else team_size
                    for s in range(team_size):
                        bi = ei * team_size + s
                        pi = my_off + s
                        cur_obs[bi] = obs_envs[ei][pi]
                        cur_cobs[bi] = cobs_envs[ei][pi]
                        cm, tm, mm = env.compute_masks(env.players[pi])
                        cur_cm[bi], cur_tm[bi], cur_mm[bi] = cm, tm, mm
                        buf_active[bi, t] = 1.0 if env.players[pi].is_active_in_match else 0.0
                        if cur_bc_coef > 0.0:
                            has_d, dm, ddx, ddy = compute_jumpstart_move_target(env, env.players[pi], mm)
                            buf_demo_mask[bi, t] = 1.0 if has_d else 0.0
                            buf_demo_m[bi, t] = dm
                            buf_demo_dx[bi, t] = ddx
                            buf_demo_dy[bi, t] = ddy

                buf_obs[:, t] = cur_obs
                buf_cobs[:, t] = cur_cobs
                buf_cmask[:, t] = cur_cm
                buf_tmask[:, t] = cur_tm
                buf_mmask[:, t] = cur_mm
                buf_done[:, t] = prev_dones

                d_t = torch.tensor(prev_dones, dtype=torch.float32, device=device).unsqueeze(1)
                c_a, t_a, m_a, dx_a, dy_a, logp, _, val, h_me, hc_me = policy.get_action_and_value(
                    torch.tensor(cur_obs, device=device).unsqueeze(1),
                    h_me,
                    torch.tensor(cur_cm, device=device).unsqueeze(1),
                    torch.tensor(cur_tm, device=device).unsqueeze(1),
                    torch.tensor(cur_mm, device=device).unsqueeze(1),
                    torch.tensor(cur_cobs, device=device).unsqueeze(1),
                    hc_in=hc_me,
                    dones=d_t,
                )

                c_np = c_a[:, 0].cpu().numpy()
                t_np = t_a[:, 0].cpu().numpy()
                m_np = m_a[:, 0].cpu().numpy()
                dx_np = dx_a[:, 0].cpu().numpy()
                dy_np = dy_a[:, 0].cpu().numpy()

                buf_cact[:, t] = c_np
                buf_tact[:, t] = t_np
                buf_mact[:, t] = m_np
                buf_dx[:, t] = dx_np
                buf_dy[:, t] = dy_np
                buf_logp[:, t] = logp[:, 0].cpu().numpy()
                buf_val[:, t] = val[:, 0].cpu().numpy()

                # Batched PFSP Self-Play & Frozen League Anchor opponent forward
                sp_envs = [ei for ei, m in enumerate(env_modes) if m == "SelfPlay"]
                anc_envs = [ei for ei, m in enumerate(env_modes) if m == "LeagueAnchor"] if anchor_policy is not None else []
                sp_acts: Dict[int, List[TeamActionSpec]] = {}
                for grp_envs, grp_pol in ((sp_envs, opp_policy), (anc_envs, anchor_policy)):
                    if not grp_envs or grp_pol is None:
                        continue
                    o_obs_l, o_cm_l, o_tm_l, o_mm_l, o_idx = [], [], [], [], []
                    for ei in grp_envs:
                        env = envs[ei]
                        op_off = team_size if env_agent_team[ei] == 0 else 0
                        for s in range(team_size):
                            pi = op_off + s
                            o_obs_l.append(obs_envs[ei][pi])
                            cm, tm, mm = env.compute_masks(env.players[pi])
                            o_cm_l.append(cm)
                            o_tm_l.append(tm)
                            o_mm_l.append(mm)
                            o_idx.append(ei * team_size + s)
                    h_sub = h_opp[:, o_idx, :]
                    oc, ot, om, odx, ody, h_sub_out = grp_pol.act_stochastic(
                        torch.tensor(np.stack(o_obs_l), dtype=torch.float32, device=device).unsqueeze(1),
                        h_sub,
                        torch.tensor(np.stack(o_cm_l), dtype=torch.bool, device=device),
                        torch.tensor(np.stack(o_tm_l), dtype=torch.bool, device=device),
                        torch.tensor(np.stack(o_mm_l), dtype=torch.bool, device=device),
                        temperature=0.65,
                    )
                    h_opp[:, o_idx, :] = h_sub_out
                    for k_i, ei in enumerate(grp_envs):
                        acts_o = []
                        for s in range(team_size):
                            j = k_i * team_size + s
                            ma = int(om[j, 0].item())
                            tx, ty = decode_cartesian_move(ma, int(odx[j, 0].item()), int(ody[j, 0].item()))
                            acts_o.append(TeamActionSpec(int(oc[j, 0].item()), int(ot[j, 0].item()), ma, tx, ty))
                        sp_acts[ei] = acts_o

                next_dones = np.zeros(B, dtype=np.float32)
                for ei, env in enumerate(envs):
                    my_team = env_agent_team[ei]
                    my_off = 0 if my_team == 0 else team_size
                    op_off = team_size if my_team == 0 else 0
                    actions: List[TeamActionSpec] = [TeamActionSpec()] * (2 * team_size)

                    for s in range(team_size):
                        bi = ei * team_size + s
                        ma = int(m_np[bi])
                        tx, ty = decode_cartesian_move(ma, int(dx_np[bi]), int(dy_np[bi]))
                        actions[my_off + s] = TeamActionSpec(int(c_np[bi]), int(t_np[bi]), ma, tx, ty)

                    if ei in sp_acts:
                        for s in range(team_size):
                            actions[op_off + s] = sp_acts[ei][s]
                        need_obs = (0, 1, 2, 3)
                    else:
                        for s in range(team_size):
                            actions[op_off + s] = select_sparring_team_action(env, env.players[op_off + s], env_modes[ei])
                        need_obs = (my_off, my_off + 1)
                    need_crit = (my_off, my_off + 1)

                    n_obs, n_cobs, rews, done, info = env.step(
                        actions, need_obs_indices=need_obs, need_critic_indices=need_crit
                    )
                    for s in range(team_size):
                        buf_rew[ei * team_size + s, t] = rews[my_off + s]

                    if done:
                        won_f = 1.0 if info["winner"] == my_team else 0.0
                        recent_wins.append(won_f)
                        if env_modes[ei] == "SelfPlay" and 0 <= cur_opp_snap_idx < len(league_wins):
                            league_wins[cur_opp_snap_idx] += won_f
                            league_games[cur_opp_snap_idx] += 1.0
                        elif env_modes[ei] == "LeagueAnchor":
                            anchor_wins += won_f
                            anchor_games += 1.0
                        o_reset, co_reset = env.reset()
                        obs_envs[ei] = o_reset
                        cobs_envs[ei] = co_reset
                        env_agent_team[ei] = 1 - my_team  # Alternate Blue <-> Red every episode!
                        for s in range(team_size):
                            next_dones[ei * team_size + s] = 1.0
                            h_opp[:, ei * team_size + s, :] = 0.0
                        r_mode = random.random()
                        anc_p = args.league_anchor_prob if anchor_policy is not None else 0.0
                        if r_mode < anc_p:
                            env_modes[ei] = "LeagueAnchor"
                        elif r_mode < anc_p + cur_sp_prob and len(league_pool) > 0:
                            env_modes[ei] = "SelfPlay"
                        else:
                            env_modes[ei] = random.choice(archetypes)
                    else:
                        obs_envs[ei] = n_obs
                        cobs_envs[ei] = n_cobs
                prev_dones = next_dones

            # Bootstrap value (Recurrent Attention CTDE Critic)
            last_cobs = np.empty((B, critic_dim), dtype=np.float32)
            for ei in range(args.num_envs):
                my_off = 0 if env_agent_team[ei] == 0 else team_size
                for s in range(team_size):
                    last_cobs[ei * team_size + s] = cobs_envs[ei][my_off + s]
            d_last = torch.tensor(prev_dones, dtype=torch.float32, device=device).unsqueeze(1)
            next_val_t, _ = policy.encode_critic(
                torch.tensor(last_cobs, device=device).unsqueeze(1), hc_me, d_last
            )
            next_val = next_val_t[:, 0].cpu().numpy()

        # ---------------- GAE COMPUTATION (WITH VALUE NORMALIZATION) ----------------
        denorm_val = val_norm.denormalize(buf_val)
        denorm_next_val = val_norm.denormalize(next_val)
        adv = np.zeros((B, T), dtype=np.float32)
        last_gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                next_nonterm = 1.0 - prev_dones
                nv = denorm_next_val
            else:
                next_nonterm = 1.0 - buf_done[:, t + 1]
                nv = denorm_val[:, t + 1]
            delta = buf_rew[:, t] + args.gamma * nv * next_nonterm - denorm_val[:, t]
            last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
            adv[:, t] = last_gae
        returns = adv + denorm_val
        active_flat = buf_active > 0.5
        if np.any(active_flat):
            val_norm.update(returns[active_flat])
            a_mean = float(adv[active_flat].mean())
            a_std = float(adv[active_flat].std()) + 1e-8
        else:
            a_mean = float(adv.mean())
            a_std = float(adv.std()) + 1e-8
        adv_norm = (adv - a_mean) / a_std
        ret_norm = val_norm.normalize(returns).astype(np.float32)

        # ---------------- RECURRENT CHUNKED PPO UPDATE ----------------
        policy.train()
        chunk_len = args.chunk_len
        n_chunks_per_stream = T // chunk_len

        with torch.no_grad():
            chunk_h = torch.zeros((B, n_chunks_per_stream, args.hidden_dim), device=device)
            chunk_hc = torch.zeros((B, n_chunks_per_stream, args.hidden_dim), device=device)
            h_cur = torch.tensor(buf_h_init, device=device).unsqueeze(0)
            hc_cur = torch.tensor(buf_hc_init, device=device).unsqueeze(0)
            for ci in range(n_chunks_per_stream):
                chunk_h[:, ci] = h_cur[0]
                chunk_hc[:, ci] = hc_cur[0]
                t0, t1 = ci * chunk_len, (ci + 1) * chunk_len
                d_slice = torch.tensor(buf_done[:, t0:t1], device=device)
                _, _, h_cur = policy.encode_backbone(
                    torch.tensor(buf_obs[:, t0:t1], device=device), h_cur, d_slice,
                )
                _, hc_cur = policy.encode_critic(
                    torch.tensor(buf_cobs[:, t0:t1], device=device), hc_cur, d_slice,
                )

        N_seq = B * n_chunks_per_stream
        s_obs = torch.tensor(buf_obs.reshape(N_seq, chunk_len, actor_dim), device=device)
        s_cobs = torch.tensor(buf_cobs.reshape(N_seq, chunk_len, critic_dim), device=device)
        s_cm = torch.tensor(buf_cmask.reshape(N_seq, chunk_len, 5), device=device)
        s_tm = torch.tensor(buf_tmask.reshape(N_seq, chunk_len, 5, n_tgt), device=device)
        s_mm = torch.tensor(buf_mmask.reshape(N_seq, chunk_len, 3), device=device)
        s_ca = torch.tensor(buf_cact.reshape(N_seq, chunk_len), device=device)
        s_ta = torch.tensor(buf_tact.reshape(N_seq, chunk_len), device=device)
        s_ma = torch.tensor(buf_mact.reshape(N_seq, chunk_len), device=device)
        s_dx = torch.tensor(buf_dx.reshape(N_seq, chunk_len), device=device)
        s_dy = torch.tensor(buf_dy.reshape(N_seq, chunk_len), device=device)
        s_old_lp = torch.tensor(buf_logp.reshape(N_seq, chunk_len), device=device)
        s_old_val = torch.tensor(buf_val.reshape(N_seq, chunk_len), device=device)
        s_adv = torch.tensor(adv_norm.reshape(N_seq, chunk_len), device=device)
        s_ret = torch.tensor(ret_norm.reshape(N_seq, chunk_len), device=device)
        s_done = torch.tensor(buf_done.reshape(N_seq, chunk_len), device=device)
        s_active = torch.tensor(buf_active.reshape(N_seq, chunk_len), device=device)
        s_demo_mask = torch.tensor(buf_demo_mask.reshape(N_seq, chunk_len), device=device) if cur_bc_coef > 0.0 else None
        s_demo_m = torch.tensor(buf_demo_m.reshape(N_seq, chunk_len), device=device) if cur_bc_coef > 0.0 else None
        s_demo_dx = torch.tensor(buf_demo_dx.reshape(N_seq, chunk_len), device=device) if cur_bc_coef > 0.0 else None
        s_demo_dy = torch.tensor(buf_demo_dy.reshape(N_seq, chunk_len), device=device) if cur_bc_coef > 0.0 else None
        s_h = chunk_h.reshape(N_seq, args.hidden_dim)
        s_hc = chunk_hc.reshape(N_seq, args.hidden_dim)

        mb_size = max(1, N_seq // args.num_minibatches)
        approx_kl_val = pg_loss_val = vf_loss_val = ent_val = bc_loss_val = 0.0
        demo_cnt_upd = int(buf_demo_mask.sum()) if cur_bc_coef > 0.0 else 0
        early_stop = False

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N_seq, device=device)
            for start in range(0, N_seq, mb_size):
                idx = perm[start:start + mb_size]
                if cur_bc_coef > 0.0 and s_demo_mask is not None and s_demo_m is not None and s_demo_dx is not None and s_demo_dy is not None:
                    _, _, _, _, _, new_lp, ent, new_val, _, _, bc_nll = policy.get_action_and_value(
                        s_obs[idx], s_h[idx].unsqueeze(0),
                        s_cm[idx], s_tm[idx], s_mm[idx], s_cobs[idx],
                        hc_in=s_hc[idx].unsqueeze(0),
                        c_act=s_ca[idx], t_act=s_ta[idx], m_act=s_ma[idx],
                        dx_act=s_dx[idx], dy_act=s_dy[idx], dones=s_done[idx],
                        demo_m=s_demo_m[idx], demo_dx=s_demo_dx[idx], demo_dy=s_demo_dy[idx],
                    )
                else:
                    _, _, _, _, _, new_lp, ent, new_val, _, _ = policy.get_action_and_value(
                        s_obs[idx], s_h[idx].unsqueeze(0),
                        s_cm[idx], s_tm[idx], s_mm[idx], s_cobs[idx],
                        hc_in=s_hc[idx].unsqueeze(0),
                        c_act=s_ca[idx], t_act=s_ta[idx], m_act=s_ma[idx],
                        dx_act=s_dx[idx], dy_act=s_dy[idx], dones=s_done[idx],
                    )
                    bc_nll = None
                act_m = s_active[idx]
                act_den = act_m.sum().clamp(min=1.0)

                log_ratio = new_lp - s_old_lp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((((ratio - 1.0) - log_ratio) * act_m).sum() / act_den).item()
                if (not in_critic_warmup) and args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                    early_stop = True
                    break

                pg1 = -s_adv[idx] * ratio
                pg2 = -s_adv[idx] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = (torch.max(pg1, pg2) * act_m).sum() / act_den

                v_clipped = s_old_val[idx] + torch.clamp(new_val - s_old_val[idx], -args.clip_coef, args.clip_coef)
                vf1 = (new_val - s_ret[idx]) ** 2
                vf2 = (v_clipped - s_ret[idx]) ** 2
                vf_loss = 0.5 * (torch.max(vf1, vf2) * act_m).sum() / act_den

                ent_loss = (ent * act_m).sum() / act_den
                bc_term = torch.tensor(0.0, device=device)
                if (not in_critic_warmup) and cur_bc_coef > 0.0 and bc_nll is not None and s_demo_mask is not None:
                    dm_mb = s_demo_mask[idx] * act_m
                    dm_sum = dm_mb.sum()
                    if dm_sum.item() > 0.5:
                        bc_mean = (bc_nll * dm_mb).sum() / dm_sum.clamp(min=1.0)
                        dm_scale = min(1.0, dm_sum.item() / 16.0)
                        bc_term = (cur_bc_coef * dm_scale) * bc_mean
                        bc_loss_val = bc_mean.item()
                if in_critic_warmup:
                    loss = args.vf_coef * vf_loss
                else:
                    loss = pg_loss + args.vf_coef * vf_loss - cur_ent_coef * ent_loss + bc_term

                optimizer.zero_grad()
                loss.backward()
                if in_critic_warmup:
                    for p_a in actor_params:
                        p_a.grad = None
                use_col_boost = (not in_critic_warmup) and (args.new_sensor_lr_mult > 1.0)
                if use_col_boost:
                    with torch.no_grad():
                        prev_self_new = policy.self_encoder[0].weight[:, 50:].clone()
                        prev_ent_new = policy.entity_encoder[0].weight[:, 36:].clone()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                if use_col_boost:
                    # v6.3 True Adam effective LR boost ONLY on new v6/v6.3 sensor columns (self[50:57], ent[36:38]):
                    # Adam normalizes raw grad scaling out, so scaling the post-step delta yields an exact mult*LR!
                    extra = float(args.new_sensor_lr_mult) - 1.0
                    with torch.no_grad():
                        w_s = policy.self_encoder[0].weight
                        if w_s.shape[1] > 50:
                            w_s[:, 50:].add_(w_s[:, 50:] - prev_self_new, alpha=extra)
                        w_e = policy.entity_encoder[0].weight
                        if w_e.shape[1] > 36:
                            w_e[:, 36:].add_(w_e[:, 36:] - prev_ent_new, alpha=extra)

                approx_kl_val = approx_kl
                pg_loss_val = pg_loss.item()
                vf_loss_val = vf_loss.item()
                ent_val = ent_loss.item()
            if early_stop:
                break

        if upd == 1 or upd % args.log_interval == 0:
            elapsed = max(1e-3, time.time() - t_start)
            sps = (upd * B * T) / elapsed
            roll_wr = (sum(recent_wins) / len(recent_wins) * 100.0) if recent_wins else 0.0
            anc_str = f" AncWR={anchor_wins/anchor_games*100:4.0f}%({int(anchor_games)})" if anchor_games > 0 else ""
            bc_str = f" BC={bc_loss_val:.2f}({demo_cnt_upd},c={cur_bc_coef:.2f})" if cur_bc_coef > 0.0 else ""
            print(
                f"U{upd:04d}/{args.num_updates} | SPS={sps:6.0f} | RollWR={roll_wr:5.1f}%{anc_str}{bc_str} | "
                f"PG={pg_loss_val:+.4f} VF={vf_loss_val:.3f} Ent={ent_val:.2f} KL={approx_kl_val:.4f}",
                flush=True,
            )

        if upd % args.eval_interval == 0 or upd == args.num_updates:
            ev = evaluate_policy_2v2(
                policy, device,
                episodes_per_arch=args.eval_eps,
                arena_colosseum=args.arena_colosseum,
                colosseum_doors=args.colosseum_doors,
                target_kills=args.target_kills,
                eval_1v1_eps=10,
                eval_weapon_rng="stable",
            )
            doors_active = not (args.arena_colosseum and not args.colosseum_doors)
            score = (
                0.45 * ev["mean_wr"]
                + 0.25 * ev["min_wr"]
                + 0.15 * ev.get("wr_1v1", 0.5)
                + 0.10 * min(ev["blue_wr"], ev["red_wr"])
                - 0.20 * ev.get("stand_pct", 0.0)
                - 0.25 * ev.get("timeout_rate", 0.0)
                - 0.0012 * min(150.0, ev["wall_stuck_per_ep"])
                - 0.0008 * min(150.0, ev.get("wall_scrape_per_ep", 0.0))
                + 0.025 * min(10.0, ev.get("sz_resets", 0.0))
                - 0.004 * min(40.0, ev.get("wasted_buffs", 0.0))
                - 0.002 * min(60.0, ev.get("empty_sprints", 0.0))
            )
            if doors_active:
                score += (
                    0.35 * max(-1.0, min(1.0, ev["door_align"]))
                    + 0.12 * ev.get("together_pct", 0.0)
                    - 0.015 * min(15.0, ev.get("bad_door_per_ep", 0.0))
                )
            print(
                f"  [EVAL U{upd}] 2v2={ev['mean_wr']*100:.1f}% (B={ev['blue_wr']*100:.0f}%/R={ev['red_wr']*100:.0f}%) "
                f"Min={ev['min_wr']*100:.1f}% 1v1={ev['wr_1v1']*100:.0f}% TO={int(ev.get('timeouts_2v2', 0))} "
                f"(FR={ev['wr_FocusRushers']*100:.0f}% PS={ev['wr_ProtectSupport']*100:.0f}% "
                f"KP={ev['wr_KiteAndPoke']*100:.0f}% RC={ev['wr_ReactiveCounter']*100:.0f}% "
                f"TM={ev.get('wr_TacticalMacro', 0.0)*100:.0f}%) | "
                f"Cls(W={ev['cwr_Battle Warrior']*100:.0f}% B={ev['cwr_Battle Bard']*100:.0f}% "
                f"N={ev['cwr_Classic Ninja']*100:.0f}% D={ev['cwr_Classic Defender']*100:.0f}% "
                f"DL={ev['cwr_Classic Dragonlord']*100:.0f}%) | "
                f"Tog={ev['together_pct']*100:.0f}% MelRng={ev['melee_in_rng_pct']*100:.0f}% Stand={ev['stand_pct']*100:.0f}% | "
                f"Door={ev['door_align']:+.2f} Stuck={ev['wall_stuck_per_ep']:.1f} "
                f"Scrape={ev['wall_scrape_per_ep']:.1f} BadDoor={ev['bad_door_per_ep']:.1f} "
                f"SzRet={int(ev.get('sz_resets', 0))} WstBuf={int(ev.get('wasted_buffs', 0))} EmpSp={int(ev.get('empty_sprints', 0))}",
                flush=True,
            )
            torch.save({"model": policy.state_dict(), "update": upd, "eval": ev}, latest_ckpt_path)
            if upd in (250, 350):
                snap_path = out_dir / f"bludrut_mappo_2v2_u{upd}.pt"
                torch.save({"model": policy.state_dict(), "update": upd, "eval": ev}, snap_path)
                print(f"  [📸 SNAPSHOT] Saved {snap_path}", flush=True)
            door_ok = (not doors_active) or ((ev["door_align"] >= 0.45) and (ev.get("timeout_rate", 0.0) <= 0.10)) or (best_score < -0.5)
            if door_ok and score >= best_score:
                best_score = score
                torch.save({"model": policy.state_dict(), "update": upd, "eval": ev}, best_ckpt_path)
                if args.export_ts:
                    export_weights_2v2_ts(policy, Path(args.export_ts), {"stage": stage_name, "update": upd, **ev})
                    print(f"  [★ NEW BEST] Saved {best_ckpt_path} & exported {args.export_ts}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CTDE MAPPO v5 Higher-Order Transformer+Cartesian Trainer (Unified 1v1+2v2)")
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--chunk-len", type=int, default=64)
    p.add_argument("--num-updates", type=int, default=600)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--embed-dim", type=int, default=96)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--prob-1v1", type=float, default=0.30)
    p.add_argument("--weapon-rng", type=str, default="stable", choices=["stable", "unstable"])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--gae-lambda", type=float, default=0.975)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.010)
    p.add_argument("--target-kl", type=float, default=0.030)
    p.add_argument("--selfplay-prob", type=float, default=0.50)
    p.add_argument("--selfplay-warmup", type=int, default=100)
    p.add_argument("--target-kills", type=int, default=1)
    p.add_argument("--arena-colosseum", action="store_true")
    p.add_argument("--colosseum-doors", action="store_true")
    p.add_argument("--blue-comp", type=str, default="")
    p.add_argument("--red-comp", type=str, default="")
    p.add_argument("--warmstart", type=str, default="")
    p.add_argument("--league-anchor", type=str, default="")
    p.add_argument("--league-anchor-prob", type=float, default=0.0)
    p.add_argument("--critic-warmup", type=int, default=0)
    p.add_argument("--colosseum-mix", type=float, default=0.0)
    p.add_argument("--bc-coef", type=float, default=0.0)
    p.add_argument("--bc-anneal-end", type=int, default=0)
    p.add_argument("--new-sensor-lr-mult", type=float, default=1.0)
    p.add_argument("--reset-door-weights", action="store_true")
    p.add_argument("--soften-move-heads", type=float, default=1.0)
    p.add_argument("--soften-combat-head", type=float, default=1.0)
    p.add_argument("--out-dir", type=str, default="sim/weights/mappo_v4_stage1")
    p.add_argument("--export-ts", type=str, default="src/ai/weights_2v2.ts")
    p.add_argument("--eval-interval", type=int, default=40)
    p.add_argument("--eval-eps", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train_mappo_2v2(build_arg_parser().parse_args())
