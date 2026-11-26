#!/usr/bin/env python3
"""
sim/train_mappo_2v2.py
CTDE MAPPO Training, Evaluation & TypeScript Weight Exporter for 2v2 (and 3v3-ready) Bludrut Brawl.

Key Architecture Highlights:
  - Parameter-Shared Role-Conditioned Entity-Set Actor:
      * self_encoder(33 -> 64)
      * shared entity_encoder(22 -> 64) with separate Masked Ally Pool (64) & Masked Enemy Pool (64)
      * fusion(192 -> 128) -> GRU(128, 128) + residual skip -> 256-dim head input
      * Decoupled Heads: combat(5), entity-pointer target(1+N), move(3), dir(16), dist(4)
      * Entity-Pointer Target Head uses bilinear dot-product over [self_feat, ent_emb_0..N-1],
        strictly masked by skill tgt type & Taunt, scaling zero-shot from 2v2 to 3v3!
  - Centralized CTDE Critic:
      * 124-dim (2v2) global state (actor obs + all agents' CDs/SP + team kills/alive/HP/room advantage)
  - Multi-Archetype 2v2 Scripted Sparring Teams (all 6 verified Non-OP classes) + MAPPO League Self-Play
  - 3-Stage Curriculum: Stage 1 (Colosseum 2v2), Stage 2 (Colosseum+Doors), Stage 3 (Full 16-Screen 2v2)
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
    get_obs_dims,
    skill_in_range,
)
from sim.combat.classes import COMP_POOL_2V2, LEGAL_2V2_CLASSES, NUM_CLASSES, resolve_class_name
from sim.world.bludrut_map import CELL_GRAPH_DIST

# ==============================================================================
# 1. DISCRETE MOVEMENT TABLES (1:1 WITH TYPESCRIPT RUNTIME v3)
# ==============================================================================
NUM_MOVE_DIRS = 16
DIR_DX = [math.cos(2.0 * math.pi * k / NUM_MOVE_DIRS) for k in range(NUM_MOVE_DIRS)]
DIR_DY = [math.sin(2.0 * math.pi * k / NUM_MOVE_DIRS) for k in range(NUM_MOVE_DIRS)]

NUM_MOVE_DISTS = 5
MOVE_DIST_PX = [40.0, 100.0, 200.0, 340.0, 480.0]
MOVE_DIST_SCALE = [d / MAX_DISP_PX for d in MOVE_DIST_PX]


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
# 2. UNIFIED REACTIVE PvP v3 ACTOR-CRITIC (1v1 + 2v2, 3v3-READY)
# ==============================================================================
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
            nn.Tanh(),
        )
        self.entity_encoder = nn.Sequential(
            _ortho_init(nn.Linear(ENT_OBS_DIM, embed_dim)),
            nn.LayerNorm(embed_dim),
            nn.Tanh(),
        )
        # Query Attention Pooling over valid enemy slots (replaces blurry mean-pooling!)
        self.enemy_attn_q = _ortho_init(nn.Linear(embed_dim, embed_dim), std=1.0)
        self.enemy_attn_k = _ortho_init(nn.Linear(embed_dim, embed_dim), std=1.0)

        # Fusion of [self_feat (E), ally_pool (E), enemy_attn_pool (E)] -> hidden_dim (H)
        self.fusion = nn.Sequential(
            _ortho_init(nn.Linear(embed_dim * 3, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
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
        self.move_head = _ortho_init(nn.Linear(head_dim, 3), std=0.01)
        self.dir_head = _ortho_init(nn.Linear(head_dim, NUM_MOVE_DIRS), std=0.01)
        self.dist_head = _ortho_init(nn.Linear(head_dim, NUM_MOVE_DISTS), std=0.01)

        # Centralized CTDE Critic with LayerNorm
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(self.critic_obs_dim, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            _ortho_init(nn.Linear(256, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def _select_class_combat_logits(self, head_in: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Selects the dedicated 5-dim combat head for each agent's class_id (obs[:, :, 37:43])."""
        B, T, _ = head_in.shape
        all_logits = self.combat_head(head_in).view(B, T, NUM_CLASSES, 5)
        cls_id = obs[:, :, 37:43].argmax(dim=-1)  # [B, T]
        gather_idx = cls_id.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, 5)
        return all_logits.gather(dim=2, index=gather_idx).squeeze(2)  # [B, T, 5]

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
        ent_valid = ent_raw[:, :, :, 0:1].clamp(0.0, 1.0)   # feat 0 = is_valid
        ent_is_ally = ent_raw[:, :, :, 2:3].clamp(0.0, 1.0) # feat 2 = is_ally
        ent_emb = self.entity_encoder(ent_raw)              # [B, T, N, E]

        ally_w = ent_valid * ent_is_ally
        ally_pool = (ent_emb * ally_w).sum(dim=2) / ally_w.sum(dim=2).clamp(min=1.0)

        # Query Attention Pooling on valid enemies
        enemy_mask = (ent_valid * (1.0 - ent_is_ally)).squeeze(-1) > 0.5  # [B, T, N]
        eq = self.enemy_attn_q(self_feat)                                 # [B, T, E]
        ek = self.enemy_attn_k(ent_emb)                                   # [B, T, N, E]
        attn_scores = (eq.unsqueeze(2) * ek).sum(dim=-1) / math.sqrt(float(self.embed_dim))  # [B, T, N]
        has_enemy = enemy_mask.any(dim=-1, keepdim=True)                  # [B, T, 1]
        safe_scores = attn_scores.masked_fill(~enemy_mask, -1e9)
        attn_w = torch.softmax(safe_scores, dim=-1) * enemy_mask.float()  # [B, T, N]
        attn_w = attn_w * has_enemy.float()
        enemy_pool = (ent_emb * attn_w.unsqueeze(-1)).sum(dim=2)          # [B, T, E]

        fused = self.fusion(torch.cat([self_feat, ally_pool, enemy_pool], dim=-1))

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

        head_in = torch.cat([fused, gru_out], dim=-1)       # [B, T, 2H]
        cand_emb = torch.cat([self_feat.unsqueeze(2), ent_emb], dim=2)  # [B, T, 1+N, E]
        return head_in, cand_emb, h_out

    def _compute_target_logits(self, head_in: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        q = self.target_query(head_in)                 # [B, T, E]
        k = self.target_key_proj(cand_emb)             # [B, T, 1+N, E]
        return (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(float(self.embed_dim))  # [B, T, 1+N]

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
        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if t_mask.dim() == 3:
            t_mask = t_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)

        c_logits = self._select_class_combat_logits(head_in, obs).masked_fill(~c_mask, -1e9)
        c_act = c_logits.argmax(dim=-1)

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = self._compute_target_logits(head_in, cand_emb).masked_fill(~active_t_mask, -1e9)
        t_act = t_logits.argmax(dim=-1)

        m_logits = self.move_head(head_in).masked_fill(~m_mask, -1e9)
        m_act = m_logits.argmax(dim=-1)
        dir_act = self.dir_head(head_in).argmax(dim=-1)
        dist_act = self.dist_head(head_in).argmax(dim=-1)
        return c_act, t_act, m_act, dir_act, dist_act, c_logits, m_logits, h_out

    @torch.no_grad()
    def act_stochastic(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        t_mask: torch.Tensor,
        m_mask: torch.Tensor,
        temperature: float = 0.7,
    ):
        """Stochastic sampling for diverse Self-Play league opponents."""
        head_in, cand_emb, h_out = self.encode_backbone(obs, h_in)
        if c_mask.dim() == 2:
            c_mask = c_mask.unsqueeze(1)
        if t_mask.dim() == 3:
            t_mask = t_mask.unsqueeze(1)
        if m_mask.dim() == 2:
            m_mask = m_mask.unsqueeze(1)

        inv_t = 1.0 / max(0.05, temperature)
        c_logits = (self._select_class_combat_logits(head_in, obs) * inv_t).masked_fill(~c_mask, -1e9)
        c_act = torch.distributions.Categorical(logits=c_logits).sample()

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = (self._compute_target_logits(head_in, cand_emb) * inv_t).masked_fill(~active_t_mask, -1e9)
        t_act = torch.distributions.Categorical(logits=t_logits).sample()

        m_logits = (self.move_head(head_in) * inv_t).masked_fill(~m_mask, -1e9)
        m_act = torch.distributions.Categorical(logits=m_logits).sample()
        dir_act = torch.distributions.Categorical(logits=self.dir_head(head_in) * inv_t).sample()
        dist_act = torch.distributions.Categorical(logits=self.dist_head(head_in) * inv_t).sample()
        return c_act, t_act, m_act, dir_act, dist_act, h_out

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_mask: torch.Tensor,
        t_mask: torch.Tensor,
        m_mask: torch.Tensor,
        critic_obs: torch.Tensor,
        c_act: Optional[torch.Tensor] = None,
        t_act: Optional[torch.Tensor] = None,
        m_act: Optional[torch.Tensor] = None,
        dir_act: Optional[torch.Tensor] = None,
        dist_act: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
    ):
        head_in, cand_emb, h_out = self.encode_backbone(obs, h_in, dones)

        c_logits = self._select_class_combat_logits(head_in, obs).masked_fill(~c_mask, -1e9)
        c_dist = torch.distributions.Categorical(logits=c_logits)
        if c_act is None:
            c_act = c_dist.sample()

        idx_gather = c_act.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, t_mask.shape[-1])
        active_t_mask = t_mask.gather(dim=2, index=idx_gather).squeeze(2)
        t_logits = self._compute_target_logits(head_in, cand_emb).masked_fill(~active_t_mask, -1e9)
        t_dist = torch.distributions.Categorical(logits=t_logits)
        if t_act is None:
            t_act = t_dist.sample()

        m_logits = self.move_head(head_in).masked_fill(~m_mask, -1e9)
        m_dist = torch.distributions.Categorical(logits=m_logits)
        if m_act is None:
            m_act = m_dist.sample()

        dir_dist = torch.distributions.Categorical(logits=self.dir_head(head_in))
        if dir_act is None:
            dir_act = dir_dist.sample()

        dist_dist = torch.distributions.Categorical(logits=self.dist_head(head_in))
        if dist_act is None:
            dist_act = dist_dist.sample()

        t_active = ((c_act > 0) & (active_t_mask.sum(dim=-1) > 1)).float()
        c_active = (c_mask.sum(dim=-1) > 1).float()
        is_moving = (m_act > 0).float()

        log_prob = (
            c_dist.log_prob(c_act) * c_active
            + t_dist.log_prob(t_act) * t_active
            + m_dist.log_prob(m_act)
            + dir_dist.log_prob(dir_act) * is_moving
            + dist_dist.log_prob(dist_act) * is_moving
        )
        # Per-head normalized entropy: prevents 16-dir / 5-dist movement noise from drowning combat_head & move_head!
        entropy = (
            (c_dist.entropy() / math.log(5.0)) * c_active
            + 0.50 * (t_dist.entropy() / math.log(float(t_logits.shape[-1]))) * t_active
            + (m_dist.entropy() / math.log(3.0))
            + 0.35 * (dir_dist.entropy() / math.log(float(NUM_MOVE_DIRS))) * is_moving
            + 0.35 * (dist_dist.entropy() / math.log(float(NUM_MOVE_DISTS))) * is_moving
        )
        value = self.critic(critic_obs).squeeze(-1)
        return c_act, t_act, m_act, dir_act, dist_act, log_prob, entropy, value, h_out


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
    """
    Strong multi-class 1v1 & 2v2 scripted sparring archetypes for curriculum & benchmark eval:
      - FocusRushers: Both agents focus lowest-HP / support target, smart class rotations
      - ProtectSupport: Tank/Melee peels nearest enemy to ally; Support kites 500-750px & heals/buffs
      - KiteAndPoke: Maintains max skill range, retreats at low HP, abuses ranged stuns/DoTs
      - ReactiveCounter: Y-jukes melee engages, respects/swaps off On Guard, combos Ninja S2->S3,
                         and regroups with lagging ally at B1 before entering Mid!
    """
    if not me.is_active_in_match or not me.is_alive or me.is_stunned or me.is_resting:
        return TeamActionSpec(0, 0, 0, 0.0, 0.0)
    c_mask, t_mask, m_mask = env.compute_masks(me)

    targets = env.get_target_list(me)
    allies = [p for p in env.players if p.team == me.team and p.is_active_in_match and p.is_alive]
    enemies = [p for p in env.players if p.team != me.team and p.is_active_in_match and p.is_alive]
    if not enemies:
        return TeamActionSpec(0, 0, 0, 0.0, 0.0)

    # Pick focus enemy (ReactiveCounter swaps away from healthy On Guard targets when another enemy is present!)
    same_room_enemies = [e for e in enemies if e.cell == me.cell]
    if same_room_enemies:
        if archetype == "ReactiveCounter":
            def _rc_key(e: TeamEntity) -> float:
                pen = 0.45 if ("On Guard" in e.active_auras and e.hp > 0.30 * e.max_hp) else 0.0
                sup_bonus = -0.15 if e.profile.is_support else 0.0
                return (e.hp / e.max_hp) + pen + sup_bonus
            focus_enemy = min(same_room_enemies, key=_rc_key)
        elif archetype == "FocusRushers":
            focus_enemy = min(same_room_enemies, key=lambda e: (e.hp / e.max_hp) - (0.15 if e.profile.is_support else 0.0))
        else:
            focus_enemy = min(same_room_enemies, key=lambda e: math.hypot(e.x - me.x, e.y - me.y))
    else:
        focus_enemy = min(enemies, key=lambda e: CELL_GRAPH_DIST.get((me.cell, e.cell), 9))

    focus_idx = targets.index(focus_enemy)
    wounded_ally = min(
        [a for a in allies if a.cell == me.cell],
        key=lambda a: a.hp / a.max_hp,
        default=me,
    )
    wounded_ally_idx = targets.index(wounded_ally)

    # --- 1. COMBAT & TARGET SELECTION (CLASS-AWARE + REACTIVE COUNTERPLAY) ---
    combat_act = 0
    target_act = focus_idx
    cls = me.role_name
    enemy_has_og = ("On Guard" in focus_enemy.active_auras) and (focus_enemy.hp > 0.30 * focus_enemy.max_hp)
    hold_nuke = (archetype == "ReactiveCounter") and enemy_has_og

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
        elif ("Prepared Strike" not in me.active_auras) and _try_cast(3, 0):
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
        elif ("Drums of War" not in me.active_auras) and _try_cast(1, 0):
            pass
        elif ("Dissonance" not in focus_enemy.active_auras) and _try_cast(4, focus_idx):
            pass
        elif _try_cast(2, focus_idx):
            pass
    elif cls == "Classic Ninja":
        if ("Thin Air" not in me.active_auras) and me.mp >= 45.0 and _try_cast(4, 0):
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
        elif (not hold_nuke) and _try_cast(3, focus_idx):  # Retaliation 3.3x nuke (hold vs On Guard!)
            pass
        elif ("Crushed" not in focus_enemy.active_auras) and _try_cast(2, focus_idx):
            pass
        elif _try_cast(1, focus_idx):
            pass
    elif cls == "Classic Dragonlord":
        if me.hp < 0.75 * me.max_hp and _try_cast(3, focus_idx):  # Lifestealer
            pass
        elif (not hold_nuke) and (me.mp < 55.0 or "Cursed Blood" not in focus_enemy.active_auras) and _try_cast(4, focus_idx):
            pass
        elif _try_cast(1, focus_idx):  # Cleave 2-target AoE
            pass
        elif _try_cast(2, focus_idx):  # Heated Blade
            pass

    # --- 2. MOVEMENT SELECTION (DOOR-AWARE + B1 REGROUP + Y-JUKE COUNTERPLAY) ---
    if me.cell != focus_enemy.cell:
        # Non-OP 2v2 B1 Regroup: ReactiveCounter / ProtectSupport waits at B1 for lagging ally before pushing Mid!
        other_allies = [a for a in allies if a.ent_id != me.ent_id]
        if other_allies and archetype in ("ReactiveCounter", "ProtectSupport"):
            ally = other_allies[0]
            my_h = CELL_GRAPH_DIST.get((me.cell, "Crosslower"), 5)
            al_h = CELL_GRAPH_DIST.get((ally.cell, "Crosslower"), 5)
            b1_cell = "Morale0A" if me.team == 0 else "Morale1A"
            if me.cell == b1_cell and al_h > my_h and env.round_stall_timer < 18.0:
                return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
        door = env._best_door_to_goal(me, focus_enemy.cell)
        if door is not None:
            dx_n, dy_n = env._door_rel_vec(me, door)
            tx, ty = _vec_to_dir_dist(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT)
            mv = 2 if (m_mask[2] and math.hypot(dx_n * FLOOR_WIDTH, dy_n * FLOOR_HEIGHT) > 150.0) else 1
            return TeamActionSpec(combat_act, target_act, mv, tx, ty)
        return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)

    # Same room movement
    dx = focus_enemy.x - me.x
    dy = focus_enemy.y - me.y
    dist = math.hypot(dx, dy)
    want_kite = (
        me.profile.is_ranged
        or (archetype == "KiteAndPoke" and me.hp < 0.65 * me.max_hp)
        or (archetype == "ProtectSupport" and me.profile.is_support)
        or (archetype == "ReactiveCounter" and enemy_has_og and not me.profile.is_tank)
    )

    # ReactiveCounter Y-juke: sidestep enemy melee Y-band while on GCD/cooldown!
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

    # Melee gap-closing (predicts enemy velocity slightly in ReactiveCounter!)
    pred_dx = dx + (focus_enemy.vx * 0.25 if archetype == "ReactiveCounter" else 0.0)
    pred_dy = dy + (focus_enemy.vy * 0.25 if archetype == "ReactiveCounter" else 0.0)
    if abs(dx) <= MELEE_RANGE_X - 45.0 and abs(dy) <= MELEE_RANGE_Y - 6.0:
        return TeamActionSpec(combat_act, target_act, 0, 0.0, 0.0)
    tx, ty = _vec_to_dir_dist(pred_dx, pred_dy)
    mv = 2 if (m_mask[2] and dist > 200.0) else 1
    return TeamActionSpec(combat_act, target_act, mv, tx, ty)


# ==============================================================================
# 4. TYPESCRIPT WEIGHT EXPORTER (src/ai/weights_2v2.ts)
# ==============================================================================
def export_weights_2v2_ts(policy: TeamEntityPointerActorCritic, out_path: Path, meta: Dict[str, object]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    actor_keys = [
        "self_encoder.0.weight", "self_encoder.0.bias", "self_encoder.1.weight", "self_encoder.1.bias",
        "entity_encoder.0.weight", "entity_encoder.0.bias", "entity_encoder.1.weight", "entity_encoder.1.bias",
        "enemy_attn_q.weight", "enemy_attn_q.bias",
        "enemy_attn_k.weight", "enemy_attn_k.bias",
        "fusion.0.weight", "fusion.0.bias", "fusion.1.weight", "fusion.1.bias",
        "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
        "combat_head.weight", "combat_head.bias",
        "target_query.weight", "target_query.bias",
        "target_key_proj.weight", "target_key_proj.bias",
        "move_head.weight", "move_head.bias",
        "dir_head.weight", "dir_head.bias",
        "dist_head.weight", "dist_head.bias",
    ]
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
        "// Auto-generated by sim/train_mappo_2v2.py — Pure RL 2v2 Entity-Pointer MAPPO Actor Weights",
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
# 5. EVALUATION & WATCHDOG PROBES
# ==============================================================================
@torch.no_grad()
def evaluate_policy_2v2(
    policy: TeamEntityPointerActorCritic,
    device: torch.device,
    archetypes: Sequence[str] = ("FocusRushers", "ProtectSupport", "KiteAndPoke", "ReactiveCounter"),
    episodes_per_arch: int = 4,
    arena_colosseum: bool = True,
    colosseum_doors: bool = False,
    target_kills: int = 3,
    seed_base: int = 9000,
    eval_1v1_eps: int = 5,
) -> Dict[str, float]:
    policy.eval()
    wins = 0
    total = 0
    total_bk = 0
    total_rk = 0
    total_heal_events = 0
    total_cc_events = 0
    door_aligns: List[float] = []
    wall_stucks = 0
    wall_scrapes = 0
    bad_doors = 0
    together_combat_ticks = 0
    total_combat_ticks = 0
    melee_in_rng_ticks = 0
    melee_same_room_ticks = 0
    per_arch_wr: Dict[str, float] = {}
    cls_wins: Dict[str, int] = {c: 0 for c in LEGAL_2V2_CLASSES}
    cls_total: Dict[str, int] = {c: 0 for c in LEGAL_2V2_CLASSES}

    for ai, arch in enumerate(archetypes):
        arch_wins = 0
        for ep in range(episodes_per_arch):
            env = BludrutTeamEnv(
                team_size=2,
                randomize_comps=True,
                seed=seed_base + ai * 100 + ep,
                target_kills=target_kills,
                arena_colosseum=arena_colosseum,
                colosseum_doors=colosseum_doors,
                weapon_rng_mode="stable",  # Zero coin-flip noise for reliable BEST checkpoint selection (training stays 0-60 unstable!)
            )
            obs_list, _ = env.reset()
            h_blue = torch.zeros(1, 2, policy.hidden_dim, device=device)
            done = False
            while not done:
                prev_cells = [env.players[0].cell, env.players[1].cell]
                prev_xy = [(env.players[0].x, env.players[0].y), (env.players[1].x, env.players[1].y)]
                b_obs = torch.tensor(np.stack(obs_list[:2]), dtype=torch.float32, device=device).unsqueeze(1)
                masks = [env.compute_masks(env.players[s]) for s in range(2)]
                c_m = torch.tensor(np.stack([m[0] for m in masks]), dtype=torch.bool, device=device)
                t_m = torch.tensor(np.stack([m[1] for m in masks]), dtype=torch.bool, device=device)
                m_m = torch.tensor(np.stack([m[2] for m in masks]), dtype=torch.bool, device=device)

                c_a, t_a, m_a, d_a, ds_a, _, _, h_blue = policy.act_deterministic(b_obs, h_blue, c_m, t_m, m_m)
                actions: List[TeamActionSpec] = []
                for s in range(2):
                    ca = int(c_a[s, 0].item())
                    ta = int(t_a[s, 0].item())
                    ma = int(m_a[s, 0].item())
                    da = int(d_a[s, 0].item())
                    dsa = int(ds_a[s, 0].item())
                    scale = MOVE_DIST_SCALE[dsa]
                    dx = DIR_DX[da] * scale if ma > 0 else 0.0
                    dy = DIR_DY[da] * scale if ma > 0 else 0.0
                    actions.append(TeamActionSpec(ca, ta, ma, dx, dy))
                    me = env.players[s]
                    opp = env._nearest_alive_enemy(me)
                    if me.is_alive and not me.is_stunned and opp:
                        if me.cell != opp.cell and ma > 0:
                            door = env._best_door_to_goal(me, opp.cell)
                            if door is not None:
                                ddx, ddy = env._door_rel_vec(me, door)
                                dn = math.hypot(ddx * FLOOR_WIDTH, ddy * FLOOR_HEIGHT)
                                if dn > 1e-3:
                                    door_aligns.append((DIR_DX[da] * ddx * FLOOR_WIDTH + DIR_DY[da] * ddy * FLOOR_HEIGHT) / dn)
                        elif me.cell == opp.cell:
                            ally = env.players[1 - s]
                            if ally.is_alive:
                                total_combat_ticks += 1
                                if ally.cell == me.cell:
                                    together_combat_ticks += 1
                            if not me.profile.is_ranged:
                                melee_same_room_ticks += 1
                                if abs(me.x - opp.x) <= MELEE_RANGE_X and abs(me.y - opp.y) <= MELEE_RANGE_Y:
                                    melee_in_rng_ticks += 1
                for s in range(2, 4):
                    actions.append(select_sparring_team_action(env, env.players[s], arch))
                obs_list, _, _, done, info = env.step(actions)
                for s in range(2):
                    if env.players[s].step_ally_heal_done > 0.0 or env.players[s].step_ally_shield_done > 0.0:
                        total_heal_events += 1
                    total_cc_events += env.players[s].step_cc_applied
                    if (
                        env.players[s].cell == prev_cells[s]
                        and env.players[s].attempted_move
                        and (
                            math.hypot(env.players[s].x - prev_xy[s][0], env.players[s].y - prev_xy[s][1]) < 2.0
                            or env.players[s].hit_solid_wall
                        )
                    ):
                        wall_stucks += 1
                    elif env.players[s].cell == prev_cells[s] and env.players[s].scraped_boundary:
                        wall_scrapes += 1
                    if env.players[s].cell != prev_cells[s] and env.players[s].cell in ("Captain0", "Captain1", "Crossupper"):
                        if not any(e.is_alive and e.cell == env.players[s].cell for e in env.players if e.team != env.players[s].team):
                            bad_doors += 1
            total += 1
            total_bk += info["blue_kills"]
            total_rk += info["red_kills"]
            won = info["winner"] == 0
            if won:
                wins += 1
                arch_wins += 1
            for cname in info["blue_classes"]:
                if cname in cls_total:
                    cls_total[cname] += 1
                    if won:
                        cls_wins[cname] += 1
        per_arch_wr[arch] = arch_wins / max(1, episodes_per_arch)

    # Evaluate 1v1 across all 5 legal Non-OP classes (using same unified policy!)
    wins_1v1 = 0
    total_1v1 = 0
    n_legal = len(LEGAL_2V2_CLASSES)
    for ci in range(eval_1v1_eps):
        b_idx = ci % n_legal
        r_idx = (ci * 2 + 1) % n_legal
        b_cls = LEGAL_2V2_CLASSES[b_idx]
        r_cls = LEGAL_2V2_CLASSES[r_idx]
        arch_1v1 = archetypes[ci % len(archetypes)]
        env1 = BludrutTeamEnv(
            team_size=2,
            blue_classes=[b_cls, LEGAL_2V2_CLASSES[(b_idx + 1) % n_legal]],
            red_classes=[r_cls, LEGAL_2V2_CLASSES[(r_idx + 1) % n_legal]],
            seed=seed_base + 5000 + ci,
            target_kills=target_kills,
            arena_colosseum=arena_colosseum,
            colosseum_doors=colosseum_doors,
            force_1v1=True,
            weapon_rng_mode="stable",
        )
        obs1, _ = env1.reset()
        h1 = torch.zeros(1, 1, policy.hidden_dim, device=device)
        done = False
        while not done:
            b_o = torch.tensor(obs1[0], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(1)
            cm, tm, mm = env1.compute_masks(env1.players[0])
            c_a, t_a, m_a, d_a, ds_a, _, _, h1 = policy.act_deterministic(
                b_o, h1,
                torch.tensor(cm, dtype=torch.bool, device=device).unsqueeze(0),
                torch.tensor(tm, dtype=torch.bool, device=device).unsqueeze(0),
                torch.tensor(mm, dtype=torch.bool, device=device).unsqueeze(0),
            )
            ma = int(m_a[0, 0].item())
            da = int(d_a[0, 0].item())
            sc = MOVE_DIST_SCALE[int(ds_a[0, 0].item())]
            a0 = TeamActionSpec(int(c_a[0, 0].item()), int(t_a[0, 0].item()), ma, DIR_DX[da] * sc if ma > 0 else 0.0, DIR_DY[da] * sc if ma > 0 else 0.0)
            r0 = select_sparring_team_action(env1, env1.players[2], arch_1v1)
            obs1, _, _, done, info1 = env1.step([a0, TeamActionSpec(), r0, TeamActionSpec()])
        total_1v1 += 1
        if info1["winner"] == 0:
            wins_1v1 += 1

    policy.train()
    cls_wrs = {f"cwr_{c}": (cls_wins[c] / max(1, cls_total[c])) for c in LEGAL_2V2_CLASSES}
    return {
        "mean_wr": wins / max(1, total),
        "min_wr": min(per_arch_wr.values()) if per_arch_wr else 0.0,
        "wr_1v1": wins_1v1 / max(1, total_1v1),
        "blue_kills": total_bk / max(1, total),
        "red_kills": total_rk / max(1, total),
        "ally_support_per_ep": total_heal_events / max(1, total),
        "cc_per_ep": total_cc_events / max(1, total),
        "together_pct": together_combat_ticks / max(1, total_combat_ticks),
        "melee_in_rng_pct": melee_in_rng_ticks / max(1, melee_same_room_ticks),
        "door_align": (sum(door_aligns) / len(door_aligns)) if door_aligns else 1.0,
        "wall_stuck_per_ep": wall_stucks / max(1, total),
        "wall_scrape_per_ep": wall_scrapes / max(1, total),
        "bad_door_per_ep": bad_doors / max(1, total),
        **{f"wr_{k}": v for k, v in per_arch_wr.items()},
        **cls_wrs,
    }


# ==============================================================================
# 6. CTDE MAPPO TRAINING LOOP
# ==============================================================================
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
    if args.warmstart and Path(args.warmstart).exists():
        ckpt = torch.load(args.warmstart, map_location=device)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        policy.load_state_dict(sd, strict=True)
        print(f"[✓] Loaded warmstart checkpoint: {args.warmstart}")
    elif globals().get("BASE_WEIGHTS_B64"):
        import zlib
        raw_bytes = base64.b64decode(globals()["BASE_WEIGHTS_B64"])
        try:
            raw_bytes = zlib.decompress(raw_bytes)
        except zlib.error:
            pass
        ckpt = torch.load(io.BytesIO(raw_bytes), map_location=device)
        sd_raw = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        sd = {}
        for k, v in sd_raw.items():
            if isinstance(v, dict) and v.get("_q8"):
                sd[k] = v["w"].float() * v["s"].float()
            elif torch.is_floating_point(v):
                sd[k] = v.float()
            else:
                sd[k] = v
        policy.load_state_dict(sd, strict=True)
        print(f"[✓] Loaded embedded BASE_WEIGHTS_B64 warmstart ({len(raw_bytes):,} bytes)")

    if args.reset_door_weights:
        with torch.no_grad():
            nn.init.normal_(policy.self_encoder[0].weight[:, 17:25], mean=0.0, std=0.35)
            nn.init.normal_(policy.self_encoder[0].weight[:, 34:37], mean=0.0, std=0.35)
        print("[✓] Re-initialized self_encoder door columns [17:25, 34:37] (std=0.35) for clean Stage 1->2/3 transfer")

    # Separate 3x LR for sparse per-class combat_head (each class head only fires on ~5% of ticks due to GCD x 5 classes)
    combat_params = list(policy.combat_head.parameters())
    combat_ids = {id(p) for p in combat_params}
    base_params = [p for p in policy.parameters() if id(p) not in combat_ids]
    optimizer = optim.Adam(
        [
            {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
            {"params": combat_params, "lr": args.lr * 3.0, "lr_mult": 3.0},
        ],
        eps=1e-5,
    )
    val_norm = ValueNormalizer()

    # League snapshot pool for MAPPO self-play (maxlen=20, stochastic temp=0.7)
    league_pool: deque = deque(maxlen=20)
    opp_policy = TeamEntityPointerActorCritic(
        team_size=team_size, hidden_dim=args.hidden_dim, embed_dim=args.embed_dim
    ).to(device)
    opp_policy.load_state_dict(policy.state_dict())
    opp_policy.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "bludrut_mappo_2v2_best.pt"
    latest_ckpt_path = out_dir / "bludrut_mappo_2v2_latest.pt"

    blue_fixed = [resolve_class_name(x) for x in args.blue_comp.split(",")] if args.blue_comp else None
    red_fixed = [resolve_class_name(x) for x in args.red_comp.split(",")] if args.red_comp else None

    # Weighted sparring pool: 40% KiteAndPoke, 35% ReactiveCounter, 15% FocusRushers, 10% ProtectSupport
    archetypes = [
        "KiteAndPoke", "KiteAndPoke", "KiteAndPoke", "KiteAndPoke",
        "KiteAndPoke", "KiteAndPoke", "KiteAndPoke", "KiteAndPoke",
        "ReactiveCounter", "ReactiveCounter", "ReactiveCounter", "ReactiveCounter",
        "ReactiveCounter", "ReactiveCounter", "ReactiveCounter",
        "FocusRushers", "FocusRushers", "FocusRushers",
        "ProtectSupport", "ProtectSupport",
    ]
    envs: List[BludrutTeamEnv] = []
    env_modes: List[str] = []
    obs_envs: List[List[np.ndarray]] = []
    cobs_envs: List[List[np.ndarray]] = []

    for ei in range(args.num_envs):
        env = BludrutTeamEnv(
            team_size=team_size,
            blue_classes=blue_fixed,
            red_classes=red_fixed,
            randomize_comps=(blue_fixed is None),
            seed=args.seed + ei * 17,
            target_kills=args.target_kills,
            arena_colosseum=args.arena_colosseum,
            colosseum_doors=args.colosseum_doors,
            prob_1v1=args.prob_1v1,
        )
        o, co = env.reset()
        envs.append(env)
        env_modes.append(archetypes[ei % len(archetypes)])
        obs_envs.append(o)
        cobs_envs.append(co)

    B = args.num_envs * team_size  # Parameter-shared Blue agent streams: env_i * 2 + slot_s
    T = args.rollout_steps
    n_tgt = 1 + n_slots

    h_blue = torch.zeros(1, B, args.hidden_dim, device=device)
    h_red = torch.zeros(1, B, args.hidden_dim, device=device)
    prev_dones = np.zeros(B, dtype=np.float32)

    # Pre-allocate rollout buffers
    buf_obs = np.zeros((B, T, actor_dim), dtype=np.float32)
    buf_cobs = np.zeros((B, T, critic_dim), dtype=np.float32)
    buf_cmask = np.zeros((B, T, 5), dtype=bool)
    buf_tmask = np.zeros((B, T, 5, n_tgt), dtype=bool)
    buf_mmask = np.zeros((B, T, 3), dtype=bool)
    buf_cact = np.zeros((B, T), dtype=np.int64)
    buf_tact = np.zeros((B, T), dtype=np.int64)
    buf_mact = np.zeros((B, T), dtype=np.int64)
    buf_dir = np.zeros((B, T), dtype=np.int64)
    buf_dist = np.zeros((B, T), dtype=np.int64)
    buf_logp = np.zeros((B, T), dtype=np.float32)
    buf_val = np.zeros((B, T), dtype=np.float32)      # normalized critic output
    buf_rew = np.zeros((B, T), dtype=np.float32)
    buf_done = np.zeros((B, T), dtype=np.float32)
    buf_active = np.zeros((B, T), dtype=np.float32)   # 0 for inactive slot 1 in 1v1 episodes
    buf_h_init = np.zeros((B, args.hidden_dim), dtype=np.float32)

    best_score = -1.0
    t_start = time.time()
    recent_wins: deque = deque(maxlen=100)

    stage_name = (
        "Stage1-Colosseum-v3"
        if (args.arena_colosseum and not args.colosseum_doors)
        else ("Stage2-Doors-v3" if args.arena_colosseum else "Stage3-FullMap-v3")
    )
    print(
        f"[MAPPO v3] {stage_name} | device={device} | envs={args.num_envs} (B={B}) | "
        f"T={T} | updates={args.num_updates} | E={args.embed_dim} H={args.hidden_dim} | "
        f"actor={actor_dim} critic={critic_dim} | prob_1v1={args.prob_1v1:.2f}"
    )

    for upd in range(1, args.num_updates + 1):
        frac = (upd - 1) / max(1, args.num_updates - 1)
        # Linear LR & sharp Entropy annealing (0.010 -> 0.0015) so movement & skill heads converge cleanly
        cur_lr = args.lr * (1.0 - 0.65 * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
        cur_ent_coef = args.ent_coef * (1.0 - 0.85 * frac)
        cur_sp_prob = args.selfplay_prob if upd >= args.selfplay_warmup else 0.0

        # Refresh self-play snapshot periodically
        if cur_sp_prob > 0.0 and (len(league_pool) == 0 or upd % 25 == 0):
            league_pool.append({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()})
            opp_policy.load_state_dict(random.choice(list(league_pool)))
            opp_policy.eval()

        buf_h_init[:] = h_blue[0].detach().cpu().numpy()

        # ---------------- ROLLOUT COLLECTION ----------------
        policy.eval()
        with torch.no_grad():
            for t in range(T):
                # Pack Blue agents [B, actor_dim]
                cur_obs = np.empty((B, actor_dim), dtype=np.float32)
                cur_cobs = np.empty((B, critic_dim), dtype=np.float32)
                cur_cm = np.empty((B, 5), dtype=bool)
                cur_tm = np.empty((B, 5, n_tgt), dtype=bool)
                cur_mm = np.empty((B, 3), dtype=bool)
                for ei, env in enumerate(envs):
                    for s in range(team_size):
                        bi = ei * team_size + s
                        cur_obs[bi] = obs_envs[ei][s]
                        cur_cobs[bi] = cobs_envs[ei][s]
                        cm, tm, mm = env.compute_masks(env.players[s])
                        cur_cm[bi], cur_tm[bi], cur_mm[bi] = cm, tm, mm
                        buf_active[bi, t] = 1.0 if env.players[s].is_active_in_match else 0.0

                buf_obs[:, t] = cur_obs
                buf_cobs[:, t] = cur_cobs
                buf_cmask[:, t] = cur_cm
                buf_tmask[:, t] = cur_tm
                buf_mmask[:, t] = cur_mm
                buf_done[:, t] = prev_dones

                d_t = torch.tensor(prev_dones, dtype=torch.float32, device=device).unsqueeze(1)
                c_a, t_a, m_a, dir_a, dist_a, logp, _, val, h_blue = policy.get_action_and_value(
                    torch.tensor(cur_obs, device=device).unsqueeze(1),
                    h_blue,
                    torch.tensor(cur_cm, device=device).unsqueeze(1),
                    torch.tensor(cur_tm, device=device).unsqueeze(1),
                    torch.tensor(cur_mm, device=device).unsqueeze(1),
                    torch.tensor(cur_cobs, device=device).unsqueeze(1),
                    dones=d_t,
                )

                c_np = c_a[:, 0].cpu().numpy()
                t_np = t_a[:, 0].cpu().numpy()
                m_np = m_a[:, 0].cpu().numpy()
                dir_np = dir_a[:, 0].cpu().numpy()
                dist_np = dist_a[:, 0].cpu().numpy()

                buf_cact[:, t] = c_np
                buf_tact[:, t] = t_np
                buf_mact[:, t] = m_np
                buf_dir[:, t] = dir_np
                buf_dist[:, t] = dist_np
                buf_logp[:, t] = logp[:, 0].cpu().numpy()
                buf_val[:, t] = val[:, 0].cpu().numpy()

                # Optional batched Red self-play forward
                sp_envs = [ei for ei, m in enumerate(env_modes) if m == "SelfPlay"]
                red_sp_acts: Dict[int, List[TeamActionSpec]] = {}
                if sp_envs:
                    r_obs_l, r_cm_l, r_tm_l, r_mm_l, r_idx = [], [], [], [], []
                    for ei in sp_envs:
                        env = envs[ei]
                        for s in range(team_size):
                            r_obs_l.append(obs_envs[ei][team_size + s])
                            cm, tm, mm = env.compute_masks(env.players[team_size + s])
                            r_cm_l.append(cm)
                            r_tm_l.append(tm)
                            r_mm_l.append(mm)
                            r_idx.append(ei * team_size + s)
                    h_sub = h_red[:, r_idx, :]
                    rc, rt, rm, rd, rds, h_sub_out = opp_policy.act_stochastic(
                        torch.tensor(np.stack(r_obs_l), dtype=torch.float32, device=device).unsqueeze(1),
                        h_sub,
                        torch.tensor(np.stack(r_cm_l), dtype=torch.bool, device=device),
                        torch.tensor(np.stack(r_tm_l), dtype=torch.bool, device=device),
                        torch.tensor(np.stack(r_mm_l), dtype=torch.bool, device=device),
                        temperature=0.7,
                    )
                    h_red[:, r_idx, :] = h_sub_out
                    for k_i, ei in enumerate(sp_envs):
                        acts_r = []
                        for s in range(team_size):
                            j = k_i * team_size + s
                            ma = int(rm[j, 0].item())
                            da = int(rd[j, 0].item())
                            sc = MOVE_DIST_SCALE[int(rds[j, 0].item())]
                            acts_r.append(TeamActionSpec(
                                int(rc[j, 0].item()), int(rt[j, 0].item()), ma,
                                DIR_DX[da] * sc if ma > 0 else 0.0,
                                DIR_DY[da] * sc if ma > 0 else 0.0,
                            ))
                        red_sp_acts[ei] = acts_r

                next_dones = np.zeros(B, dtype=np.float32)
                for ei, env in enumerate(envs):
                    actions: List[TeamActionSpec] = []
                    for s in range(team_size):
                        bi = ei * team_size + s
                        ma = int(m_np[bi])
                        da = int(dir_np[bi])
                        sc = MOVE_DIST_SCALE[int(dist_np[bi])]
                        actions.append(TeamActionSpec(
                            int(c_np[bi]), int(t_np[bi]), ma,
                            DIR_DX[da] * sc if ma > 0 else 0.0,
                            DIR_DY[da] * sc if ma > 0 else 0.0,
                        ))
                    if ei in red_sp_acts:
                        actions.extend(red_sp_acts[ei])
                    else:
                        for s in range(team_size):
                            actions.append(select_sparring_team_action(env, env.players[team_size + s], env_modes[ei]))

                    n_obs, n_cobs, rews, done, info = env.step(actions)
                    for s in range(team_size):
                        buf_rew[ei * team_size + s, t] = rews[s]

                    if done:
                        recent_wins.append(1.0 if info["winner"] == 0 else 0.0)
                        o_reset, co_reset = env.reset()
                        obs_envs[ei] = o_reset
                        cobs_envs[ei] = co_reset
                        for s in range(team_size):
                            next_dones[ei * team_size + s] = 1.0
                            h_red[:, ei * team_size + s, :] = 0.0
                        if random.random() < cur_sp_prob and len(league_pool) > 0:
                            env_modes[ei] = "SelfPlay"
                        else:
                            env_modes[ei] = random.choice(archetypes)
                    else:
                        obs_envs[ei] = n_obs
                        cobs_envs[ei] = n_cobs
                prev_dones = next_dones

            # Bootstrap value
            last_cobs = np.empty((B, critic_dim), dtype=np.float32)
            for ei in range(args.num_envs):
                for s in range(team_size):
                    last_cobs[ei * team_size + s] = cobs_envs[ei][s]
            next_val = policy.critic(torch.tensor(last_cobs, device=device)).squeeze(-1).cpu().numpy()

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
            h_cur = torch.tensor(buf_h_init, device=device).unsqueeze(0)
            for ci in range(n_chunks_per_stream):
                chunk_h[:, ci] = h_cur[0]
                t0, t1 = ci * chunk_len, (ci + 1) * chunk_len
                _, _, h_cur = policy.encode_backbone(
                    torch.tensor(buf_obs[:, t0:t1], device=device),
                    h_cur,
                    torch.tensor(buf_done[:, t0:t1], device=device),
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
        s_dir = torch.tensor(buf_dir.reshape(N_seq, chunk_len), device=device)
        s_dist = torch.tensor(buf_dist.reshape(N_seq, chunk_len), device=device)
        s_old_lp = torch.tensor(buf_logp.reshape(N_seq, chunk_len), device=device)
        s_old_val = torch.tensor(buf_val.reshape(N_seq, chunk_len), device=device)
        s_adv = torch.tensor(adv_norm.reshape(N_seq, chunk_len), device=device)
        s_ret = torch.tensor(ret_norm.reshape(N_seq, chunk_len), device=device)
        s_done = torch.tensor(buf_done.reshape(N_seq, chunk_len), device=device)
        s_active = torch.tensor(buf_active.reshape(N_seq, chunk_len), device=device)
        s_h = chunk_h.reshape(N_seq, args.hidden_dim)

        mb_size = max(1, N_seq // args.num_minibatches)
        approx_kl_val = 0.0
        pg_loss_val = 0.0
        vf_loss_val = 0.0
        ent_val = 0.0
        early_stop = False

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N_seq, device=device)
            for start in range(0, N_seq, mb_size):
                idx = perm[start:start + mb_size]
                _, _, _, _, _, new_lp, ent, new_val, _ = policy.get_action_and_value(
                    s_obs[idx], s_h[idx].unsqueeze(0),
                    s_cm[idx], s_tm[idx], s_mm[idx], s_cobs[idx],
                    c_act=s_ca[idx], t_act=s_ta[idx], m_act=s_ma[idx],
                    dir_act=s_dir[idx], dist_act=s_dist[idx], dones=s_done[idx],
                )
                act_m = s_active[idx]
                act_den = act_m.sum().clamp(min=1.0)

                log_ratio = new_lp - s_old_lp[idx]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((((ratio - 1.0) - log_ratio) * act_m).sum() / act_den).item()
                if args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                    early_stop = True
                    break

                pg1 = -s_adv[idx] * ratio
                pg2 = -s_adv[idx] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = (torch.max(pg1, pg2) * act_m).sum() / act_den

                # Clipped normalized value loss (prevents critic explosion)
                v_clipped = s_old_val[idx] + torch.clamp(new_val - s_old_val[idx], -args.clip_coef, args.clip_coef)
                vf1 = (new_val - s_ret[idx]) ** 2
                vf2 = (v_clipped - s_ret[idx]) ** 2
                vf_loss = 0.5 * (torch.max(vf1, vf2) * act_m).sum() / act_den

                ent_loss = (ent * act_m).sum() / act_den
                loss = pg_loss + args.vf_coef * vf_loss - cur_ent_coef * ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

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
            print(
                f"U{upd:04d}/{args.num_updates} | SPS={sps:6.0f} | RollWR={roll_wr:5.1f}% | "
                f"PG={pg_loss_val:+.4f} VF={vf_loss_val:.3f} Ent={ent_val:.2f} KL={approx_kl_val:.4f}"
            )

        if upd % args.eval_interval == 0 or upd == args.num_updates:
            ev = evaluate_policy_2v2(
                policy, device,
                episodes_per_arch=args.eval_eps,
                arena_colosseum=args.arena_colosseum,
                colosseum_doors=args.colosseum_doors,
                target_kills=args.target_kills,
            )
            doors_active = not (args.arena_colosseum and not args.colosseum_doors)
            score = 0.50 * ev["mean_wr"] + 0.35 * ev["min_wr"] + 0.15 * ev.get("wr_1v1", 0.5)
            if doors_active:
                score += (
                    0.35 * max(-1.0, min(1.0, ev["door_align"]))
                    + 0.10 * ev.get("together_pct", 0.0)
                    - 0.0012 * min(150.0, ev["wall_stuck_per_ep"])
                    - 0.0008 * min(150.0, ev.get("wall_scrape_per_ep", 0.0))
                    - 0.015 * min(15.0, ev.get("bad_door_per_ep", 0.0))
                )
            print(
                f"  [EVAL U{upd}] 2v2={ev['mean_wr']*100:.1f}% Min={ev['min_wr']*100:.1f}% 1v1={ev['wr_1v1']*100:.0f}% "
                f"(FR={ev['wr_FocusRushers']*100:.0f}% PS={ev['wr_ProtectSupport']*100:.0f}% "
                f"KP={ev['wr_KiteAndPoke']*100:.0f}% RC={ev['wr_ReactiveCounter']*100:.0f}%) | "
                f"Cls(W={ev['cwr_Battle Warrior']*100:.0f}% B={ev['cwr_Battle Bard']*100:.0f}% "
                f"N={ev['cwr_Classic Ninja']*100:.0f}% D={ev['cwr_Classic Defender']*100:.0f}% "
                f"DL={ev['cwr_Classic Dragonlord']*100:.0f}%) | "
                f"K/D={ev['blue_kills']:.1f}/{ev['red_kills']:.1f} Tog={ev['together_pct']*100:.0f}% "
                f"MelRng={ev['melee_in_rng_pct']*100:.0f}% | "
                f"Door={ev['door_align']:+.2f} Stuck={ev['wall_stuck_per_ep']:.1f} "
                f"Scrape={ev['wall_scrape_per_ep']:.1f} BadDoor={ev['bad_door_per_ep']:.1f}",
                flush=True,
            )
            torch.save({"model": policy.state_dict(), "update": upd, "eval": ev}, latest_ckpt_path)
            door_ok = (not doors_active) or (ev["door_align"] >= 0.40) or (best_score < 0.0)
            if door_ok and score >= best_score:
                best_score = score
                torch.save({"model": policy.state_dict(), "update": upd, "eval": ev}, best_ckpt_path)
                if args.export_ts:
                    export_weights_2v2_ts(policy, Path(args.export_ts), {"stage": stage_name, "update": upd, **ev})
                    print(f"  [★ NEW BEST] Saved {best_ckpt_path} & exported {args.export_ts}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CTDE MAPPO v3 Trainer for Unified 1v1+2v2 Bludrut Brawl")
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--num-updates", type=int, default=600)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--embed-dim", type=int, default=96)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--prob-1v1", type=float, default=0.30)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.010)
    p.add_argument("--target-kl", type=float, default=0.030)
    p.add_argument("--selfplay-prob", type=float, default=0.35)
    p.add_argument("--selfplay-warmup", type=int, default=100)
    p.add_argument("--target-kills", type=int, default=3)
    p.add_argument("--arena-colosseum", action="store_true")
    p.add_argument("--colosseum-doors", action="store_true")
    p.add_argument("--blue-comp", type=str, default="")
    p.add_argument("--red-comp", type=str, default="")
    p.add_argument("--warmstart", type=str, default="")
    p.add_argument("--reset-door-weights", action="store_true")
    p.add_argument("--out-dir", type=str, default="sim/weights/mappo_v3_stage1")
    p.add_argument("--export-ts", type=str, default="src/ai/weights_2v2.ts")
    p.add_argument("--eval-interval", type=int, default=30)
    p.add_argument("--eval-eps", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train_mappo_2v2(build_arg_parser().parse_args())
