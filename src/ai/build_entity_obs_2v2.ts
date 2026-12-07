// src/ai/build_entity_obs_2v2.ts
// 1:1 parity with sim/bludrut_team_env.py v6.3 (SELF_OBS_DIM=57, ENT_OBS_DIM=38, 3 slots = 171 dims for Unified 1v1+2v2).
import { EntityTracker, TrackedEntity } from "../state/entity_tracker";
import {
  SCREEN_INDICES,
  SCREEN_NAMES,
  CELL_GRAPH_DIST,
  ROOM_DOORS,
  ROOM_SOLIDS,
  AVATAR_SOLID_PAD_X,
  AVATAR_SOLID_PAD_Y,
  type DoorTriggerArea,
} from "../config/constants";

export const TEAM_SELF_OBS_DIM = 57;
export const TEAM_ENT_OBS_DIM = 38;
export const TEAM_NUM_SLOTS_2V2 = 3; // [Ally0, Enemy0, Enemy1]
export const TEAM_TOTAL_OBS_DIM_2V2 = TEAM_SELF_OBS_DIM + TEAM_NUM_SLOTS_2V2 * TEAM_ENT_OBS_DIM; // 171

const FLOOR_WIDTH = 895.0;
const FLOOR_HEIGHT = 245.0;
const VEL_NORM_PX_S = 480.0;

export const CLASS_ORDER = [
  "Battle Warrior",
  "Battle Healer",
  "Battle Bard",
  "Classic Ninja",
  "Classic Defender",
  "Classic Dragonlord",
] as const;

export function resolveClassId(className: string): number {
  const c = (className || "").toLowerCase();
  if (c.includes("healer")) return 1;
  if (c.includes("bard")) return 2;
  if (c.includes("ninja")) return 3;
  if (c.includes("defender")) return 4;
  if (c.includes("dragonlord")) return 5;
  return 0; // Battle Warrior default
}

export function roleSupportFlag(className: string): number {
  const cid = resolveClassId(className);
  if (cid === 1 || cid === 2) return 1.0; // Healer / Bard
  if (cid === 0 || cid === 4) return 0.5; // Warrior / Defender
  return 0.0; // Ninja / Dragonlord
}

function canonicalCellName(cell: string): string {
  if (!cell) return "Enter0";
  if (ROOM_DOORS[cell]) return cell;
  const found = SCREEN_NAMES.find((s) => s.toLowerCase() === cell.toLowerCase());
  return found ?? cell;
}

function getGraphHops(fromCell: string, toCell: string): number {
  const from = canonicalCellName(fromCell);
  const to = canonicalCellName(toCell);
  if (from === to) return 0;
  return CELL_GRAPH_DIST[`${from}->${to}`] ?? 5;
}

function segHitsBox(
  x1: number, y1: number, x2: number, y2: number,
  bxMin: number, bxMax: number, byMin: number, byMax: number
): boolean {
  if (
    (x1 >= bxMin && x1 <= bxMax && y1 >= byMin && y1 <= byMax) ||
    (x2 >= bxMin && x2 <= bxMax && y2 >= byMin && y2 <= byMax)
  ) {
    return true;
  }
  const dx = x2 - x1;
  const dy = y2 - y1;
  const p = [-dx, dx, -dy, dy];
  const q = [x1 - bxMin, bxMax - x1, y1 - byMin, byMax - y1];
  let u1 = 0.0;
  let u2 = 1.0;
  for (let i = 0; i < 4; i++) {
    const pi = p[i]!;
    const qi = q[i]!;
    if (pi === 0.0) {
      if (qi < 0.0) return false;
    } else {
      const t = qi / pi;
      if (pi < 0.0) {
        if (t > u2) return false;
        if (t > u1) u1 = t;
      } else {
        if (t < u1) return false;
        if (t < u2) u2 = t;
      }
    }
  }
  return u1 <= u2;
}

function segHitsSolid(cell: string, x1: number, y1: number, x2: number, y2: number): boolean {
  const solids = ROOM_SOLIDS[cell];
  if (!solids) return false;
  for (const s of solids) {
    if (
      segHitsBox(
        x1, y1, x2, y2,
        s.xMin - AVATAR_SOLID_PAD_X,
        s.xMax + AVATAR_SOLID_PAD_X,
        s.yMin - AVATAR_SOLID_PAD_Y,
        s.yMax + AVATAR_SOLID_PAD_Y
      )
    ) {
      return true;
    }
  }
  return false;
}

function doorRelVec(
  cell: string, myX: number, myY: number, door: DoorTriggerArea, avoidCenterDoor = true
): [number, number] {
  let doorX: number;
  let doorY: number;
  if (door.yMin >= 450.0) {
    doorX = Math.min(door.xMax, Math.max(door.xMin, myX));
    doorY = 485.0;
  } else {
    if (door.xMax >= 860.0 && door.yMax <= 310.0) {
      doorX = 795.0;
    } else if (door.xMin <= 120.0 && door.yMax <= 310.0) {
      doorX = 185.0;
    } else {
      doorX = 0.5 * (door.xMin + door.xMax);
    }
    doorY = 0.5 * (door.yMin + door.yMax);
    if (avoidCenterDoor) {
      if (door.targetCell !== "Captain0" && door.targetCell !== "Captain1" && door.targetCell !== "Crossupper") {
        let obsXMin = -1;
        let obsXMax = -1;
        if (cell === "Morale0C" || cell === "Morale1C") {
          obsXMin = 325.0;
          obsXMax = 650.0;
        } else if (cell === "Crosslower") {
          obsXMin = 355.0;
          obsXMax = 620.0;
        }
        if (obsXMin >= 0) {
          if (myX >= obsXMin && myX <= obsXMax && myY < 335.0) {
            doorX = Math.min(930.0, Math.max(35.0, myX + (doorX > myX ? 140.0 : -140.0)));
            doorY = 395.0;
          } else if ((myX > obsXMin && doorX < obsXMin) || (myX < obsXMax && doorX > obsXMax)) {
            doorY = 390.0;
          }
        }
        if ((doorX >= 750.0 && myX > 835.0) || (doorX <= 220.0 && myX < 145.0)) {
          doorY = Math.max(doorY, 355.0);
        }
      }
      if (doorY < 330.0 && segHitsSolid(cell, myX, myY, doorX, doorY)) {
        doorY = 360.0;
      }
    }
  }
  const dx = Math.min(1.0, Math.max(-1.0, (doorX - myX) / FLOOR_WIDTH));
  const dy = Math.min(1.0, Math.max(-1.0, (doorY - myY) / FLOOR_HEIGHT));
  return [dx, dy];
}

function getLegalDoors(cell: string, myPvpTeam: number): DoorTriggerArea[] {
  const canon = canonicalCellName(cell);
  const doors = ROOM_DOORS[canon] ?? [];
  return doors.filter((d) => {
    if (d.targetCell === "Enter0" && myPvpTeam === 1) return false;
    if (d.targetCell === "Enter1" && myPvpTeam === 0) return false;
    return true;
  });
}

function bestDoorToGoal(cell: string, myPvpTeam: number, goalCell: string): DoorTriggerArea | null {
  const from = canonicalCellName(cell);
  const goal = canonicalCellName(goalCell);
  if (from === goal) return null;
  let bestDoor: DoorTriggerArea | null = null;
  let bestHops = 999;
  for (const d of getLegalDoors(from, myPvpTeam)) {
    const hops = getGraphHops(d.targetCell, goal);
    if (hops < bestHops) {
      bestHops = hops;
      bestDoor = d;
    }
  }
  return bestDoor;
}

function nearestDoorVec(cell: string, myPvpTeam: number, myX: number, myY: number): [number, number] {
  const doors = getLegalDoors(cell, myPvpTeam);
  if (doors.length === 0) return [0.0, 0.0];
  let bestVec: [number, number] = [0.0, 0.0];
  let bestDist = Infinity;
  for (const d of doors) {
    const vec = doorRelVec(cell, myX, myY, d, false);
    const dist = Math.hypot(vec[0], vec[1]);
    if (dist < bestDist) {
      bestDist = dist;
      bestVec = vec;
    }
  }
  return bestVec;
}

export interface TeamObs2v2Result {
  obs: Float32Array;
  slots: (TrackedEntity | null)[]; // [Ally0, Enemy0, Enemy1]
}

export function buildTeamEntityObservation2v2(
  tracker: EntityTracker,
  selfClassName: string,
  skillsReady: number[] = [1, 1, 1, 1],
  inCombat = false,
  outOfCombatTimer = 0.0,
  skillsCdFracs: number[] = [0, 0, 0, 0]
): TeamObs2v2Result {
  const obs = new Float32Array(TEAM_TOTAL_OBS_DIM_2V2);
  const self = tracker.getSelf();
  const allies = tracker.getAllies().sort((a, b) => a.username.localeCompare(b.username));
  const enemies = tracker.getEnemies().sort((a, b) => a.username.localeCompare(b.username));
  const slots: (TrackedEntity | null)[] = [
    allies[0] ?? null,
    enemies[0] ?? null,
    enemies[1] ?? null,
  ];

  const myCell = canonicalCellName(self.cell || "Enter0");
  const myX = self.x;
  const myY = self.y;
  const cellIdx = SCREEN_INDICES[myCell] ?? 0;

  // Focus enemy = nearest alive enemy by graph hops then pixel distance
  let focusOpp: TrackedEntity | null = null;
  let bestHops = 999;
  let bestDist = Infinity;
  for (const e of enemies) {
    if (!e.alive) continue;
    const h = getGraphHops(myCell, e.cell);
    const d = h === 0 ? Math.hypot(e.x - myX, e.y - myY) : 9999.0;
    if (h < bestHops || (h === bestHops && d < bestDist)) {
      bestHops = h;
      bestDist = d;
      focusOpp = e;
    }
  }

  const midDoor = bestDoorToGoal(myCell, self.pvpTeam, "Crosslower");
  const [midDx, midDy] = midDoor ? doorRelVec(myCell, myX, myY, midDoor, true) : [0.0, 0.0];

  const oppGoal = focusOpp ? canonicalCellName(focusOpp.cell) : "Crosslower";
  const oppDoor = bestDoorToGoal(myCell, self.pvpTeam, oppGoal);
  const [oppDx, oppDy] = oppDoor ? doorRelVec(myCell, myX, myY, oppDoor, true) : [0.0, 0.0];

  const [nearDx, nearDy] = nearestDoorVec(myCell, self.pvpTeam, myX, myY);
  const hopsMid = Math.min(1.0, getGraphHops(myCell, "Crosslower") / 5.0);
  const hopsOpp = Math.min(1.0, getGraphHops(myCell, oppGoal) / 5.0);

  // Ally regroup sensors (0 in 1v1 or when already in same room as alive ally)
  const aliveAlly = allies.find((a) => a.alive) ?? null;
  let allyDx = 0.0;
  let allyDy = 0.0;
  let allyHops = 0.0;
  if (aliveAlly) {
    const allyCell = canonicalCellName(aliveAlly.cell);
    if (allyCell.toLowerCase() !== myCell.toLowerCase()) {
      const allyDoor = bestDoorToGoal(myCell, self.pvpTeam, allyCell);
      if (allyDoor) {
        [allyDx, allyDy] = doorRelVec(myCell, myX, myY, allyDoor, true);
      }
      allyHops = Math.min(1.0, getGraphHops(myCell, allyCell) / 5.0);
    }
  }

  const selfHasPs = self.activeAuras.has("prepared strike") ? 1.0 : 0.0;
  const selfHasOg = self.activeAuras.has("on guard") ? 1.0 : 0.0;
  const selfHasTa = self.activeAuras.has("thin air") ? 1.0 : 0.0;
  const selfHasDrumsOrHot =
    self.activeAuras.has("drums of war") ||
    self.activeAuras.has("healing reel") ||
    self.activeAuras.has("radiance")
      ? 1.0
      : 0.0;

  obs[0] = Math.min(1.0, Math.max(0.0, self.hp_norm));
  obs[1] = Math.min(1.0, Math.max(0.0, self.mp_norm));
  obs[2] = Math.min(1.0, Math.max(0.0, self.sp_norm));
  obs[3] = self.sp_norm >= 0.50 ? 1.0 : 0.0;
  obs[4] = inCombat ? 1.0 : 0.0;
  obs[5] = inCombat ? 0.0 : Math.min(1.0, outOfCombatTimer / 10.0);
  obs[6] = cellIdx / 15.0;
  obs[7] = Math.min(1.0, Math.max(0.0, (myX - 35.0) / FLOOR_WIDTH));
  obs[8] = Math.min(1.0, Math.max(0.0, (myY - 255.0) / FLOOR_HEIGHT));
  obs[9] = self.alive ? 1.0 : 0.0;
  obs[10] = skillsReady[0] ?? 0.0;
  obs[11] = skillsReady[1] ?? 0.0;
  obs[12] = skillsReady[2] ?? 0.0;
  obs[13] = skillsReady[3] ?? 0.0;
  obs[14] = Math.min(1.0, Math.max(0.0, (self.stats.inDmgMult ?? 1.0) / 2.0));
  obs[15] = Math.min(1.0, Math.max(0.0, (self.stats.outDmgMult ?? 1.0) / 2.0));
  obs[16] = self.isStunned ? 1.0 : 0.0;
  obs[17] = midDx;
  obs[18] = midDy;
  obs[19] = oppDx;
  obs[20] = oppDy;
  obs[21] = nearDx;
  obs[22] = nearDy;
  obs[23] = hopsMid;
  obs[24] = hopsOpp;
  obs[25] = Math.min(1.0, Math.max(0.0, self.shieldHp / Math.max(1.0, self.maxHp)));
  obs[26] = Math.min(1.0, Math.max(0.0, skillsCdFracs[0] ?? 0.0));
  obs[27] = Math.min(1.0, Math.max(0.0, skillsCdFracs[1] ?? 0.0));
  obs[28] = Math.min(1.0, Math.max(0.0, skillsCdFracs[2] ?? 0.0));
  obs[29] = Math.min(1.0, Math.max(0.0, skillsCdFracs[3] ?? 0.0));
  obs[30] = selfHasPs;
  obs[31] = selfHasOg;
  obs[32] = selfHasTa;
  obs[33] = selfHasDrumsOrHot;
  obs[34] = allyDx;
  obs[35] = allyDy;
  obs[36] = allyHops;

  const selfCid = resolveClassId(selfClassName || self.className);
  for (let c = 0; c < 6; c++) {
    obs[37 + c] = c === selfCid ? 1.0 : 0.0;
  }

  // v5.2 Higher-Order Strategic Self Sensors [43..49] (1:1 with sim/bludrut_team_env.py)
  let allyRespawnFrac = 0.0;
  let enemyRespawnFrac = 0.0;
  let myAliveCnt = self.alive ? 1 : 0;
  let oppAliveCnt = 0;
  for (const a of allies) {
    if (a.alive) myAliveCnt += 1;
    else allyRespawnFrac = Math.max(allyRespawnFrac, Math.min(1.0, Math.max(0.0, (a.respawnTimer ?? 0.0) / 10.0)));
  }
  for (const e of enemies) {
    if (e.alive) oppAliveCnt += 1;
    else enemyRespawnFrac = Math.max(enemyRespawnFrac, Math.min(1.0, Math.max(0.0, (e.respawnTimer ?? 0.0) / 10.0)));
  }
  const aliveDiff = Math.min(1.0, Math.max(-1.0, (myAliveCnt - oppAliveCnt) / 2.0));

  const canEnterSz = tracker.getCanEnterSz();
  const mySide = self.pvpTeam === 1 ? "1" : "0";
  const mySz = self.pvpTeam === 1 ? "Enter1" : "Enter0";
  const myCellLower = myCell.toLowerCase();
  const onOwnRetreatLane =
    myCellLower === `morale${mySide}a` ||
    myCellLower === `morale${mySide}b` ||
    myCellLower === `morale${mySide}c`;
  const onDeepRetreatLane =
    myCellLower === `morale${mySide}b` ||
    myCellLower === `morale${mySide}c`;
  const hpFracSelf = Math.min(1.0, Math.max(0.0, self.hp_norm));
  let szDx = 0.0;
  let szDy = 0.0;
  let szHops = 0.0;
  if (canEnterSz && myCellLower !== mySz.toLowerCase()) {
    const hpGate = Math.min(1.0, Math.max(0.0, (0.65 - hpFracSelf) / 0.40));
    let szGate = Math.max(hpGate, aliveDiff < 0.0 ? 0.85 : 0.0);
    // v6.3 Hysteresis (1:1 Python): keep szGate strong on own retreat lane (Morale*A/B/C) while HP < 80%
    if (onOwnRetreatLane && hpFracSelf < 0.80) {
      const hystGate = Math.min(1.0, Math.max(0.0, (0.82 - hpFracSelf) / 0.35));
      szGate = Math.max(szGate, hystGate);
      if (onDeepRetreatLane && hpFracSelf < 0.78) {
        szGate = Math.max(szGate, 0.75);
      }
    }
    if (szGate > 0.0) {
      const szDoor = bestDoorToGoal(myCell, self.pvpTeam, mySz);
      const [rawSzDx, rawSzDy] = szDoor ? doorRelVec(myCell, myX, myY, szDoor, true) : [0.0, 0.0];
      const avgDx = 0.5 * (midDx + oppDx);
      const avgDy = 0.5 * (midDy + oppDy);
      szDx = Math.min(1.0, Math.max(-1.0, (rawSzDx - avgDx) * szGate));
      szDy = Math.min(1.0, Math.max(-1.0, (rawSzDy - avgDy) * szGate));
      szHops = Math.min(1.0, getGraphHops(myCell, mySz) / 5.0);
    }
  }

  obs[43] = canEnterSz ? 1.0 : 0.0;
  obs[44] = szDx;
  obs[45] = szDy;
  obs[46] = szHops;
  obs[47] = allyRespawnFrac;
  obs[48] = enemyRespawnFrac;
  obs[49] = aliveDiff;
  const [pileupAttackersNorm, recentDmgTakenFrac] = tracker.getSelfPileupMetrics(self.maxHp > 0 ? self.maxHp : 8455);
  obs[50] = pileupAttackersNorm;
  obs[51] = recentDmgTakenFrac;

  // v6.3 Full Self Combat-Status Sensors [52..56] (1:1 with sim/bludrut_team_env.py)
  const selfHitRate = self.stats.hitRate ?? 0.10;
  const selfHitChance = Math.min(1.0, Math.max(0.0, 0.90 + selfHitRate));
  const sbAura = self.activeAuras.get("shadowblade");
  const selfShadowbladeRem =
    sbAura && sbAura.durationRem > 0.0
      ? Math.min(1.0, Math.max(0.0, sbAura.durationRem / 6.0))
      : 0.0;
  const selfDodgeRate = Math.min(0.86, Math.max(0.0, self.stats.dodgeRate ?? 0.22));
  let selfHasDot = 0.0;
  for (const aura of self.activeAuras.values()) {
    if (aura.durationRem > 0.0 && (aura.isDot || aura.name === "crescendo")) {
      selfHasDot = 1.0;
      break;
    }
  }
  const selfHasteNorm = Math.min(1.0, Math.max(0.0, (self.stats.haste ?? 0.13) / 0.50));
  obs[52] = selfHitChance;
  obs[53] = selfShadowbladeRem;
  obs[54] = selfDodgeRate;
  obs[55] = selfHasDot;
  obs[56] = selfHasteNorm;

  // Entity Slots: 0=Ally0, 1=Enemy0, 2=Enemy1 (38 dims each)
  for (let si = 0; si < TEAM_NUM_SLOTS_2V2; si++) {
    const off = TEAM_SELF_OBS_DIM + si * TEAM_ENT_OBS_DIM;
    const ent = slots[si];
    if (!ent) {
      obs[off + 10] = 0.5;
      obs[off + 12] = 0.5;
      continue;
    }
    const entCell = canonicalCellName(ent.cell);
    const sameCell = myCell.toLowerCase() === entCell.toLowerCase() && ent.alive;
    const hopsNorm = Math.min(1.0, getGraphHops(myCell, entCell) / 5.0);

    let relX = 0.0;
    let relY = 0.0;
    let meleeDx = 0.0;
    let meleeDy = 0.0;
    let inMelee = 0.0;
    let inRanged = 0.0;
    let entVx = 0.0;
    let entVy = 0.0;
    let isSprinting = 0.0;
    let entDoorDx = 0.0;
    let entDoorDy = 0.0;

    if (sameCell) {
      const dx = ent.x - myX;
      const dy = ent.y - myY;
      relX = Math.min(1.0, Math.max(-1.0, dx / FLOOR_WIDTH));
      relY = Math.min(1.0, Math.max(-1.0, dy / FLOOR_HEIGHT));
      meleeDx = Math.min(1.0, Math.max(-1.0, dx / 340.0));
      meleeDy = Math.min(1.0, Math.max(-1.0, dy / 32.0));
      inMelee = Math.abs(dx) <= 340.0 && Math.abs(dy) <= 32.0 ? 1.0 : 0.0;
      inRanged = Math.abs(dx) <= 840.0 && Math.abs(dy) <= 180.0 ? 1.0 : 0.0;
      entVx = Math.min(1.0, Math.max(-1.0, (ent.vx ?? 0.0) / VEL_NORM_PX_S));
      entVy = Math.min(1.0, Math.max(-1.0, (ent.vy ?? 0.0) / VEL_NORM_PX_S));
      isSprinting = Math.hypot(ent.vx ?? 0.0, ent.vy ?? 0.0) > 220.0 ? 1.0 : 0.0;
    } else if (ent.alive) {
      const entDoor = bestDoorToGoal(myCell, self.pvpTeam, entCell);
      if (entDoor) {
        [entDoorDx, entDoorDy] = doorRelVec(myCell, myX, myY, entDoor, true);
      }
    }

    let hasBuffOrHot = ent.shieldHp > 0;
    let hasDebuff = false;
    for (const a of ent.activeAuras.values()) {
      if (a.isBuffOrHot) hasBuffOrHot = true;
      if (a.isDebuff) hasDebuff = true;
    }
    const entCid = resolveClassId(ent.className);
    const hpNorm = Math.min(1.0, Math.max(0.0, ent.hp_norm));
    const executeUrgency = ent.alive ? Math.min(1.0, Math.max(0.0, (0.40 - hpNorm) / 0.40)) : 0.0;

    obs[off + 0] = 1.0;
    obs[off + 1] = ent.alive ? 1.0 : 0.0;
    obs[off + 2] = ent.isAlly ? 1.0 : 0.0;
    obs[off + 3] = sameCell ? 1.0 : 0.0;
    obs[off + 4] = (SCREEN_INDICES[entCell] ?? 0) / 15.0;
    obs[off + 5] = relX;
    obs[off + 6] = relY;
    obs[off + 7] = inMelee;
    obs[off + 8] = hpNorm;
    obs[off + 9] = Math.min(1.0, Math.max(0.0, ent.mp_norm));
    obs[off + 10] = Math.min(1.0, Math.max(0.0, (ent.stats.inDmgMult ?? 1.0) / 2.0));
    obs[off + 11] = ent.isStunned ? 1.0 : 0.0;
    obs[off + 12] = Math.min(1.0, Math.max(0.0, (ent.stats.outDmgMult ?? 1.0) / 2.0));
    obs[off + 13] = meleeDx;
    obs[off + 14] = meleeDy;
    obs[off + 15] = Math.min(1.0, Math.max(0.0, ent.shieldHp / Math.max(1.0, ent.maxHp)));
    obs[off + 16] = inRanged;
    obs[off + 17] = hasBuffOrHot ? 1.0 : 0.0;
    obs[off + 18] = hasDebuff ? 1.0 : 0.0;
    obs[off + 19] = hopsNorm;
    obs[off + 20] = roleSupportFlag(ent.className);
    obs[off + 21] = entVx;
    obs[off + 22] = entVy;
    for (let c = 0; c < 6; c++) {
      obs[off + 23 + c] = c === entCid ? 1.0 : 0.0;
    }
    obs[off + 29] = ent.activeAuras.has("on guard") ? 1.0 : 0.0;
    obs[off + 30] = ent.activeAuras.has("shadowblade") ? 1.0 : 0.0;
    obs[off + 31] = ent.activeAuras.has("thin air") ? 1.0 : 0.0;
    obs[off + 32] = Math.min(1.0, Math.max(0.0, ent.stats.dodgeRate ?? 0.2253));
    obs[off + 33] = Math.min(1.0, Math.max(0.0, ent.sp_norm));
    obs[off + 34] = isSprinting;
    obs[off + 35] = executeUrgency;
    obs[off + 36] = entDoorDx;
    obs[off + 37] = entDoorDy;
  }

  for (let i = 0; i < obs.length; i++) {
    const v = obs[i]!;
    obs[i] = v > 1.0 ? 1.0 : (v < -1.0 ? -1.0 : v);
  }
  return { obs, slots };
}
