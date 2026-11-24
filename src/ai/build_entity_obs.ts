// src/ai/build_entity_obs.ts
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

export const SELF_OBS_DIM = 25;
export const ENTITY_SLOT_DIM = 15;
export const TOTAL_OBS_DIM = SELF_OBS_DIM + ENTITY_SLOT_DIM; // 40 float

const FLOOR_WIDTH = 895.0;
const FLOOR_HEIGHT = 245.0;

function isMeleeRange(x1: number, y1: number, x2: number, y2: number): boolean {
  // Rectangle combat range AQW: World.as abs(dx) <= 301*1.15 (~340px), abs(dy) <= 32px
  const dx = Math.abs(x1 - x2);
  const dy = Math.abs(y1 - y2);
  return dx <= 340.0 && dy <= 32.0;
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
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  bxMin: number,
  bxMax: number,
  byMin: number,
  byMax: number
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
        x1,
        y1,
        x2,
        y2,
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
  cell: string,
  myX: number,
  myY: number,
  door: DoorTriggerArea,
  avoidCenterDoor: boolean = true
): [number, number] {
  let doorX: number;
  let doorY: number;
  if (door.yMin >= 450.0) {
    // Pintu bawah lebar penuh (Crossupper -> Crosslower, Captain0/1 -> Morale0C/1C)
    doorX = Math.min(door.xMax, Math.max(door.xMin, myX));
    doorY = 485.0;
  } else {
    doorX = 0.5 * (door.xMin + door.xMax);
    doorY = 0.5 * (door.yMin + door.yMax);
    if (avoidCenterDoor) {
      if (
        door.targetCell !== "Captain0" &&
        door.targetCell !== "Captain1" &&
        door.targetCell !== "Crossupper"
      ) {
        // Sinkron 1:1 dgn sim/bludrut_env.py: lewati koridor bawah (y=370) saat pintu tujuan
        // berada di seberang pintu tengah Captain0/1 (Morale0C/1C) atau Crossupper (Crosslower)
        let obsXMin = -1;
        let obsXMax = -1;
        if (cell === "Morale0C" || cell === "Morale1C") {
          obsXMin = 385.0;
          obsXMax = 590.0;
        } else if (cell === "Crosslower") {
          obsXMin = 415.0;
          obsXMax = 560.0;
        }
        if (obsXMin >= 0 && ((myX > obsXMin && doorX < obsXMin) || (myX < obsXMax && doorX > obsXMax))) {
          doorY = 370.0;
        }
      }
      // Sinkron 1:1 dgn sim/bludrut_env.py: hindari blok isSolid sudut kiri/kanan-atas (asset_23 SWF)
      if (doorY < 330.0 && segHitsSolid(cell, myX, myY, doorX, doorY)) {
        doorY = 355.0;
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
  const doors = getLegalDoors(from, myPvpTeam);
  let bestDoor: DoorTriggerArea | null = null;
  let bestHops = 999;
  for (const d of doors) {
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

/**
 * Membangun tensor observasi Float32Array 40-dimensi canonical (25 self + 15 opp).
 * Sinkron 1:1 dengan sim/bludrut_env.py termasuk 8 fitur persepsi pintu adaptif per ruangan.
 */
export function buildEntityObservation(
  tracker: EntityTracker,
  skillsReady: number[] = [1, 1, 1, 1],
  inCombat: boolean = false,
  outOfCombatTimer: number = 0.0
): Float32Array {
  const obs = new Float32Array(TOTAL_OBS_DIM);

  // ==========================================
  // 1. Fitur Diri Sendiri (Self: 0..24)
  // ==========================================
  const self: TrackedEntity = tracker.getSelf();
  const opp: TrackedEntity | null = tracker.getPrimaryOpponent();
  const myCell: string = canonicalCellName(self.cell || "Enter0");
  const myX: number = self.x;
  const myY: number = self.y;
  const cellIdx: number = SCREEN_INDICES[myCell] ?? 0;

  const midDoor = bestDoorToGoal(myCell, self.pvpTeam, "Crosslower");
  const [midDx, midDy] = midDoor ? doorRelVec(myCell, myX, myY, midDoor, true) : [0.0, 0.0];

  const oppGoal = opp && opp.alive ? canonicalCellName(opp.cell) : "Crosslower";
  const oppDoor = bestDoorToGoal(myCell, self.pvpTeam, oppGoal);
  const [oppDx, oppDy] = oppDoor ? doorRelVec(myCell, myX, myY, oppDoor, true) : [0.0, 0.0];

  const [nearDx, nearDy] = nearestDoorVec(myCell, self.pvpTeam, myX, myY);
  const hopsMid = Math.min(1.0, getGraphHops(myCell, "Crosslower") / 5.0);
  const hopsOpp = Math.min(1.0, getGraphHops(myCell, oppGoal) / 5.0);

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
  obs[10] = skillsReady[0] ?? 1.0;
  obs[11] = skillsReady[1] ?? 1.0;
  obs[12] = skillsReady[2] ?? 1.0;
  obs[13] = skillsReady[3] ?? 1.0;
  obs[14] = Math.min(1.0, Math.max(0.0, (self.stats.inDmgMult ?? 1.0) / 2.0));
  obs[15] = Math.min(1.0, Math.max(0.0, (self.stats.outDmgMult ?? 1.0) / 2.0));
  obs[16] = self.isStunned ? 1.0 : 0.0;
  // Door & Minimap Perception (17..24)
  obs[17] = midDx;
  obs[18] = midDy;
  obs[19] = oppDx;
  obs[20] = oppDy;
  obs[21] = nearDx;
  obs[22] = nearDy;
  obs[23] = hopsMid;
  obs[24] = hopsOpp;

  // ==========================================
  // 2. Fitur Slot Lawan (Opponent: 25..39)
  // ==========================================
  const off = SELF_OBS_DIM;
  if (!opp) {
    obs[off + 0] = 0.0;  // is_valid = 0
    obs[off + 1] = 0.0;  // alive = 0
    obs[off + 2] = 0.0;  // is_ally = 0
    obs[off + 3] = 0.0;  // same_cell = 0
    obs[off + 4] = 0.0;  // opp_cell_idx = 0
    obs[off + 5] = 0.0;  // rel_x
    obs[off + 6] = 0.0;  // rel_y
    obs[off + 7] = 0.0;  // in_melee = 0
    obs[off + 8] = 0.0;  // hp_norm
    obs[off + 9] = 0.0;  // mp_norm
    obs[off + 10] = 0.5; // in_dmg_mult = 1.0 / 2.0
    obs[off + 11] = 0.0; // is_stunned
    obs[off + 12] = 0.5; // out_dmg_mult = 1.0 / 2.0
    obs[off + 13] = 0.0; // melee_dx
    obs[off + 14] = 0.0; // melee_dy
    return obs;
  }

  const oppCell = canonicalCellName(opp.cell);
  const sameCell: boolean = myCell.toLowerCase() === oppCell.toLowerCase() && opp.alive;
  const oppCellIdx: number = SCREEN_INDICES[oppCell] ?? 0;
  const oppCellIdxNorm: number = oppCellIdx / 15.0;

  let relX = 0.0;
  let relY = 0.0;
  let meleeDx = 0.0;
  let meleeDy = 0.0;
  let inMelee = 0.0;

  if (sameCell) {
    relX = Math.min(1.0, Math.max(-1.0, (opp.x - myX) / FLOOR_WIDTH));
    relY = Math.min(1.0, Math.max(-1.0, (opp.y - myY) / FLOOR_HEIGHT));
    meleeDx = Math.min(1.0, Math.max(-1.0, (opp.x - myX) / 340.0));
    meleeDy = Math.min(1.0, Math.max(-1.0, (opp.y - myY) / 32.0));
    inMelee = isMeleeRange(myX, myY, opp.x, opp.y) ? 1.0 : 0.0;
  }

  obs[off + 0] = 1.0;
  obs[off + 1] = opp.alive ? 1.0 : 0.0;
  obs[off + 2] = 0.0;
  obs[off + 3] = sameCell ? 1.0 : 0.0;
  obs[off + 4] = oppCellIdxNorm;
  obs[off + 5] = relX;
  obs[off + 6] = relY;
  obs[off + 7] = inMelee;
  obs[off + 8] = Math.min(1.0, Math.max(0.0, opp.hp_norm));
  obs[off + 9] = Math.min(1.0, Math.max(0.0, opp.mp_norm));
  obs[off + 10] = Math.min(1.0, Math.max(0.0, (opp.stats.inDmgMult ?? 1.0) / 2.0));
  obs[off + 11] = opp.isStunned ? 1.0 : 0.0;
  obs[off + 12] = Math.min(1.0, Math.max(0.0, (opp.stats.outDmgMult ?? 1.0) / 2.0));
  obs[off + 13] = meleeDx;
  obs[off + 14] = meleeDy;

  return obs;
}
