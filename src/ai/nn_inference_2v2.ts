/**
 * @file nn_inference_2v2.ts
 * @description Pure TypeScript Entity-Pointer MAPPO Inference Engine for 2v2 (and 3v3-ready) Bludrut Brawl.
 * Zero NPM dependencies — decodes float32 base64 weights natively and runs 1:1 with sim/train_mappo_2v2.py.
 */
import { ROOM_DOORS, WALK_BOUNDS } from "../config/constants";
import { EntityTracker, TrackedEntity } from "../state/entity_tracker";
import {
  buildTeamEntityObservation2v2,
  resolveClassId,
  TEAM_SELF_OBS_DIM,
  TEAM_ENT_OBS_DIM,
} from "./build_entity_obs_2v2";
import {
  TEAM_EMBED_DIM,
  TEAM_HIDDEN_DIM,
  TEAM_WEIGHT_MANIFEST,
  TEAM_WEIGHTS_B64,
} from "./weights_2v2";
import type { AtomicCombatAction, AtomicMovementType, CombatDecision } from "../state/types";

const NUM_MOVE_DIRS = 16;
const MOVE_DIST_PX_V2 = [90.0, 180.0, 320.0, 480.0];
const MOVE_DIST_PX_V3 = [40.0, 100.0, 200.0, 340.0, 480.0];
const DIR_DX = Array.from({ length: NUM_MOVE_DIRS }, (_, k) => Math.cos((2.0 * Math.PI * k) / NUM_MOVE_DIRS));
const DIR_DY = Array.from({ length: NUM_MOVE_DIRS }, (_, k) => Math.sin((2.0 * Math.PI * k) / NUM_MOVE_DIRS));

interface SkillRule {
  tgt: "h" | "f" | "s";
  range: number;
  mp: number;
}

// 1:1 with sim/data/aqw_classes_spec.json (S1..S4 per class_id 0..5)
const CLASS_SKILL_RULES: Record<number, [SkillRule, SkillRule, SkillRule, SkillRule]> = {
  0: [ // Battle Warrior
    { tgt: "h", range: 301, mp: 15 },
    { tgt: "h", range: 301, mp: 30 },
    { tgt: "s", range: 301, mp: 20 },
    { tgt: "h", range: 301, mp: 30 },
  ],
  1: [ // Battle Healer (3v3+)
    { tgt: "h", range: 808, mp: 20 },
    { tgt: "f", range: 3000, mp: 20 },
    { tgt: "h", range: 808, mp: 5 },
    { tgt: "f", range: 808, mp: 20 },
  ],
  2: [ // Battle Bard
    { tgt: "f", range: 3000, mp: 20 },
    { tgt: "h", range: 808, mp: 10 },
    { tgt: "f", range: 3000, mp: 30 },
    { tgt: "h", range: 808, mp: 10 },
  ],
  3: [ // Classic Ninja
    { tgt: "h", range: 301, mp: 15 },
    { tgt: "h", range: 301, mp: 25 },
    { tgt: "h", range: 808, mp: 5 },
    { tgt: "s", range: 301, mp: 30 },
  ],
  4: [ // Classic Defender
    { tgt: "h", range: 301, mp: 10 },
    { tgt: "h", range: 301, mp: 20 },
    { tgt: "h", range: 301, mp: 25 },
    { tgt: "f", range: 3000, mp: 30 },
  ],
  5: [ // Classic Dragonlord
    { tgt: "h", range: 401, mp: 20 },
    { tgt: "h", range: 301, mp: 15 },
    { tgt: "h", range: 301, mp: 35 },
    { tgt: "h", range: 401, mp: 20 },
  ],
};

// Pure-JS Base64 decoder -> Float32Array (works in Turu, QuickJS, Bun, Node)
function decodeBase64ToFloat32(b64: string): Float32Array {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const lut = new Uint8Array(256);
  for (let i = 0; i < chars.length; i++) lut[chars.charCodeAt(i)] = i;
  const clean = b64.replace(/=+$/, "");
  const outLen = Math.floor((clean.length * 3) / 4);
  const bytes = new Uint8Array(outLen);
  let p = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const a = lut[clean.charCodeAt(i)] ?? 0;
    const b = lut[clean.charCodeAt(i + 1)] ?? 0;
    const c = lut[clean.charCodeAt(i + 2)] ?? 0;
    const d = lut[clean.charCodeAt(i + 3)] ?? 0;
    bytes[p++] = (a << 2) | (b >> 4);
    if (p < outLen) bytes[p++] = ((b & 15) << 4) | (c >> 2);
    if (p < outLen) bytes[p++] = ((c & 3) << 6) | d;
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 4));
}

interface DecodedWeights {
  tensors: Record<string, { data: Float32Array; shape: number[] }>;
}

let cachedWeights: DecodedWeights | null = null;
let hiddenState: Float32Array<any> = new Float32Array(TEAM_HIDDEN_DIM);
let lastHostileTargetName: string | undefined = undefined;

export function resetTeamPolicyState(): void {
  hiddenState.fill(0.0);
  lastHostileTargetName = undefined;
}

export function loadTeamWeights(): DecodedWeights {
  if (cachedWeights) return cachedWeights;
  const flat = decodeBase64ToFloat32(TEAM_WEIGHTS_B64);
  const tensors: Record<string, { data: Float32Array; shape: number[] }> = {};
  for (const s of TEAM_WEIGHT_MANIFEST) {
    tensors[s.name] = {
      data: flat.subarray(s.offset, s.offset + s.length),
      shape: s.shape,
    };
  }
  cachedWeights = { tensors };
  return cachedWeights;
}

function linearFlat(x: ArrayLike<number>, wData: Float32Array, wShape: number[], bData: Float32Array): Float32Array<any> {
  const outDim = wShape[0]!;
  const inDim = wShape[1]!;
  const out = new Float32Array(outDim);
  for (let i = 0; i < outDim; i++) {
    let sum = bData[i] ?? 0;
    const rowOff = i * inDim;
    for (let j = 0; j < inDim; j++) {
      sum += wData[rowOff + j]! * x[j]!;
    }
    out[i] = sum;
  }
  return out;
}

function layerNormFlat(x: ArrayLike<number>, w: Float32Array, b: Float32Array, eps = 1e-5): Float32Array<any> {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i]!;
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i]! - mean;
    v += d * d;
  }
  const invStd = 1.0 / Math.sqrt(v / n + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i]! - mean) * invStd * w[i]! + b[i]!;
  return out;
}

function tanhVec(x: ArrayLike<number>): Float32Array<any> {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = Math.tanh(x[i]!);
  return out;
}

function sigmoid(v: number): number {
  return 1.0 / (1.0 + Math.exp(-v));
}

function argmaxOrSample(logits: ArrayLike<number>, temperature: number): number {
  if (temperature <= 0.05) {
    let best = 0;
    let bestV = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i]! > bestV) {
        bestV = logits[i]!;
        best = i;
      }
    }
    return best;
  }
  let maxL = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i]! > -1e8 && logits[i]! > maxL) maxL = logits[i]!;
  }
  if (maxL === -Infinity) return 0;
  let sum = 0;
  const exps = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    if (logits[i]! <= -1e8) exps[i] = 0;
    else {
      const e = Math.exp((logits[i]! - maxL) / temperature);
      exps[i] = e;
      sum += e;
    }
  }
  if (sum <= 0) return 0;
  let r = Math.random() * sum;
  for (let i = 0; i < logits.length; i++) {
    r -= exps[i]!;
    if (r <= 0) return i;
  }
  return logits.length - 1;
}

function skillInRange(self: TrackedEntity, tgt: TrackedEntity, rangePx: number): boolean {
  if (self.username === tgt.username) return true;
  if (self.cell.toLowerCase() !== tgt.cell.toLowerCase()) return false;
  if (rangePx >= 2000) return true;
  const dx = Math.abs(self.x - tgt.x);
  const dy = Math.abs(self.y - tgt.y);
  if (rangePx >= 700) return dx <= 840.0 && dy <= 180.0;
  if (rangePx >= 380) return dx <= 440.0 && dy <= 42.0;
  return dx <= 340.0 && dy <= 32.0;
}

function segIntersectsDoor(
  x1: number, y1: number, x2: number, y2: number,
  door: { xMin: number; xMax: number; yMin: number; yMax: number }
): boolean {
  if (
    (x1 >= door.xMin && x1 <= door.xMax && y1 >= door.yMin && y1 <= door.yMax) ||
    (x2 >= door.xMin && x2 <= door.xMax && y2 >= door.yMin && y2 <= door.yMax)
  ) return true;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const p = [-dx, dx, -dy, dy];
  const q = [x1 - door.xMin, door.xMax - x1, y1 - door.yMin, door.yMax - y1];
  let u1 = 0, u2 = 1;
  for (let i = 0; i < 4; i++) {
    const pi = p[i]!, qi = q[i]!;
    if (pi === 0) {
      if (qi < 0) return false;
    } else {
      const t = qi / pi;
      if (pi < 0) { if (t > u2) return false; if (t > u1) u1 = t; }
      else { if (t < u1) return false; if (t < u2) u2 = t; }
    }
  }
  return u1 <= u2;
}

export function inferTeam2v2Decision(
  tracker: EntityTracker,
  selfClassName: string,
  skillsReady: number[] = [1, 1, 1, 1],
  inCombat = false,
  outOfCombatTimer = 0.0,
  temperature = 0.0,
  skillsCdFracs: number[] = [0, 0, 0, 0]
): CombatDecision {
  const w = loadTeamWeights().tensors;
  const get = (k: string) => w[k]!;
  const hasEnemyAttn = Boolean(w["enemy_attn_q.weight"]);

  const self = tracker.getSelf();
  const { obs, slots } = buildTeamEntityObservation2v2(
    tracker, selfClassName, skillsReady, inCombat, outOfCombatTimer, skillsCdFracs
  );

  // Determine runtime obs dims from loaded weight matrix so v2 weights keep working until v3 is exported
  const wSelfIn = get("self_encoder.0.weight").shape[1]!;
  const wEntIn = get("entity_encoder.0.weight").shape[1]!;
  const isV3Weights = wSelfIn === TEAM_SELF_OBS_DIM && wEntIn === TEAM_ENT_OBS_DIM;

  // Backward-compatible adapter if old v2 weights (33/22) are temporarily loaded before v3 training finishes
  const selfObsSlice = isV3Weights
    ? obs.subarray(0, TEAM_SELF_OBS_DIM)
    : (() => {
        const legacy = new Float32Array(33);
        for (let i = 0; i < 26; i++) legacy[i] = obs[i]!;
        legacy[26] = 0.0;
        for (let c = 0; c < 6; c++) legacy[27 + c] = obs[37 + c]!;
        return legacy;
      })();

  // 1. Self Encoder (43 -> E)
  let selfFeat = linearFlat(selfObsSlice, get("self_encoder.0.weight").data, get("self_encoder.0.weight").shape, get("self_encoder.0.bias").data);
  selfFeat = layerNormFlat(selfFeat, get("self_encoder.1.weight").data, get("self_encoder.1.bias").data);
  selfFeat = tanhVec(selfFeat);

  // 2. Shared Entity Encoder + Masked Ally Pool + Query-Attention Enemy Pool (v3)
  const nEnt = Math.floor((obs.length - TEAM_SELF_OBS_DIM) / TEAM_ENT_OBS_DIM);
  const entEmbs: Float32Array<any>[] = [];
  const allyPool = new Float32Array(TEAM_EMBED_DIM);
  const enemyPool = new Float32Array(TEAM_EMBED_DIM);
  let allySum = 0.0;
  let enemySum = 0.0;
  const enemyMaskW: number[] = [];

  for (let e = 0; e < nEnt; e++) {
    const off = TEAM_SELF_OBS_DIM + e * TEAM_ENT_OBS_DIM;
    const isValid = Math.min(1.0, Math.max(0.0, obs[off]!));
    const isAlly = Math.min(1.0, Math.max(0.0, obs[off + 2]!));
    const entSlice = isV3Weights
      ? obs.subarray(off, off + TEAM_ENT_OBS_DIM)
      : (() => {
          const legacy = new Float32Array(22);
          for (let i = 0; i < 20; i++) legacy[i] = obs[off + i]!;
          legacy[20] = 0.0;
          legacy[21] = obs[off + 20]!;
          return legacy;
        })();
    let emb = linearFlat(entSlice, get("entity_encoder.0.weight").data, get("entity_encoder.0.weight").shape, get("entity_encoder.0.bias").data);
    emb = layerNormFlat(emb, get("entity_encoder.1.weight").data, get("entity_encoder.1.bias").data);
    emb = tanhVec(emb);
    entEmbs.push(emb);
    const aw = isValid * isAlly;
    const ew = isValid * (1.0 - isAlly);
    enemyMaskW.push(ew);
    if (aw > 0) {
      for (let j = 0; j < TEAM_EMBED_DIM; j++) allyPool[j] = allyPool[j]! + emb[j]! * aw;
      allySum += aw;
    }
    if (!hasEnemyAttn && ew > 0) {
      for (let j = 0; j < TEAM_EMBED_DIM; j++) enemyPool[j] = enemyPool[j]! + emb[j]! * ew;
      enemySum += ew;
    }
  }
  const aDen = Math.max(1.0, allySum);
  for (let j = 0; j < TEAM_EMBED_DIM; j++) {
    allyPool[j] = allyPool[j]! / aDen;
  }

  if (hasEnemyAttn) {
    // Query Attention Pooling over valid enemy slots (matches Python 1:1)
    const eq = linearFlat(selfFeat, get("enemy_attn_q.weight").data, get("enemy_attn_q.weight").shape, get("enemy_attn_q.bias").data);
    const invSqrtE = 1.0 / Math.sqrt(TEAM_EMBED_DIM);
    const scores = new Float32Array(nEnt);
    let maxScore = -Infinity;
    let validEnemies = 0;
    for (let e = 0; e < nEnt; e++) {
      if ((enemyMaskW[e] ?? 0) > 0.5) {
        const ek = linearFlat(entEmbs[e]!, get("enemy_attn_k.weight").data, get("enemy_attn_k.weight").shape, get("enemy_attn_k.bias").data);
        let dot = 0.0;
        for (let j = 0; j < TEAM_EMBED_DIM; j++) dot += eq[j]! * ek[j]!;
        const sc = dot * invSqrtE;
        scores[e] = sc;
        if (sc > maxScore) maxScore = sc;
        validEnemies++;
      } else {
        scores[e] = -1e9;
      }
    }
    if (validEnemies > 0) {
      let expSum = 0.0;
      const exps = new Float32Array(nEnt);
      for (let e = 0; e < nEnt; e++) {
        if ((enemyMaskW[e] ?? 0) > 0.5) {
          const ex = Math.exp(scores[e]! - maxScore);
          exps[e] = ex;
          expSum += ex;
        }
      }
      if (expSum > 0) {
        for (let e = 0; e < nEnt; e++) {
          const wAttn = exps[e]! / expSum;
          if (wAttn > 0) {
            const emb = entEmbs[e]!;
            for (let j = 0; j < TEAM_EMBED_DIM; j++) enemyPool[j] = enemyPool[j]! + emb[j]! * wAttn;
          }
        }
      }
    }
  } else {
    const eDen = Math.max(1.0, enemySum);
    for (let j = 0; j < TEAM_EMBED_DIM; j++) {
      enemyPool[j] = enemyPool[j]! / eDen;
    }
  }

  // 3. Fusion (3E -> H) + GRU(H, H) + Residual Skip (2H)
  const fusionIn = new Float32Array(TEAM_EMBED_DIM * 3);
  fusionIn.set(selfFeat, 0);
  fusionIn.set(allyPool, TEAM_EMBED_DIM);
  fusionIn.set(enemyPool, TEAM_EMBED_DIM * 2);
  let fused = linearFlat(fusionIn, get("fusion.0.weight").data, get("fusion.0.weight").shape, get("fusion.0.bias").data);
  fused = layerNormFlat(fused, get("fusion.1.weight").data, get("fusion.1.bias").data);
  fused = tanhVec(fused);

  const gi = linearFlat(fused, get("gru.weight_ih_l0").data, get("gru.weight_ih_l0").shape, get("gru.bias_ih_l0").data);
  const gh = linearFlat(hiddenState, get("gru.weight_hh_l0").data, get("gru.weight_hh_l0").shape, get("gru.bias_hh_l0").data);
  const hNext = new Float32Array(TEAM_HIDDEN_DIM);
  for (let i = 0; i < TEAM_HIDDEN_DIM; i++) {
    const r = sigmoid(gi[i]! + gh[i]!);
    const z = sigmoid(gi[i + TEAM_HIDDEN_DIM]! + gh[i + TEAM_HIDDEN_DIM]!);
    const n = Math.tanh(gi[i + 2 * TEAM_HIDDEN_DIM]! + r * gh[i + 2 * TEAM_HIDDEN_DIM]!);
    hNext[i] = (1.0 - z) * n + z * hiddenState[i]!;
  }
  hiddenState = hNext;

  const headIn = new Float32Array(TEAM_HIDDEN_DIM * 2);
  headIn.set(fused, 0);
  headIn.set(hiddenState, TEAM_HIDDEN_DIM);

  // 4. Legal Combat & Target Masks (v3 uses Per-Class combat_head [6*5, 2H] -> zero S2-collapse!)
  const cid = resolveClassId(selfClassName || self.className);
  const rules = CLASS_SKILL_RULES[cid] ?? CLASS_SKILL_RULES[0]!;
  const targets: (TrackedEntity | null)[] = [self, ...slots]; // [Self, Ally0, Enemy0, Enemy1]
  const selfMp = self.mp_norm * 100.0;
  const cmc = self.stats.manaCostMult ?? 1.0;

  const rawCLogits = linearFlat(headIn, get("combat_head.weight").data, get("combat_head.weight").shape, get("combat_head.bias").data);
  const cLogits = new Float32Array(5);
  if (rawCLogits.length >= 30) {
    const baseOff = cid * 5;
    for (let k = 0; k < 5; k++) cLogits[k] = rawCLogits[baseOff + k]!;
  } else {
    for (let k = 0; k < 5; k++) cLogits[k] = rawCLogits[k]!;
  }
  const tMasks: boolean[][] = Array.from({ length: 5 }, () => new Array(targets.length).fill(false));
  tMasks[0]![0] = true;

  for (let actI = 1; actI <= 4; actI++) {
    const rule = rules[actI - 1]!;
    const ready = Boolean(skillsReady[actI - 1]) && selfMp >= rule.mp * cmc && !self.isStunned && self.alive;
    if (!ready) {
      cLogits[actI] = -1e9;
      continue;
    }
    let anyValid = false;
    if (rule.tgt === "s") {
      tMasks[actI]![0] = true;
      anyValid = true;
    } else if (rule.tgt === "f") {
      for (let ti = 0; ti < targets.length; ti++) {
        const ent = targets[ti];
        if (ent && ent.isAlly && ent.alive && skillInRange(self, ent, rule.range)) {
          tMasks[actI]![ti] = true;
          anyValid = true;
        }
      }
    } else {
      for (let ti = 0; ti < targets.length; ti++) {
        const ent = targets[ti];
        if (ent && !ent.isAlly && ent.alive && skillInRange(self, ent, rule.range)) {
          tMasks[actI]![ti] = true;
          anyValid = true;
        }
      }
    }
    if (!anyValid) cLogits[actI] = -1e9;
  }

  const combatIdx = argmaxOrSample(cLogits, temperature);
  const combatMap: AtomicCombatAction[] = ["NONE", "USE_SKILL_1", "USE_SKILL_2", "USE_SKILL_3", "USE_SKILL_4"];
  const chosenCombat = combatMap[combatIdx] ?? "NONE";

  // 5. Entity-Pointer Target Selection (bilinear dot product over [Self, Ally0, Enemy0, Enemy1])
  const qVec = linearFlat(headIn, get("target_query.weight").data, get("target_query.weight").shape, get("target_query.bias").data);
  const candEmbs = [selfFeat, ...entEmbs];
  const tLogits = new Float32Array(candEmbs.length);
  const scale = 1.0 / Math.sqrt(TEAM_EMBED_DIM);
  for (let ti = 0; ti < candEmbs.length; ti++) {
    if (!tMasks[combatIdx]![ti]) {
      tLogits[ti] = -1e9;
      continue;
    }
    const kVec = linearFlat(candEmbs[ti]!, get("target_key_proj.weight").data, get("target_key_proj.weight").shape, get("target_key_proj.bias").data);
    let dot = 0.0;
    for (let j = 0; j < TEAM_EMBED_DIM; j++) dot += qVec[j]! * kVec[j]!;
    tLogits[ti] = dot * scale;
  }
  const targetIdx = argmaxOrSample(tLogits, temperature);
  const rawChosenTarget = targets[targetIdx] ?? null;

  // Pertahankan target hostile terakhir di ruangan yang sama agar AA tidak pernah terputus saat NONE / self-buff!
  const myCellLower = (self.cell || "").toLowerCase();
  const sameCellEnemies = slots.filter(
    (e): e is TrackedEntity => Boolean(e && !e.isAlly && e.alive && (e.cell || "").toLowerCase() === myCellLower)
  );
  let stickyHostile: TrackedEntity | null = null;
  if (lastHostileTargetName) {
    stickyHostile = sameCellEnemies.find((e) => e.username.toLowerCase() === lastHostileTargetName) ?? null;
  }
  if (!stickyHostile && sameCellEnemies.length > 0) {
    stickyHostile = sameCellEnemies.reduce((best, cur) =>
      Math.hypot(cur.x - self.x, cur.y - self.y) < Math.hypot(best.x - self.x, best.y - self.y) ? cur : best
    );
  }

  let effectiveTargetName: string | undefined = stickyHostile ? stickyHostile.username : undefined;
  if (chosenCombat !== "NONE") {
    const chosenRule = rules[combatIdx - 1]!;
    if (chosenRule.tgt === "h" && rawChosenTarget && !rawChosenTarget.isAlly) {
      lastHostileTargetName = rawChosenTarget.username.toLowerCase();
      effectiveTargetName = rawChosenTarget.username;
    } else if (chosenRule.tgt === "f" && rawChosenTarget && rawChosenTarget.isAlly && rawChosenTarget.username !== self.username) {
      // Friendly heal/shield yang secara eksplisit menarget rekan setim (bukan diri sendiri)
      effectiveTargetName = rawChosenTarget.username;
    }
    // Untuk tgt === "s" (self-buff seperti Prepared Strike / Thin Air) atau friendly ke diri sendiri,
    // biarkan effectiveTargetName tetap stickyHostile agar Auto Attack terhadap musuh TIDAK terputus!
  }

  // 6. Movement Heads (STAND/WALK/SPRINT + 16-dir + 4-dist)
  const mLogits = linearFlat(headIn, get("move_head.weight").data, get("move_head.weight").shape, get("move_head.bias").data);
  if (self.sp_norm < 0.50) mLogits[2] = -1e9;
  if (self.isStunned || !self.alive) {
    mLogits[1] = -1e9;
    mLogits[2] = -1e9;
  }
  const moveIdx = argmaxOrSample(mLogits, temperature);
  const moveMap: AtomicMovementType[] = ["STAND", "WALK", "SPRINT"];
  const chosenMove = moveMap[moveIdx] ?? "STAND";

  let targetX = Math.round(self.x);
  let targetY = Math.round(self.y);
  let targetCell: string | undefined;
  let targetPad: string | undefined;

  if (chosenMove !== "STAND") {
    const dirLogits = linearFlat(headIn, get("dir_head.weight").data, get("dir_head.weight").shape, get("dir_head.bias").data);
    const distLogits = linearFlat(headIn, get("dist_head.weight").data, get("dist_head.weight").shape, get("dist_head.bias").data);
    const dirIdx = argmaxOrSample(dirLogits, temperature);
    const distIdx = argmaxOrSample(distLogits, temperature);
    const distTable = distLogits.length >= 5 ? MOVE_DIST_PX_V3 : MOVE_DIST_PX_V2;
    let dispPx = distTable[distIdx] ?? 120.0;
    if (chosenMove === "SPRINT") dispPx = Math.max(120.0, dispPx);
    targetX = Math.round(Math.min(WALK_BOUNDS.xMax, Math.max(WALK_BOUNDS.xMin, self.x + DIR_DX[dirIdx]! * dispPx)));
    targetY = Math.round(Math.min(WALK_BOUNDS.yMax, Math.max(WALK_BOUNDS.yMin, self.y + DIR_DY[dirIdx]! * dispPx)));
    for (const door of ROOM_DOORS[self.cell] ?? []) {
      if (segIntersectsDoor(self.x, self.y, targetX, targetY, door)) {
        targetCell = door.targetCell;
        targetPad = door.targetPad;
        break;
      }
    }
  }

  return {
    combatAction: chosenCombat,
    movement: { type: chosenMove, targetX, targetY, targetCell, targetPad },
    targetName: effectiveTargetName,
    reason: `[MAPPO 2v2] ${chosenCombat}${effectiveTargetName ? `->${effectiveTargetName}` : ""} | ${chosenMove} (${targetX},${targetY})${targetCell ? ` [Door:${targetCell}]` : ""}`,
  };
}
