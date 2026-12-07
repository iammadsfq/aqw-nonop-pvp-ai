/**
 * @file nn_inference_2v2.ts
 * @description Pure TypeScript Unified Reactive PvP Inference Engine (v3 & v4 Transformer + Discrete Cartesian).
 * Zero NPM dependencies — decodes float32 base64 weights natively and runs bit-exact 1:1 with sim/train_mappo_2v2.py.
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

// Legacy v3 polar tables (kept for backward compatibility while old weights load)
const NUM_MOVE_DIRS = 16;
const MOVE_DIST_PX_V2 = [90.0, 180.0, 320.0, 480.0];
const MOVE_DIST_PX_V3 = [40.0, 100.0, 200.0, 340.0, 480.0];
const DIR_DX = Array.from({ length: NUM_MOVE_DIRS }, (_, k) => Math.cos((2.0 * Math.PI * k) / NUM_MOVE_DIRS));
const DIR_DY = Array.from({ length: NUM_MOVE_DIRS }, (_, k) => Math.sin((2.0 * Math.PI * k) / NUM_MOVE_DIRS));

// v4 Discrete Cartesian Autoregressive Tables (1:1 with sim/train_mappo_2v2.py)
const MOVE_DX_PX_V4 = [-420.0, -240.0, -120.0, -45.0, 0.0, 45.0, 120.0, 240.0, 420.0];
const MOVE_DY_PX_V4 = [-160.0, -80.0, -40.0, -18.0, 0.0, 18.0, 40.0, 80.0, 160.0];
const NUM_DX_BINS = MOVE_DX_PX_V4.length; // 9 (zero index = 4)
const NUM_DY_BINS = MOVE_DY_PX_V4.length; // 9 (zero index = 4)
const ZERO_DX_IDX = 4;
const ZERO_DY_IDX = 4;
const TF_NUM_HEADS = 4;
const TF_NUM_LAYERS = 2;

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

function siluVec(x: ArrayLike<number>): Float32Array<any> {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    out[i] = v / (1.0 + Math.exp(-v));
  }
  return out;
}

function sigmoid(v: number): number {
  return 1.0 / (1.0 + Math.exp(-v));
}

function runTransformerBlock(
  tokens: Float32Array<any>[],
  validMask: boolean[],
  w: Record<string, { data: Float32Array; shape: number[] }>,
  prefix: string,
  embedDim: number,
  numHeads: number
): Float32Array<any>[] {
  const nTok = tokens.length;
  const headDim = Math.floor(embedDim / numHeads);
  const invSqrtD = 1.0 / Math.sqrt(headDim);
  const ln1W = w[`${prefix}.ln1.weight`]!.data;
  const ln1B = w[`${prefix}.ln1.bias`]!.data;
  const qkvW = w[`${prefix}.qkv.weight`]!;
  const qkvB = w[`${prefix}.qkv.bias`]!.data;
  const outW = w[`${prefix}.out_proj.weight`]!;
  const outB = w[`${prefix}.out_proj.bias`]!.data;
  const ln2W = w[`${prefix}.ln2.weight`]!.data;
  const ln2B = w[`${prefix}.ln2.bias`]!.data;
  const ff1W = w[`${prefix}.ff1.weight`]!;
  const ff1B = w[`${prefix}.ff1.bias`]!.data;
  const ff2W = w[`${prefix}.ff2.weight`]!;
  const ff2B = w[`${prefix}.ff2.bias`]!.data;

  // 1. Pre-LN + QKV projections for all tokens
  const qkvs: Float32Array<any>[] = new Array(nTok);
  for (let i = 0; i < nTok; i++) {
    const xn = layerNormFlat(tokens[i]!, ln1W, ln1B);
    qkvs[i] = linearFlat(xn, qkvW.data, qkvW.shape, qkvB);
  }

  // 2. Masked Multi-Head Self-Attention (matches PyTorch qkv.view(..., 3, H, D) 1:1)
  const attnOuts: Float32Array<any>[] = new Array(nTok);
  for (let i = 0; i < nTok; i++) {
    const ctx = new Float32Array(embedDim);
    for (let h = 0; h < numHeads; h++) {
      const qOff = h * headDim;
      const kOff = embedDim + h * headDim;
      const vOff = 2 * embedDim + h * headDim;
      const scores = new Float32Array(nTok);
      let maxSc = -Infinity;
      for (let j = 0; j < nTok; j++) {
        if (!validMask[j]) {
          scores[j] = -1e9;
          continue;
        }
        let dot = 0.0;
        const qi = qkvs[i]!;
        const kj = qkvs[j]!;
        for (let d = 0; d < headDim; d++) dot += qi[qOff + d]! * kj[kOff + d]!;
        const sc = dot * invSqrtD;
        scores[j] = sc;
        if (sc > maxSc) maxSc = sc;
      }
      let expSum = 0.0;
      const weights = new Float32Array(nTok);
      for (let j = 0; j < nTok; j++) {
        if (validMask[j]) {
          const ex = Math.exp(scores[j]! - maxSc);
          weights[j] = ex;
          expSum += ex;
        }
      }
      if (expSum > 0) {
        for (let j = 0; j < nTok; j++) {
          const wj = weights[j]! / expSum;
          if (wj > 0) {
            const vj = qkvs[j]!;
            for (let d = 0; d < headDim; d++) {
              ctx[qOff + d] = ctx[qOff + d]! + wj * vj[vOff + d]!;
            }
          }
        }
      }
    }
    const proj = linearFlat(ctx, outW.data, outW.shape, outB);
    const res1 = new Float32Array(embedDim);
    const orig = tokens[i]!;
    for (let d = 0; d < embedDim; d++) res1[d] = orig[d]! + proj[d]!;
    attnOuts[i] = res1;
  }

  // 3. Pre-LN + SiLU FFN + Residual + Valid Mask
  const nextTokens: Float32Array<any>[] = new Array(nTok);
  for (let i = 0; i < nTok; i++) {
    const r1 = attnOuts[i]!;
    if (!validMask[i]) {
      nextTokens[i] = new Float32Array(embedDim);
      continue;
    }
    const xn2 = layerNormFlat(r1, ln2W, ln2B);
    const ff1 = siluVec(linearFlat(xn2, ff1W.data, ff1W.shape, ff1B));
    const ff2 = linearFlat(ff1, ff2W.data, ff2W.shape, ff2B);
    const out = new Float32Array(embedDim);
    for (let d = 0; d < embedDim; d++) out[d] = r1[d]! + ff2[d]!;
    nextTokens[i] = out;
  }
  return nextTokens;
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
  const isV4 = Boolean(w["tf_blocks.0.qkv.weight"]);
  const hasEnemyAttn = Boolean(w["enemy_attn_q.weight"]);

  const self = tracker.getSelf();
  const { obs, slots } = buildTeamEntityObservation2v2(
    tracker, selfClassName, skillsReady, inCombat, outOfCombatTimer, skillsCdFracs
  );

  const wSelfIn = get("self_encoder.0.weight").shape[1]!;
  const wEntIn = get("entity_encoder.0.weight").shape[1]!;
  const isV5Obs =
    (wSelfIn === TEAM_SELF_OBS_DIM || wSelfIn === 52 || wSelfIn === 50) &&
    (wEntIn === TEAM_ENT_OBS_DIM || wEntIn === 36);
  const isV3OrV4Obs = wSelfIn === 43 && wEntIn === 32;

  const selfObsSlice = isV5Obs
    ? obs.subarray(0, wSelfIn)
    : isV3OrV4Obs
      ? obs.subarray(0, 43)
      : (() => {
          const legacy = new Float32Array(33);
          for (let i = 0; i < 26; i++) legacy[i] = obs[i]!;
          legacy[26] = 0.0;
          for (let c = 0; c < 6; c++) legacy[27 + c] = obs[37 + c]!;
          return legacy;
        })();

  // 1. Self & Entity Encoders (v4/v5 use SiLU; v3 uses Tanh)
  let selfFeat = linearFlat(selfObsSlice, get("self_encoder.0.weight").data, get("self_encoder.0.weight").shape, get("self_encoder.0.bias").data);
  selfFeat = layerNormFlat(selfFeat, get("self_encoder.1.weight").data, get("self_encoder.1.bias").data);
  selfFeat = isV4 ? siluVec(selfFeat) : tanhVec(selfFeat);

  const nEnt = Math.floor((obs.length - TEAM_SELF_OBS_DIM) / TEAM_ENT_OBS_DIM);
  const entEmbs: Float32Array<any>[] = [];
  const entValidArr: number[] = [];
  const entAllyArr: number[] = [];

  for (let e = 0; e < nEnt; e++) {
    const off = TEAM_SELF_OBS_DIM + e * TEAM_ENT_OBS_DIM;
    const isValid = Math.min(1.0, Math.max(0.0, obs[off]!));
    const isAlly = Math.min(1.0, Math.max(0.0, obs[off + 2]!));
    entValidArr.push(isValid);
    entAllyArr.push(isAlly);
    const entSlice = isV5Obs
      ? obs.subarray(off, off + wEntIn)
      : isV3OrV4Obs
        ? obs.subarray(off, off + 32)
        : (() => {
            const legacy = new Float32Array(22);
            for (let i = 0; i < 20; i++) legacy[i] = obs[off + i]!;
            legacy[20] = 0.0;
            legacy[21] = obs[off + 20]!;
            return legacy;
          })();
    let emb = linearFlat(entSlice, get("entity_encoder.0.weight").data, get("entity_encoder.0.weight").shape, get("entity_encoder.0.bias").data);
    emb = layerNormFlat(emb, get("entity_encoder.1.weight").data, get("entity_encoder.1.bias").data);
    emb = isV4 ? siluVec(emb) : tanhVec(emb);
    entEmbs.push(emb);
  }

  let selfCtx: Float32Array<any> = selfFeat;
  const allyPool = new Float32Array(TEAM_EMBED_DIM);
  const enemyPool = new Float32Array(TEAM_EMBED_DIM);
  let candEmbs: Float32Array<any>[] = [selfFeat, ...entEmbs];

  if (isV4) {
    // 2a. v4: 2-Layer Entity Self-Attention Transformer over [Self, Ally0, Enemy0, Enemy1]
    let tokens: Float32Array<any>[] = [selfFeat, ...entEmbs];
    const validMask: boolean[] = [true, ...entValidArr.map((v) => v > 0.5)];
    for (let li = 0; li < TF_NUM_LAYERS; li++) {
      tokens = runTransformerBlock(tokens, validMask, w, `tf_blocks.${li}`, TEAM_EMBED_DIM, TF_NUM_HEADS);
    }
    candEmbs = tokens;
    selfCtx = tokens[0]!;
    let allySum = 0.0;
    let enemySum = 0.0;
    for (let e = 0; e < nEnt; e++) {
      const aw = entValidArr[e]! * entAllyArr[e]!;
      const ew = entValidArr[e]! * (1.0 - entAllyArr[e]!);
      const tEmb = tokens[1 + e]!;
      if (aw > 0) {
        for (let j = 0; j < TEAM_EMBED_DIM; j++) allyPool[j] = allyPool[j]! + tEmb[j]! * aw;
        allySum += aw;
      }
      if (ew > 0) {
        for (let j = 0; j < TEAM_EMBED_DIM; j++) enemyPool[j] = enemyPool[j]! + tEmb[j]! * ew;
        enemySum += ew;
      }
    }
    const aDen = Math.max(1.0, allySum);
    const eDen = Math.max(1.0, enemySum);
    for (let j = 0; j < TEAM_EMBED_DIM; j++) {
      allyPool[j] = allyPool[j]! / aDen;
      enemyPool[j] = enemyPool[j]! / eDen;
    }
  } else {
    // 2b. Legacy v3: Masked Ally Pool + Query-Attention Enemy Pool
    let allySum = 0.0;
    let enemySum = 0.0;
    const enemyMaskW: number[] = [];
    for (let e = 0; e < nEnt; e++) {
      const aw = entValidArr[e]! * entAllyArr[e]!;
      const ew = entValidArr[e]! * (1.0 - entAllyArr[e]!);
      enemyMaskW.push(ew);
      const emb = entEmbs[e]!;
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
    for (let j = 0; j < TEAM_EMBED_DIM; j++) allyPool[j] = allyPool[j]! / aDen;

    if (hasEnemyAttn) {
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
      for (let j = 0; j < TEAM_EMBED_DIM; j++) enemyPool[j] = enemyPool[j]! / eDen;
    }
  }

  // 3. Fusion (3E -> H) + GRU(H, H) + Residual Skip (2H)
  const fusionIn = new Float32Array(TEAM_EMBED_DIM * 3);
  fusionIn.set(selfCtx, 0);
  fusionIn.set(allyPool, TEAM_EMBED_DIM);
  fusionIn.set(enemyPool, TEAM_EMBED_DIM * 2);
  let fused = linearFlat(fusionIn, get("fusion.0.weight").data, get("fusion.0.weight").shape, get("fusion.0.bias").data);
  fused = layerNormFlat(fused, get("fusion.1.weight").data, get("fusion.1.bias").data);
  fused = isV4 ? siluVec(fused) : tanhVec(fused);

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

  // 4. Legal Combat & Target Masks (Per-Class combat_head [6*5, 2H])
  const cid = resolveClassId(selfClassName || self.className);
  const roleId = cid === 1 || cid === 2 ? 1 : 0; // 0=Melee, 1=Ranged
  const rules = CLASS_SKILL_RULES[cid] ?? CLASS_SKILL_RULES[0]!;
  const targets: (TrackedEntity | null)[] = [self, ...slots];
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
  // v5: unmask tMasks[0] (NONE / Auto-Attack ticks) for all alive enemies in AA range (301px) 1:1 with compute_masks()!
  if (isV5Obs && self.alive && !self.isStunned) {
    let anyAaValid = false;
    for (let ti = 0; ti < targets.length; ti++) {
      const ent = targets[ti];
      if (ent && !ent.isAlly && ent.alive && skillInRange(self, ent, 301)) {
        tMasks[0]![ti] = true;
        anyAaValid = true;
      }
    }
    if (!anyAaValid) tMasks[0]![0] = true;
  } else {
    tMasks[0]![0] = true;
  }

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

  // 1:1 dengan sim/bludrut_team_env.py _resolve_auto_target():
  // Hanya pertahankan target hostile lama jika MASIH dalam range Auto Attack;
  // jika musuh lama keluar range sementara musuh lain sudah masuk range (atau lebih dekat), segera alihkan target!
  const myCellLower = (self.cell || "").toLowerCase();
  const aaRange = roleId === 1 ? 808 : 301;
  const sameCellEnemies = slots.filter(
    (e): e is TrackedEntity => Boolean(e && !e.isAlly && e.alive && (e.cell || "").toLowerCase() === myCellLower)
  );
  const inAaEnemies = sameCellEnemies.filter((e) => skillInRange(self, e, aaRange));
  let stickyHostile: TrackedEntity | null = null;
  if (lastHostileTargetName) {
    stickyHostile = inAaEnemies.find((e) => e.username.toLowerCase() === lastHostileTargetName) ?? null;
  }
  if (!stickyHostile && inAaEnemies.length > 0) {
    stickyHostile = inAaEnemies.reduce((best, cur) =>
      Math.hypot(cur.x - self.x, cur.y - self.y) < Math.hypot(best.x - self.x, best.y - self.y) ? cur : best
    );
    lastHostileTargetName = stickyHostile.username.toLowerCase();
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
      effectiveTargetName = rawChosenTarget.username;
    }
  } else if (isV5Obs && rawChosenTarget && !rawChosenTarget.isAlly && rawChosenTarget.alive && skillInRange(self, rawChosenTarget, 301)) {
    // v5 Pure RL AA targeting: NN target_head directly picks which enemy in AA range to focus on NONE ticks!
    lastHostileTargetName = rawChosenTarget.username.toLowerCase();
    effectiveTargetName = rawChosenTarget.username;
  }

  // 6. Movement Heads (v4: Role-Split Autoregressive Discrete Cartesian | v3: Polar)
  const rawMLogits = linearFlat(headIn, get("move_head.weight").data, get("move_head.weight").shape, get("move_head.bias").data);
  const mLogits = new Float32Array(3);
  if (rawMLogits.length >= 6) {
    const rOff = roleId * 3;
    for (let k = 0; k < 3; k++) mLogits[k] = rawMLogits[rOff + k]!;
  } else {
    for (let k = 0; k < 3; k++) mLogits[k] = rawMLogits[k]!;
  }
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
    let dispX = 0.0;
    let dispY = 0.0;
    if (isV4 && w["dx_head.weight"] && w["dy_head.weight"]) {
      const dxIn = new Float32Array(headIn.length + 3);
      dxIn.set(headIn, 0);
      dxIn[headIn.length + moveIdx] = 1.0;
      const rawDx = linearFlat(dxIn, get("dx_head.weight").data, get("dx_head.weight").shape, get("dx_head.bias").data);
      const dxLogits = new Float32Array(NUM_DX_BINS);
      const dxOff = roleId * NUM_DX_BINS;
      for (let k = 0; k < NUM_DX_BINS; k++) dxLogits[k] = rawDx[dxOff + k]!;
      const dxIdx = argmaxOrSample(dxLogits, temperature);

      const dyIn = new Float32Array(headIn.length + 3 + NUM_DX_BINS);
      dyIn.set(dxIn, 0);
      dyIn[headIn.length + 3 + dxIdx] = 1.0;
      const rawDy = linearFlat(dyIn, get("dy_head.weight").data, get("dy_head.weight").shape, get("dy_head.bias").data);
      const dyLogits = new Float32Array(NUM_DY_BINS);
      const dyOff = roleId * NUM_DY_BINS;
      for (let k = 0; k < NUM_DY_BINS; k++) dyLogits[k] = rawDy[dyOff + k]!;
      if (dxIdx === ZERO_DX_IDX) dyLogits[ZERO_DY_IDX] = -1e9;
      const dyIdx = argmaxOrSample(dyLogits, temperature);

      dispX = MOVE_DX_PX_V4[dxIdx] ?? 0.0;
      dispY = MOVE_DY_PX_V4[dyIdx] ?? 0.0;
      if (chosenMove === "SPRINT") {
        const d = Math.hypot(dispX, dispY);
        if (d > 1e-4 && d < 120.0) {
          const sc = 120.0 / d;
          dispX *= sc;
          dispY *= sc;
        }
      }
    } else {
      const dirLogits = linearFlat(headIn, get("dir_head.weight").data, get("dir_head.weight").shape, get("dir_head.bias").data);
      const distLogits = linearFlat(headIn, get("dist_head.weight").data, get("dist_head.weight").shape, get("dist_head.bias").data);
      const dirIdx = argmaxOrSample(dirLogits, temperature);
      const distIdx = argmaxOrSample(distLogits, temperature);
      const distTable = distLogits.length >= 5 ? MOVE_DIST_PX_V3 : MOVE_DIST_PX_V2;
      let dispPx = distTable[distIdx] ?? 120.0;
      if (chosenMove === "SPRINT") dispPx = Math.max(120.0, dispPx);
      dispX = DIR_DX[dirIdx]! * dispPx;
      dispY = DIR_DY[dirIdx]! * dispPx;
    }

    targetX = Math.round(Math.min(WALK_BOUNDS.xMax, Math.max(WALK_BOUNDS.xMin, self.x + dispX)));
    targetY = Math.round(Math.min(WALK_BOUNDS.yMax, Math.max(WALK_BOUNDS.yMin, self.y + dispY)));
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
    reason: `[MAPPO ${isV5Obs ? "v5" : "v4"}] ${chosenCombat}${effectiveTargetName ? `->${effectiveTargetName}` : ""} | ${chosenMove} (${targetX},${targetY})${targetCell ? ` [Door:${targetCell}]` : ""}`,
  };
}
