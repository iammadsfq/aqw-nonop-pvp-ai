/**
 * @file main_1v1.ts
 * @description Entry-point script for 1v1 Non-OP BludrutBrawl in Turu with Unified Pure RL Reactive PvP v3 Policy.
 * Supports all 5 legal Non-OP classes (Battle Warrior, Battle Bard, Classic Ninja, Classic Defender, Classic Dragonlord).
 * Run with:
 *   ./scripts/run-turu-headless.sh --user <user> --server <server> --run-script src/main_1v1.ts
 */

import { bot } from "turu";
import {
  inferTeam2v2Decision,
  loadTeamWeights,
  resetTeamPolicyState,
} from "./ai/nn_inference_2v2";
import {
  AQW_DEFAULT_WALK_SPEED,
  AQW_SPRINT_STAMINA_COST,
  AQW_SPRINT_WALK_SPEED,
  ROOM_DOORS,
  SCREEN_NAMES,
  WALK_BOUNDS,
  type DoorTriggerArea,
} from "./config/constants";
import { createMatchConfig } from "./config/match_config";
import { EntityTracker } from "./state/entity_tracker";
import { attachCombatTelemetryListeners } from "./telemetry/combat_recorder";
import type { CombatDecision, WaveTrackerState } from "./state/types";

declare const process: { argv?: string[]; env?: Record<string, string> } | undefined;

// Telemetry & Rate-limit Tracking
let lastSentWalkCell = "";
let lastSentWalkX = -1;
let lastSentWalkY = -1;
let lastSentWalkSpeed = 0;
let lastSentWalkTime = 0;
let lastSentDoorCell = "";
let lastSentDoorTime = 0;
let lastSprintTime = 0;
let lastStopSyncTime = 0;
let lastLogTime = 0;
let lastStandLogTime = 0;
let lastLoggedReason = "";
let currentCellTracker = "";

// Anti-Desync Tracking (tanpa movement lockout agar reaksi tetap instan)
let desyncSuspectUntil = 0;
let wasStunned = false;

// Door Collision & Center-Retreat Fail-Safe State (350ms quick retreat)
let doorStuckTimer = 0;
let doorTrackX = -1;
let doorTrackY = -1;
let isUnstucking = false;
let unstuckSent = false;
let unstuckUntil = 0;
let unstuckTargetX = 488;
let unstuckTargetY = 385;

// Pure Cooldown Tracking (Multi-Class: baca CD aktual dari world.actions.active, konfirmasi via packetSent %gar%)
const GCD_MS = 1500;
const SKILL_ATTEMPT_DEBOUNCE_MS = 250;
const lastSkillAttemptTs: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0 };
let lastAttackCallTs = 0;
let lastAttackTarget = "";
let cachedCurRoom = 1;
let cachedCurRoomTs = 0;
let cachedHaste = 0.15;
let cachedHasteTs = 0;
let cachedActionsSnapshot: any[] | null = null;
let cachedActionsTs = 0;

function getSkillsReadySnapshot1v1(
  now: number,
  enemyInSameRoom: boolean,
  tracker: EntityTracker
): { ready: number[]; cdFracs: number[] } {
  if (now - cachedHasteTs >= 1500) {
    cachedHasteTs = now;
    try {
      const rawHaste = bot.flash.get<number>("world.myAvatar.dataLeaf.sta.$tha");
      if (typeof rawHaste === "number" && !Number.isNaN(rawHaste)) {
        cachedHaste = Math.min(0.5, Math.max(0.0, rawHaste));
      }
    } catch (_) {}
  }

  const effGcd = Math.max(750, GCD_MS * (1.0 - cachedHaste));
  const confirmedGcdTs = tracker.getConfirmedGcdTs();
  const inGcd = confirmedGcdTs > 0 && now - confirmedGcdTs < effGcd;

  const actionsTtl = enemyInSameRoom ? 250 : 1000;
  if (!cachedActionsSnapshot || now - cachedActionsTs >= actionsTtl) {
    cachedActionsTs = now;
    try {
      const raw = bot.flash.get<any[] | null>("world.actions.active");
      if (Array.isArray(raw)) cachedActionsSnapshot = raw;
    } catch (_) {}
  }

  const ready: number[] = [0.0, 0.0, 0.0, 0.0];
  const cdFracs: number[] = [0.0, 0.0, 0.0, 0.0];
  for (let skillIndex = 1; skillIndex <= 4; skillIndex++) {
    let baseCd = 2000;
    let remMs = 0;
    const act = cachedActionsSnapshot ? cachedActionsSnapshot[skillIndex] : null;
    if (act) {
      const parsedCd = typeof act.cd === "number" ? act.cd : Number(act.cd);
      if (!Number.isNaN(parsedCd) && parsedCd > 0) baseCd = parsedCd;
    }
    const effCd = Math.max(500, baseCd * (1.0 - cachedHaste));
    if (act) {
      const parsedTs = typeof act.ts === "number" ? act.ts : Number(act.ts);
      if (!Number.isNaN(parsedTs) && parsedTs > 0 && now - parsedTs < effCd) {
        remMs = Math.max(remMs, effCd - (now - parsedTs));
      }
    }
    const confirmedTs = tracker.getConfirmedSkillTs(skillIndex);
    if (confirmedTs > 0 && now - confirmedTs < effCd) {
      remMs = Math.max(remMs, effCd - (now - confirmedTs));
    }
    cdFracs[skillIndex - 1] = Math.min(1.0, Math.max(0.0, remMs / effCd));
    const attemptOk = now - (lastSkillAttemptTs[skillIndex] ?? 0) >= SKILL_ATTEMPT_DEBOUNCE_MS;
    ready[skillIndex - 1] = !inGcd && remMs <= 0 && attemptOk ? 1.0 : 0.0;
  }
  return { ready, cdFracs };
}

function getCurrentTargetPlayerName(): string | null {
  if (!bot.player.hasTarget) return null;
  const rawTargetName =
    bot.flash.get<string>("world.myAvatar.target.objData.strUsername") ??
    bot.flash.get<string>("world.myAvatar.target.pnm");
  return rawTargetName ? rawTargetName.toLowerCase() : null;
}
/**
 * Mengambil daftar pintu untuk cell saat ini (case-insensitive)
 */
function getCurrentDoors(cell: string): readonly DoorTriggerArea[] {
  if (!cell) return [];
  if (ROOM_DOORS[cell]) return ROOM_DOORS[cell]!;
  const canonical = SCREEN_NAMES.find((s) => s.toLowerCase() === cell.toLowerCase());
  return canonical ? ROOM_DOORS[canonical] || [] : [];
}

/**
 * Eksekusi pergerakan continuous vector ke client Flash & server socket AQW.
 * Dilengkapi pelindung anti-desync tanpa membatasi kecepatan reaksi:
 *  - Door Approach Commit Guard 400ms (stop spam mv ke pintu yang sama saat sedang meluncur masuk)
 *  - Server-authoritative conservative SP check (cegah client speed=24 saat server SP<50)
 */
function triggerMovement(
  x: number,
  y: number,
  isSprint: boolean,
  isStunned: boolean,
  tracker: EntityTracker,
  enemyInSameRoom: boolean,
  targetDoorCell?: string,
  forceBypassDoorGuard: boolean = false
): boolean {
  if (isStunned) {
    // Saat stun, jangan kirim paket mv baru dan jangan cancel committed slide (stun-sliding)
    return false;
  }

  const now = Date.now();
  const self = tracker.getSelf();
  // Guard: jangan spam %mv% jika posisi belum sinkron (0,0)
  if (self.x <= 0 && self.y <= 0) return false;

  const isMoving = Boolean(bot.flash.get<boolean>("world.myAvatar.pMC.mcChar.onMove"));
  const inCombat = tracker.getInCombat();
  const safeSp = tracker.getSafeSelfSp(inCombat);

  const intX = Math.round(x);
  const intY = Math.round(y);
  const distFromSelf = Math.hypot(intX - self.x, intY - self.y);
  const targetDist = Math.hypot(intX - lastSentWalkX, intY - lastSentWalkY);
  const currentCell = self.cell || bot.player.cell;

  // 0. Door Approach Commit Guard (400ms):
  // Jika sudah sedang berjalan menuju pintu yang sama dalam 400ms terakhir, jangan spam
  // paket %mv% baru di border pintu. Jika model berubah pikiran (vektor tidak lagi menuju
  // pintu itu), guard tidak aktif -> belok/dodge tetap instan 0ms!
  if (
    !forceBypassDoorGuard &&
    targetDoorCell &&
    isMoving &&
    currentCell === lastSentWalkCell &&
    lastSentDoorCell === targetDoorCell &&
    now - lastSentDoorTime < 400
  ) {
    return false;
  }

  // 1. Active Sprint Tween Protection:
  // Saat sprint (speed=24) sedang berlangsung di Flash, jangan timpa dengan paket walk speed=8
  // selama avatar masih bergerak searah (cosSim > 0.35) menuju target sprint — mencegah bug
  // sprint terpotong di tengah jalan (450ms < 875ms durasi dash 420px).
  const remOld = Math.hypot(lastSentWalkX - self.x, lastSentWalkY - self.y);
  const inActiveSprintTween =
    lastSentWalkSpeed === AQW_SPRINT_WALK_SPEED &&
    isMoving &&
    currentCell === lastSentWalkCell &&
    remOld > 35 &&
    now - lastSprintTime < 1200;

  if (!forceBypassDoorGuard && inActiveSprintTween) {
    let cosSim = 1.0;
    if (distFromSelf > 20) {
      cosSim =
        ((intX - self.x) * (lastSentWalkX - self.x) + (intY - self.y) * (lastSentWalkY - self.y)) /
        (distFromSelf * remOld);
    }
    if (cosSim > 0.35) {
      return false;
    }
    if (cosSim >= 0.0 && now - lastSprintTime < 350) {
      return false;
    }
  }

  // 2. Penegakan SP Sprint Server-Safe (cegah Desync Cause #3: client speed=24 vs server speed=8)
  // Saat in-combat butuh margin 55 SP (atau 50 SP saat OOC), serta jeda minimum 1500ms antar sprint
  // kecuali SP benar-benar penuh (>=95).
  const spMargin = inCombat ? AQW_SPRINT_STAMINA_COST + 5 : AQW_SPRINT_STAMINA_COST;
  const sprintCooldownOk = now - lastSprintTime >= 1500 || safeSp >= 95;
  const canReallySprint =
    !forceBypassDoorGuard &&
    isSprint &&
    sprintCooldownOk &&
    safeSp >= spMargin &&
    distFromSelf >= 110;
  const targetSpeed = canReallySprint ? AQW_SPRINT_WALK_SPEED : AQW_DEFAULT_WALK_SPEED;

  const sameDestination = currentCell === lastSentWalkCell && targetDist < 35;
  const sameSpeed = targetSpeed === lastSentWalkSpeed;

  if (!forceBypassDoorGuard && sameDestination && sameSpeed) {
    if (isMoving) return false;
    if (now - lastSentWalkTime < 300) return false;
  }

  // Adaptive anti-spam %mv%: agresif saat same-room duel (110ms belok / 200ms searah), hemat saat cross-room (220ms / 450ms)
  const straightThrottleMs = enemyInSameRoom ? 200 : 450;
  const turnThrottleMs = enemyInSameRoom ? 110 : 220;
  if (!forceBypassDoorGuard && sameSpeed && isMoving && currentCell === lastSentWalkCell) {
    if (remOld > 60 && distFromSelf > 20) {
      const cosSim =
        ((intX - self.x) * (lastSentWalkX - self.x) + (intY - self.y) * (lastSentWalkY - self.y)) /
        (distFromSelf * remOld);
      if (cosSim > 0.85 && now - lastSentWalkTime < straightThrottleMs) {
        return false;
      }
    }
    if (now - lastSentWalkTime < turnThrottleMs) {
      return false;
    }
  }

  lastSentWalkCell = currentCell;
  lastSentWalkX = intX;
  lastSentWalkY = intY;
  lastSentWalkSpeed = targetSpeed;
  lastSentWalkTime = now;
  if (targetDoorCell && !forceBypassDoorGuard) {
    lastSentDoorCell = targetDoorCell;
    lastSentDoorTime = now;
  } else {
    lastSentDoorCell = "";
  }

  if (now - cachedCurRoomTs >= 2000) {
    cachedCurRoomTs = now;
    const r = bot.flash.get<number>("world.curRoom");
    if (typeof r === "number" && r > 0) cachedCurRoom = r;
  }
  const curRoom = cachedCurRoom;
  try {
    bot.send.packet(`%xt%zm%mv%${curRoom}%${intX}%${intY}%${targetSpeed}%`, "String");
  } catch (_) {}

  if (canReallySprint) {
    lastSprintTime = now;
    tracker.recordLocalSprintSpend();
    try {
      const flashSp = bot.flash.get<number>("world.myAvatar.dataLeaf.intSP") ?? safeSp;
      bot.flash.set("world.myAvatar.dataLeaf.intSP", Math.max(0, flashSp - AQW_SPRINT_STAMINA_COST));
    } catch (_) {}
    bot.flash.set("world.rootClass.pDash", false);
  } else {
    bot.flash.set("world.rootClass.pDash", false);
  }

  // Non-blocking native Flash walkTo (< 1ms) — JANGAN pakai bot.player.walkTo() yang blocking ~1000ms!
  try {
    bot.flash.callGameFunction("world.myAvatar.pMC.walkTo", intX, intY, targetSpeed);
  } catch (_) {}

  return true;
}

/**
 * Menghentikan gerak secara tersinkronisasi antara client Flash dan server AQW
 * (JANGAN panggil pMC.stopWalking() lokal saja karena server akan terus berjalan ke titik lama -> desync!).
 */
function syncStopAtCurrentPos(isStunned: boolean): void {
  const now = Date.now();
  if (isStunned) return;
  if (now - lastSprintTime < 300) return;
  // Jangan potong langkah saat sedang meluncur masuk pintu (400ms)
  if (lastSentDoorCell && now - lastSentDoorTime < 400) return;
  if (now - lastStopSyncTime < 250) return;

  const isMoving = Boolean(bot.flash.get<boolean>("world.myAvatar.pMC.mcChar.onMove"));
  if (!isMoving) return;

  const curX = Math.round(
    Math.min(WALK_BOUNDS.xMax, Math.max(WALK_BOUNDS.xMin, bot.player.x))
  );
  const curY = Math.round(
    Math.min(WALK_BOUNDS.yMax, Math.max(WALK_BOUNDS.yMin, bot.player.y))
  );
  // Jika sudah sangat dekat tujuan terakhir, biarkan tween selesai alami tanpa paket ekstra
  if (
    bot.player.cell === lastSentWalkCell &&
    Math.hypot(curX - lastSentWalkX, curY - lastSentWalkY) < 40
  ) {
    return;
  }

  lastStopSyncTime = now;
  lastSentWalkCell = bot.player.cell;
  lastSentWalkX = curX;
  lastSentWalkY = curY;
  lastSentWalkSpeed = AQW_DEFAULT_WALK_SPEED;
  lastSentWalkTime = now;
  lastSentDoorCell = "";

  const curRoom = cachedCurRoom;
  try {
    bot.send.packet(`%xt%zm%mv%${curRoom}%${curX}%${curY}%${AQW_DEFAULT_WALK_SPEED}%`, "String");
    bot.flash.callGameFunction("world.myAvatar.pMC.walkTo", curX, curY, AQW_DEFAULT_WALK_SPEED);
  } catch (_) {}
}

function selectTargetInClient1v1(
  targetName: string,
  combatAction: string,
  tracker: EntityTracker,
  isRangedClass: boolean
): void {
  const lower = targetName.toLowerCase();
  const self = tracker.getSelf();
  const selfName = self.username.toLowerCase();
  const now = Date.now();

  // Jangan pernah ubah target ke diri sendiri (memutus Auto Attack!)
  if (lower === selfName) return;

  // Hostile target: hanya panggil attackPlayer jika musuh di cell yang sama AND (sedang cast skill ATAU sudah masuk range AA)
  // agar Flash approachTarget() tidak membajak pergerakan RL saat masih jauh!
  const enemyEnt = tracker.getEnemies().find((e) => e.username.toLowerCase() === lower);
  if (!enemyEnt || !enemyEnt.alive || enemyEnt.cell.toLowerCase() !== self.cell.toLowerCase()) {
    return;
  }
  const dx = Math.abs(enemyEnt.x - self.x);
  const dy = Math.abs(enemyEnt.y - self.y);
  const inEngage = isRangedClass ? dx <= 840 && dy <= 185 : dx <= 355 && dy <= 48;
  if (combatAction === "NONE" && !inEngage) {
    return;
  }

  const curTarget = getCurrentTargetPlayerName();
  if (!bot.player.hasTarget || curTarget !== lower) {
    if (lower !== lastAttackTarget || now - lastAttackCallTs >= 600) {
      lastAttackTarget = lower;
      lastAttackCallTs = now;
      bot.combat.attackPlayer(targetName);
    }
  }
}

/**
 * Menjalankan keputusan simultan model (Movement & Combat) murni tanpa override koordinat
 */
function executeDecision(
  decision: CombatDecision,
  isStunned: boolean,
  tracker: EntityTracker,
  isRangedClass: boolean,
  enemyInSameRoom: boolean
): void {
  const now = Date.now();
  const movement = decision.movement;
  const combatAction = decision.combatAction;

  // Deteksi akhir stun -> tanpa lockout gerak, cukup tandai potensi desync pintu
  if (wasStunned && !isStunned) {
    desyncSuspectUntil = now + 6000;
  }
  wasStunned = isStunned;

  // 1. Target Synchronization (aman terhadap self-buff & tidak membajak approachTarget dari jauh)
  if (decision.targetName) {
    selectTargetInClient1v1(decision.targetName, combatAction, tracker, isRangedClass);
  }

  let execX = movement.targetX;
  let execY = movement.targetY;
  const doors = getCurrentDoors(bot.player.cell);

  // 2. Quick Vertical/Inward DoorSync Fail-Safe (Fix AQW Client-Server Door Desync & Top-Corner isSolid)
  const insideAnyDoor = doors.some(
    (d) => bot.player.x >= d.xMin && bot.player.x <= d.xMax && bot.player.y >= d.yMin && bot.player.y <= d.yMax
  );
  const nearTargetDoor = Boolean(
    movement.targetCell &&
      movement.type !== "STAND" &&
      doors.some((d) => {
        if (d.targetCell !== movement.targetCell) return false;
        const clampedX = Math.min(d.xMax, Math.max(d.xMin, bot.player.x));
        const clampedY = Math.min(d.yMax, Math.max(d.yMin, bot.player.y));
        return Math.hypot(bot.player.x - clampedX, bot.player.y - clampedY) <= 130;
      })
  );
  const stuckAtTopCorner =
    movement.type !== "STAND" &&
    bot.player.y <= 325 &&
    (bot.player.x <= 135 || bot.player.x >= 845);
  const nearDoorBorder = insideAnyDoor || nearTargetDoor || stuckAtTopCorner;

  if (nearDoorBorder && !isStunned && !isUnstucking) {
    if (doorStuckTimer === 0) {
      doorStuckTimer = now;
      doorTrackX = bot.player.x;
      doorTrackY = bot.player.y;
    } else {
      const movedSinceTrack = Math.hypot(bot.player.x - doorTrackX, bot.player.y - doorTrackY);
      // Jika karakter masih bergerak normal menuju pintu (belum di dalam area pintu), reset timer
      if (!insideAnyDoor && movedSinceTrack > 35) {
        doorStuckTimer = now;
        doorTrackX = bot.player.x;
        doorTrackY = bot.player.y;
      } else {
        const stuckThresholdMs = now < desyncSuspectUntil ? 650 : 950;
        if (now - doorStuckTimer >= stuckThresholdMs) {
          isUnstucking = true;
          unstuckSent = false;
          const unstuckDurMs = stuckAtTopCorner ? 550 : 350;
          unstuckUntil = now + unstuckDurMs;

          // Cari pintu terdekat/target agar mundur tepat di depan bukaan dalam pintu (bukan mojok di collider x<=127 / x>=857)
          const stuckDoor =
            doors.find((d) => d.targetCell === movement.targetCell) ??
            doors.find(
              (d) => bot.player.x >= d.xMin && bot.player.x <= d.xMax && bot.player.y >= d.yMin && bot.player.y <= d.yMax
            );
          const doorCenterX = stuckDoor
            ? stuckDoor.yMin >= 450
              ? Math.round(Math.min(760, Math.max(200, bot.player.x)))
              : Math.round(0.5 * (stuckDoor.xMin + stuckDoor.xMax))
            : Math.round(Math.min(820, Math.max(140, bot.player.x + (bot.player.x > 488 ? -30 : 30))));

          if (stuckAtTopCorner) {
            unstuckTargetX = bot.player.x >= 845 ? 780 : 200;
            unstuckTargetY = 365;
          } else if (bot.player.y <= 315) {
            unstuckTargetX = doorCenterX;
            unstuckTargetY = 355;
          } else if (bot.player.y >= 445) {
            unstuckTargetX = doorCenterX;
            unstuckTargetY = 415;
          } else {
            unstuckTargetX = doorCenterX;
            unstuckTargetY = 380;
          }

          lastSentDoorCell = "";
          lastSentWalkX = -1;
          lastSentWalkY = -1;
          bot.log(
            `[DoorSync] Desync pintu terdeteksi di (${Math.round(bot.player.x)}, ${Math.round(bot.player.y)}). Mundur ${unstuckDurMs}ms ke (${unstuckTargetX}, ${unstuckTargetY})...`
          );
        }
      }
    }
  } else if (!isUnstucking) {
    doorStuckTimer = 0;
  }

  let execMoveType = movement.type;
  let forceBypassDoorGuard = false;
  let skipMoveThisTick = false;
  if (isUnstucking) {
    if (now < unstuckUntil) {
      if (!unstuckSent) {
        execX = unstuckTargetX;
        execY = unstuckTargetY;
        execMoveType = "WALK"; // WAJIB WALK (speed=8), JANGAN SPRINT saat resync!
        forceBypassDoorGuard = true;
        unstuckSent = true;
      } else {
        // Sudah kirim 1 paket mundur bersih -> biarkan tween 350ms jalan tanpa spam paket ulang
        skipMoveThisTick = true;
      }
    } else {
      isUnstucking = false;
      unstuckSent = false;
      doorStuckTimer = 0;
      lastSentDoorCell = "";
      lastSentWalkX = -1;
      lastSentWalkY = -1;
    }
  }

  // 4. Combat Execution FIRST (hanya catat attempt debounce 250ms; full CD/GCD dicatat via packetSent %gar%!)
  switch (combatAction) {
    case "NONE":
      break;
    case "AUTO_ATTACK":
      const currentTarget = getCurrentTargetPlayerName();
      const desiredTarget = decision.targetName?.toLowerCase() ?? "";

      if (desiredTarget && (!bot.player.hasTarget || currentTarget !== desiredTarget)) {
        bot.combat.attackPlayer(decision.targetName!);
      } else {
        bot.skills.useSkill(0);
      }
      lastSkillAttemptTs[0] = now;
      break;
    case "USE_SKILL_1":
      bot.skills.useSkill(1);
      lastSkillAttemptTs[1] = now;
      break;
    case "USE_SKILL_2":
      bot.skills.useSkill(2);
      lastSkillAttemptTs[2] = now;
      break;
    case "USE_SKILL_3":
      bot.skills.useSkill(3);
      lastSkillAttemptTs[3] = now;
      break;
    case "USE_SKILL_4":
      bot.skills.useSkill(4);
      lastSkillAttemptTs[4] = now;
      break;
  }

  // 5. Movement Execution (Non-blocking Flash walkTo + server %mv%)
  if (!skipMoveThisTick) {
    if (execMoveType !== "STAND") {
      triggerMovement(
        execX,
        execY,
        execMoveType === "SPRINT",
        isStunned,
        tracker,
        enemyInSameRoom,
        isUnstucking ? undefined : movement.targetCell,
        forceBypassDoorGuard
      );
    } else if (!isStunned) {
      syncStopAtCurrentPos(isStunned);
    }
  }

  // 6. Telemetry Logger (termasuk STAND out-of-range setiap 2 detik agar tidak ada blind gap)
  if (combatAction !== "NONE" || movement.type !== "STAND") {
    const logKey = `${combatAction}|${movement.type}|${decision.targetName ?? ""}`;
    if (logKey !== lastLoggedReason || now - lastLogTime >= 1000) {
      lastLoggedReason = logKey;
      lastLogTime = now;
      bot.log(`[1v1 Pure RL] ${decision.reason}`);
    }
  } else if (now - lastStandLogTime >= 2000) {
    lastStandLogTime = now;
    const safeSp = tracker.getSafeSelfSp(Boolean(bot.player.inCombat));
    bot.log(`[1v1 Pure RL] ${decision.reason} | SafeSP:${Math.round(safeSp)}${isStunned ? " [STUNNED]" : ""}`);
  }
}

export default async function main(): Promise<void> {
  try {
    const rawArgs = typeof process !== "undefined" && process.argv ? process.argv : [];
    const teamArg =
      rawArgs.find((a) => a.startsWith("--team="))?.split("=")[1]?.toLowerCase() ??
      (rawArgs.includes("--red") || rawArgs.includes("red") ? "red" : undefined) ??
      (rawArgs.includes("--blue") || rawArgs.includes("blue") ? "blue" : undefined) ??
      (typeof process !== "undefined" && process.env?.AQW_TEAM ? process.env.AQW_TEAM.toLowerCase() : undefined);
    const rawRoomArg =
      rawArgs.find((a) => a.startsWith("--room="))?.split("=")[1]?.trim() ??
      (typeof process !== "undefined" && process.env?.AQW_ROOM ? process.env.AQW_ROOM.trim() : undefined) ??
      "bludrutbrawl-99999";
    const targetRoom = rawRoomArg.toLowerCase().startsWith("bludrutbrawl")
      ? rawRoomArg
      : `bludrutbrawl-${rawRoomArg}`;

    let isRedTeam = teamArg === "red";
    let safezoneCell = isRedTeam ? "Enter1" : "Enter0";
    let combatCell = isRedTeam ? "Morale1C" : "Morale0C";

    const config = createMatchConfig("1v1", {
      mapName: "bludrutbrawl",
      combatCell,
      safezoneCell,
    });

    bot.log(`[Pure RL AI] Menginisialisasi match 1v1 Bludrut Brawl (${targetRoom}) untuk Tim ${isRedTeam ? "RED" : "BLUE"}...`);

    while (!bot.player.loggedIn || !bot.player.loaded) {
      bot.sleep(500);
    }

    // 1. Matikan cheat bawaan Turu agar fisika jarak 160px/38px bekerja valid
    bot.options.infiniteRange = false;
    bot.options.aggroMonsters = false;
    bot.options.aggroAllMonsters = false;
    bot.options.attackWithoutTarget = false;
    // 2. Muat Unified Pure RL Reactive PvP v6.3 Weights (berbagi otak dengan 2v2, support semua 5 class Non-OP)
    loadTeamWeights();
    // 3. Inisialisasi Telemetry Observer (EntityTracker)
    const tracker = new EntityTracker();
    // 4. Join arena jika belum di dalam
    if (bot.map.name.toLowerCase() !== "bludrutbrawl") {
      const joinCell = isRedTeam ? "Enter1" : "Enter0";
      bot.log(`[Pure RL AI] Bergabung ke ${targetRoom} (${joinCell})...`);
      bot.map.join(targetRoom, joinCell, "Spawn");
      bot.wait.forMapLoad("bludrutbrawl", 30);
      bot.sleep(1000);
    }

    // Telemetry recorder opt-in (set AQW_TELEMETRY=1 saat debugging; default OFF agar nol overhead disk/IPC)
    const enableTelemetry = typeof process !== "undefined" && process.env?.AQW_TELEMETRY === "1";
    if (enableTelemetry) {
      attachCombatTelemetryListeners({
        onlySelf: true,
        includeSnapshots: false,
        getInCombat: () => tracker.getInCombat(),
      });
    }

    // 5. Verifikasi Tim Server
    const serverPvpTeam =
      bot.flash.get<number>("world.myAvatar.objData.pvpTeam") ??
      bot.flash.get<number>("world.myAvatar.pvpTeam");

    if (serverPvpTeam === 1 || bot.player.cell.toLowerCase() === "enter1" || bot.player.cell.includes("1")) {
      isRedTeam = true;
      safezoneCell = "Enter1";
      combatCell = "Morale1C";
    } else {
      isRedTeam = false;
      safezoneCell = "Enter0";
      combatCell = "Morale0C";
    }
    config.safezoneCell = safezoneCell;
    config.combatCell = combatCell;
    const detectedClass =
      bot.flash.get<string>("world.myAvatar.objData.strClassName") ?? "Battle Warrior";
    bot.log(`[TeamSync 1v1] Tim terverifikasi: ${isRedTeam ? "RED" : "BLUE"} | Safezone: ${safezoneCell} | Class: ${detectedClass}`);

    let cachedClassName = detectedClass;
    let lastClassCheckTs = Date.now();

    const wave: WaveTrackerState = {
      waveNumber: 1,
      waveActive: false,
      opponentKilledInWave: false,
      teammateDiedInWave: false,
      canReturnToSafezone: false,
      teamKills: 0,
      teamDeaths: 0,
    };

    let engagedOpponentName: string | null = null;
    let oocTimer = 10.0;
    let lastLoopTs = Date.now();
    let isResting = false;

    // 6. Main 10 Hz Control Loop
    while (!bot.shouldExit && wave.teamKills < config.killTarget) {
      const now = Date.now();
      const dt = Math.max(0.001, (now - lastLoopTs) / 1000.0);
      lastLoopTs = now;

      // Boundary Kematian: Reset Hidden State GRU
      if (!bot.player.alive) {
        wave.waveActive = false;
        wave.opponentKilledInWave = false;
        wave.canReturnToSafezone = false;
        engagedOpponentName = null;
        isResting = false;
        oocTimer = 10.0;
        lastSprintTime = 0;
        lastAttackTarget = "";
        resetTeamPolicyState();
        bot.sleep(500);
        continue;
      }

      // A. Listener Transisi Ruangan (cek sebelum tick agar tidak pakai koordinat stale / 0,0)
      const curCell = bot.player.cell;
      if (curCell.toLowerCase() !== currentCellTracker.toLowerCase()) {
        bot.log(`[ScreenTransition] Memasuki room: ${curCell}`);
        try {
          bot.flash.callGameFunction("world.myAvatar.pMC.stopWalking");
        } catch (_) {}
        lastSentWalkCell = "";
        lastSentWalkX = -1;
        lastSentWalkY = -1;
        lastSentDoorCell = "";
        lastSentDoorTime = 0;
        lastSprintTime = 0;
        lastAttackTarget = "";
        currentCellTracker = curCell;
        doorStuckTimer = 0;
        isUnstucking = false;
        bot.sleep(150);
        continue;
      }

      // B. Tick Sensor State Tracker
      tracker.tick(dt);
      const inCombatNow = tracker.getInCombat();
      oocTimer = inCombatNow ? 0.0 : tracker.getTimeSinceCombatSec();

      // C. Evaluasi Eliminasi Lawan & Transisi Mode 2
      const enemies = tracker.getEnemies();
      const oppInRoom = enemies.find(
        (e) => e.cell.toLowerCase() === curCell.toLowerCase() && e.alive
      );
      const oppInMid = enemies.some(
        (e) => e.cell.toLowerCase() === "crosslower" && e.alive
      );

      if (oppInRoom) {
        engagedOpponentName = oppInRoom.username;
        wave.waveActive = true;
        wave.canReturnToSafezone = false;
      } else if (oppInMid) {
        wave.canReturnToSafezone = false;
      } else if (engagedOpponentName && curCell.toLowerCase() !== safezoneCell.toLowerCase()) {
        const trackedOpp = enemies.find(
          (e) => e.username.toLowerCase() === engagedOpponentName!.toLowerCase()
        );
        if (
          !trackedOpp ||
          !trackedOpp.alive ||
          trackedOpp.cell.toLowerCase() === "enter0" ||
          trackedOpp.cell.toLowerCase() === "enter1"
        ) {
          engagedOpponentName = null;
          wave.opponentKilledInWave = true;
          wave.canReturnToSafezone = true;
          wave.teamKills += 1;
          bot.log(`[WaveTracker] Lawan duel tereliminasi! Skor: ${wave.teamKills}/${config.killTarget}`);
        }
      }

      // D. Safezone Rest Handler (Otomatis rest saat di Safezone sampai HP penuh)
      const curCellLower = curCell.toLowerCase();
      const inMySafezone = curCellLower === safezoneCell.toLowerCase();
      const hpPct = bot.player.maxHealth > 0 ? (bot.player.health / bot.player.maxHealth) : 1.0;

      if (inMySafezone) {
        if (hpPct < 0.99) {
          if (!isResting) {
            isResting = true;
            bot.log(`[SafezoneRest] Memasuki Safezone dengan HP ${(hpPct * 100).toFixed(0)}%. Memulai rest hingga nyawa penuh...`);
            try {
              bot.flash.callGameFunction("world.myAvatar.pMC.stopWalking");
            } catch (_) {}
            bot.player.rest(true);
          }
          bot.sleep(200);
          continue; // Matikan seluruh aksi agent (movement & combat) saat mode rest!
        } else if (isResting) {
          isResting = false;
          bot.log(`[SafezoneRest] Nyawa sudah penuh (100%)! Selesai rest, langsung lanjut bergerak.`);
          wave.waveNumber += 1;
          wave.waveActive = false;
          wave.opponentKilledInWave = false;
          wave.canReturnToSafezone = false;
          resetTeamPolicyState();
        }
      } else {
        isResting = false;
      }

      // E. Status Kesiapan Skill Murni [S1..S4] + fraksi cooldown (AA berjalan otomatis saat target engaged)
      const enemyInSameRoom = Boolean(oppInRoom);
      const { ready: skillsReady, cdFracs: skillsCdFracs } = getSkillsReadySnapshot1v1(now, enemyInSameRoom, tracker);

      if (now - lastClassCheckTs >= 3000) {
        lastClassCheckTs = now;
        const freshClass = bot.flash.get<string>("world.myAvatar.objData.strClassName");
        if (freshClass) cachedClassName = freshClass;
      }
      const clsLower = cachedClassName.toLowerCase();
      const isRangedClass = clsLower.includes("bard") || clsLower.includes("healer");

      // F. Pure RL Forward Inference (Unified Reactive PvP v3, Deterministic)
      const decision = inferTeam2v2Decision(
        tracker,
        cachedClassName,
        skillsReady,
        inCombatNow,
        oocTimer,
        0.0,
        skillsCdFracs
      );

      // G. Eksekusi Fisik Murni Tanpa Override Koordinat
      const selfEntity = tracker.getSelf();
      executeDecision(decision, selfEntity.isStunned, tracker, isRangedClass, enemyInSameRoom);

      bot.sleep(100); // 10 Hz cycle tick
    }

    bot.log(`[Pure RL AI] Match selesai! Skor Akhir: ${wave.teamKills}/${config.killTarget}`);
  } catch (e) {
    bot.log(`[FATAL] ${e instanceof Error ? e.stack : String(e)}`);
    throw e;
  }
}