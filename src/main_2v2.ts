/**
 * @file main_2v2.ts
 * @description Entry-point script for 2v2 Non-OP BludrutBrawl in Turu with Pure RL Entity-Pointer MAPPO Policy.
 * Supports all 5 legal 2v2 Non-OP classes (Battle Warrior, Battle Bard, Classic Ninja, Classic Defender, Classic Dragonlord).
 * Run with:
 *   ./scripts/run-turu-headless.sh --user <user> --server <server> --run-script src/main_2v2.ts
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
import type { CombatDecision } from "./state/types";

declare const process: { argv?: string[]; env?: Record<string, string> } | undefined;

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

let desyncSuspectUntil = 0;
let wasStunned = false;

let doorStuckTimer = 0;
let doorTrackX = -1;
let doorTrackY = -1;
let isUnstucking = false;
let unstuckSent = false;
let unstuckUntil = 0;
let unstuckTargetX = 488;
let unstuckTargetY = 385;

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

// Baca $tha dan world.actions.active secara hemat (0 IPC saat GCD atau cache masih segar!)
// Cooldown & GCD HANYA dikunci jika %gar% benar-benar terkirim ke server (tracker.getConfirmedSkillTs),
// sehingga cast gagal (e.g. target geser 5px keluar dy<=32) tidak pernah kena Fake Cooldown Lockout 10-30 detik!
function getSkillsReadySnapshot(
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

  // Refresh array world.actions.active tiap 250ms saat combat, atau 1000ms saat jalan cross-room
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

function getCurrentDoors(cell: string): readonly DoorTriggerArea[] {
  if (!cell) return [];
  if (ROOM_DOORS[cell]) return ROOM_DOORS[cell]!;
  const canonical = SCREEN_NAMES.find((s) => s.toLowerCase() === cell.toLowerCase());
  return canonical ? ROOM_DOORS[canonical] || [] : [];
}

function triggerMovement(
  x: number,
  y: number,
  isSprint: boolean,
  isStunned: boolean,
  tracker: EntityTracker,
  enemyInSameRoom: boolean,
  targetDoorCell?: string,
  forceBypassDoorGuard = false
): boolean {
  if (isStunned) return false;

  const now = Date.now();
  const self = tracker.getSelf();
  // Guard: jangan kirim %mv% jika Flash belum sinkron (posisi 0,0)
  if (self.x <= 0 && self.y <= 0) return false;

  const isMoving = Boolean(bot.flash.get<boolean>("world.myAvatar.pMC.mcChar.onMove"));
  const inCombat = tracker.getInCombat();
  const safeSp = tracker.getSafeSelfSp(inCombat);

  const intX = Math.round(x);
  const intY = Math.round(y);
  const distFromSelf = Math.hypot(intX - self.x, intY - self.y);
  const targetDist = Math.hypot(intX - lastSentWalkX, intY - lastSentWalkY);
  const currentCell = self.cell || bot.player.cell;

  if (
    !forceBypassDoorGuard &&
    targetDoorCell &&
    isMoving &&
    currentCell === lastSentWalkCell &&
    lastSentDoorCell === targetDoorCell &&
    now - lastSentDoorTime < 450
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

  const spMargin = inCombat ? AQW_SPRINT_STAMINA_COST + 5 : AQW_SPRINT_STAMINA_COST;
  const sprintCooldownOk = now - lastSprintTime >= 1500 || safeSp >= 95;
  const canReallySprint =
    !forceBypassDoorGuard &&
    isSprint &&
    sprintCooldownOk &&
    safeSp >= spMargin &&
    distFromSelf >= 110;
  const targetSpeed = canReallySprint ? AQW_SPRINT_WALK_SPEED : AQW_DEFAULT_WALK_SPEED;

  const sameDestination = currentCell === lastSentWalkCell && targetDist < 40;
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

  try {
    bot.flash.callGameFunction("world.myAvatar.pMC.walkTo", intX, intY, targetSpeed);
  } catch (_) {}

  return true;
}

function syncStopAtCurrentPos(isStunned: boolean): void {
  const now = Date.now();
  if (isStunned) return;
  if (now - lastSprintTime < 300) return;
  if (lastSentDoorCell && now - lastSentDoorTime < 400) return;
  if (now - lastStopSyncTime < 250) return;

  const isMoving = Boolean(bot.flash.get<boolean>("world.myAvatar.pMC.mcChar.onMove"));
  if (!isMoving) return;

  const curX = Math.round(Math.min(WALK_BOUNDS.xMax, Math.max(WALK_BOUNDS.xMin, bot.player.x)));
  const curY = Math.round(Math.min(WALK_BOUNDS.yMax, Math.max(WALK_BOUNDS.yMin, bot.player.y)));
  if (bot.player.cell === lastSentWalkCell && Math.hypot(curX - lastSentWalkX, curY - lastSentWalkY) < 40) {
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

function selectTargetInClient(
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

  const allyEnt = tracker.getAllies().find((a) => a.username.toLowerCase() === lower);
  if (allyEnt) {
    // Hanya target rekan setim bila memang sedang cast skill friendly ke ally tersebut
    if (combatAction !== "NONE" && allyEnt.entId > 0) {
      try {
        bot.flash.callGameFunction("world.setTarget", `world.avatars.${allyEnt.entId}`);
      } catch (_) {}
    }
    return;
  }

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
    // Sinkronkan target Flash seketika sebelum useSkill() agar skill tidak pernah nyangkut di musuh sebelumnya
    if (enemyEnt.entId > 0) {
      try {
        bot.flash.callGameFunction("world.setTarget", `world.avatars.${enemyEnt.entId}`);
      } catch (_) {}
    }
    if (combatAction !== "NONE" || lower !== lastAttackTarget || now - lastAttackCallTs >= 400) {
      lastAttackTarget = lower;
      lastAttackCallTs = now;
      bot.combat.attackPlayer(targetName);
    }
  }
}

function executeDecision2v2(
  decision: CombatDecision,
  isStunned: boolean,
  tracker: EntityTracker,
  isRangedClass: boolean,
  enemyInSameRoom: boolean
): void {
  const now = Date.now();
  const movement = decision.movement;
  const combatAction = decision.combatAction;

  if (wasStunned && !isStunned) desyncSuspectUntil = now + 6000;
  wasStunned = isStunned;

  if (decision.targetName) {
    selectTargetInClient(decision.targetName, combatAction, tracker, isRangedClass);
  }

  let execX = movement.targetX;
  let execY = movement.targetY;
  const doors = getCurrentDoors(bot.player.cell);

  // 350ms Vertical/Center DoorSync Fail-Safe (termasuk corner-stuck di blok isSolid x<=125 / x>=855 y<=315)
  const insideAnyDoor = doors.some(
    (d) => bot.player.x >= d.xMin && bot.player.x <= d.xMax && bot.player.y >= d.yMin && bot.player.y <= d.yMax
  );
  const nearTargetDoor = Boolean(
    movement.targetCell &&
      movement.type !== "STAND" &&
      doors.some((d) => {
        if (d.targetCell !== movement.targetCell) return false;
        const cx = Math.min(d.xMax, Math.max(d.xMin, bot.player.x));
        const cy = Math.min(d.yMax, Math.max(d.yMin, bot.player.y));
        return Math.hypot(bot.player.x - cx, bot.player.y - cy) <= 130;
      })
  );
  const stuckAtTopCorner =
    movement.type !== "STAND" &&
    bot.player.y <= 325 &&
    (bot.player.x <= 135 || bot.player.x >= 845);

  if ((insideAnyDoor || nearTargetDoor || stuckAtTopCorner) && !isStunned && !isUnstucking) {
    if (doorStuckTimer === 0) {
      doorStuckTimer = now;
      doorTrackX = bot.player.x;
      doorTrackY = bot.player.y;
    } else {
      const moved = Math.hypot(bot.player.x - doorTrackX, bot.player.y - doorTrackY);
      if (!insideAnyDoor && moved > 35) {
        doorStuckTimer = now;
        doorTrackX = bot.player.x;
        doorTrackY = bot.player.y;
      } else if (now - doorStuckTimer >= (now < desyncSuspectUntil ? 650 : 950)) {
        isUnstucking = true;
        unstuckSent = false;
        const unstuckDurMs = stuckAtTopCorner ? 550 : 350;
        unstuckUntil = now + unstuckDurMs;
        const stuckDoor =
          doors.find((d) => d.targetCell === movement.targetCell) ??
          doors.find((d) => bot.player.x >= d.xMin && bot.player.x <= d.xMax && bot.player.y >= d.yMin && bot.player.y <= d.yMax);
        const doorCenterX = stuckDoor
          ? stuckDoor.yMin >= 450
            ? Math.round(Math.min(760, Math.max(200, bot.player.x)))
            : Math.round(0.5 * (stuckDoor.xMin + stuckDoor.xMax))
          : Math.round(Math.min(820, Math.max(140, bot.player.x + (bot.player.x > 488 ? -30 : 30))));
        if (stuckAtTopCorner) {
          unstuckTargetX = bot.player.x >= 845 ? 780 : 200;
          unstuckTargetY = 365;
        } else {
          unstuckTargetX = doorCenterX;
          unstuckTargetY = bot.player.y <= 315 ? 355 : bot.player.y >= 445 ? 415 : 380;
        }
        lastSentDoorCell = "";
        lastSentWalkX = -1;
        lastSentWalkY = -1;
        bot.log(`[DoorSync] Mundur ${unstuckDurMs}ms ke (${unstuckTargetX}, ${unstuckTargetY})`);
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
        execMoveType = "WALK";
        forceBypassDoorGuard = true;
        unstuckSent = true;
      } else {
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

  // Combat Execution FIRST (hanya catat attempt debounce 250ms; full CD/GCD dicatat via packetSent %gar%!)
  if (combatAction === "USE_SKILL_1") {
    bot.skills.useSkill(1);
    lastSkillAttemptTs[1] = now;
  } else if (combatAction === "USE_SKILL_2") {
    bot.skills.useSkill(2);
    lastSkillAttemptTs[2] = now;
  } else if (combatAction === "USE_SKILL_3") {
    bot.skills.useSkill(3);
    lastSkillAttemptTs[3] = now;
  } else if (combatAction === "USE_SKILL_4") {
    bot.skills.useSkill(4);
    lastSkillAttemptTs[4] = now;
  }

  if (!skipMoveThisTick) {
    if (execMoveType !== "STAND") {
      triggerMovement(
        execX, execY, execMoveType === "SPRINT", isStunned, tracker, enemyInSameRoom,
        isUnstucking ? undefined : movement.targetCell, forceBypassDoorGuard
      );
    } else if (!isStunned) {
      syncStopAtCurrentPos(isStunned);
    }
  }

  if (combatAction !== "NONE" || movement.type !== "STAND") {
    const logKey = `${combatAction}|${movement.type}|${decision.targetName ?? ""}`;
    if (logKey !== lastLoggedReason || now - lastLogTime >= 1000) {
      lastLoggedReason = logKey;
      lastLogTime = now;
      bot.log(decision.reason);
    }
  } else if (now - lastStandLogTime >= 2000) {
    lastStandLogTime = now;
    const safeSp = tracker.getSafeSelfSp(tracker.getInCombat());
    bot.log(`${decision.reason} | SafeSP:${Math.round(safeSp)}${isStunned ? " [STUNNED]" : ""}`);
  }
}

interface Shared2v2Config {
  runId: string;
  room: string;
  team?: "blue" | "red";
  joinOrder: number;
  desiredClass?: string;
  waitPlayers: number;
  telemetry: boolean;
}

function readShared2v2Config(usernameLower: string): Shared2v2Config {
  const cfg: Shared2v2Config = {
    runId: "",
    room: "bludrutbrawl-99999",
    joinOrder: 0,
    waitPlayers: 0,
    telemetry: false,
  };
  try {
    const lines = bot.army.readLog("pvp_2v2_config");
    for (const raw of lines) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq <= 0) continue;
      const key = line.slice(0, eq).trim().toLowerCase();
      const val = line.slice(eq + 1).trim();
      if (!val) continue;
      if (key === "run_id") cfg.runId = val;
      else if (key === "room") {
        cfg.room = val.toLowerCase().startsWith("bludrutbrawl") ? val : `bludrutbrawl-${val}`;
      } else if (key === "wait_players") {
        const n = parseInt(val, 10);
        if (!Number.isNaN(n) && n >= 0) cfg.waitPlayers = n;
      } else if (key === "telemetry") {
        cfg.telemetry = val === "1" || val.toLowerCase() === "true";
      } else if (usernameLower && key === `team.${usernameLower}`) {
        const t = val.toLowerCase();
        if (t === "blue" || t === "red") cfg.team = t;
      } else if (usernameLower && key === `order.${usernameLower}`) {
        const o = parseInt(val, 10);
        if (!Number.isNaN(o) && o > 0) cfg.joinOrder = o;
      } else if (usernameLower && key === `class.${usernameLower}`) {
        cfg.desiredClass = val;
      }
    }
  } catch (_) {}
  return cfg;
}

function waitForJoinTurn(runId: string, myOrder: number): void {
  if (!runId || myOrder <= 1) return;
  const needed = myOrder - 1;
  const deadline = Date.now() + needed * 25_000;
  let lastLog = 0;
  while (!bot.shouldExit && Date.now() < deadline) {
    let joinedBeforeMe = 0;
    try {
      const lines = bot.army.readLog("pvp_2v2_sync");
      const seen = new Set<number>();
      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith(`joined:${runId}:`)) continue;
        const slot = parseInt(line.split(":")[2] ?? "", 10);
        if (!Number.isNaN(slot) && slot >= 1 && slot < myOrder) seen.add(slot);
      }
      joinedBeforeMe = seen.size;
    } catch (_) {}
    if (joinedBeforeMe >= needed) return;
    const now = Date.now();
    if (now - lastLog >= 2500) {
      lastLog = now;
      bot.log(`[2v2 Sync] Menunggu giliran join room (slot ${myOrder}, sudah masuk: ${joinedBeforeMe}/${needed})...`);
    }
    bot.sleep(300);
  }
  bot.log(`[2v2 Sync] Timeout tunggu giliran slot ${myOrder}, lanjut join room.`);
}

export default async function main(): Promise<void> {
  try {
    bot.log(`[MAPPO 2v2] Menunggu login & karakter selesai dimuat...`);
    while (!bot.player.loggedIn || !bot.player.loaded) bot.sleep(500);

    const myUserLower = (bot.player.username || "").trim().toLowerCase();
    const sharedCfg = readShared2v2Config(myUserLower);

    const rawArgs = typeof process !== "undefined" && process.argv ? process.argv : [];
    const teamArg =
      sharedCfg.team ??
      rawArgs.find((a) => a.startsWith("--team="))?.split("=")[1]?.toLowerCase() ??
      (rawArgs.includes("--red") || rawArgs.includes("red") ? "red" : undefined) ??
      (rawArgs.includes("--blue") || rawArgs.includes("blue") ? "blue" : undefined) ??
      (typeof process !== "undefined" && process.env?.AQW_TEAM ? process.env.AQW_TEAM.toLowerCase() : undefined);

    let isRedTeam = teamArg === "red";
    let safezoneCell = isRedTeam ? "Enter1" : "Enter0";
    let combatCell = isRedTeam ? "Morale1C" : "Morale0C";

    const config = createMatchConfig("2v2", {
      mapName: "bludrutbrawl",
      combatCell,
      safezoneCell,
    });

    bot.log(
      `[MAPPO 2v2] Init akun=${bot.player.username} | TargetTim=${isRedTeam ? "RED" : "BLUE"} | Room=${sharedCfg.room}` +
        (sharedCfg.joinOrder > 0 ? ` | JoinOrder=#${sharedCfg.joinOrder}` : "")
    );

    bot.options.infiniteRange = false;
    bot.options.aggroMonsters = false;
    bot.options.aggroAllMonsters = false;
    bot.options.attackWithoutTarget = false;

    // Auto-equip class yang diminta (hanya jika belum terpasang & belum di arena combat)
    if (sharedCfg.desiredClass && bot.map.name.toLowerCase() !== "bludrutbrawl") {
      const curCls = (bot.player.currentClass ?? "").trim();
      if (curCls.toLowerCase() !== sharedCfg.desiredClass.toLowerCase()) {
        bot.log(`[2v2 Setup] Equip class "${sharedCfg.desiredClass}" (saat ini: "${curCls || "unknown"}")...`);
        try {
          bot.inventory.equipItem(sharedCfg.desiredClass);
          bot.sleep(1000);
        } catch (e) {
          bot.log(`[2v2 Setup] Gagal auto-equip "${sharedCfg.desiredClass}": ${String(e)}`);
        }
      }
    }

    loadTeamWeights();

    if (bot.map.name.toLowerCase() !== "bludrutbrawl") {
      // Join bergiliran (1=Blue1, 2=Red1, 3=Blue2, 4=Red2) agar pembagian tim server AQW 100% sesuai
      waitForJoinTurn(sharedCfg.runId, sharedCfg.joinOrder);
      const joinCell = isRedTeam ? "Enter1" : "Enter0";
      bot.log(`[2v2 Setup] Joining ${sharedCfg.room} (${joinCell})...`);
      bot.map.join(sharedCfg.room, joinCell, "Spawn");
      bot.wait.forMapLoad("bludrutbrawl", 30);
      bot.sleep(900);
    }

    if (sharedCfg.runId && sharedCfg.joinOrder > 0) {
      try {
        bot.army.appendLog("pvp_2v2_sync", `joined:${sharedCfg.runId}:${sharedCfg.joinOrder}:${myUserLower}`);
      } catch (_) {}
    }

    // Sinkronisasi start: tunggu semua 4 pemain masuk room di safezone sebelum serentak maju
    if (sharedCfg.waitPlayers > 1) {
      const waitDeadline = Date.now() + 60_000;
      let lastWaitLog = 0;
      while (!bot.shouldExit && Date.now() < waitDeadline) {
        const count = bot.map.playerNames.length;
        if (count >= sharedCfg.waitPlayers) {
          bot.log(`[2v2 Sync] Semua ${count}/${sharedCfg.waitPlayers} pemain sudah di room! Memulai match dalam 1.5s...`);
          bot.sleep(1500);
          break;
        }
        const now = Date.now();
        if (now - lastWaitLog >= 3000) {
          lastWaitLog = now;
          bot.log(`[2v2 Sync] Menunggu semua pemain masuk room (${count}/${sharedCfg.waitPlayers})...`);
        }
        bot.sleep(300);
      }
    }

    const tracker = new EntityTracker();

    // Telemetry recorder opt-in (via pvp_2v2_config telemetry=1 atau AQW_TELEMETRY=1; default OFF)
    const enableTelemetry =
      sharedCfg.telemetry || (typeof process !== "undefined" && process.env?.AQW_TELEMETRY === "1");
    if (enableTelemetry) {
      attachCombatTelemetryListeners({
        onlySelf: true,
        includeSnapshots: false,
        getInCombat: () => tracker.getInCombat(),
      });
    }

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
    bot.log(`[TeamSync 2v2] Tim: ${isRedTeam ? "RED" : "BLUE"} | Safezone: ${safezoneCell} | Class: ${detectedClass}`);

    let cachedClassName = detectedClass;
    let lastClassCheckTs = Date.now();
    let lastLoopTs = Date.now();
    let isResting = false;

    while (!bot.shouldExit) {
      const now = Date.now();
      const dt = Math.max(0.001, (now - lastLoopTs) / 1000.0);
      lastLoopTs = now;

      if (!bot.player.alive) {
        isResting = false;
        lastSprintTime = 0;
        lastAttackTarget = "";
        resetTeamPolicyState();
        bot.sleep(500);
        continue;
      }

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
        // Segera continue agar iterasi berikutnya memanggil tracker.tick() dengan koordinat spawn baru (bukan stale!)
        continue;
      }

      tracker.tick(dt);
      const inCombat = tracker.getInCombat();
      const oocTimer = tracker.getTimeSinceCombatSec();

      const inMySafezone = curCell.toLowerCase() === safezoneCell.toLowerCase();
      const hpPct = bot.player.maxHealth > 0 ? bot.player.health / bot.player.maxHealth : 1.0;
      if (inMySafezone) {
        if (hpPct < 0.99) {
          if (!isResting) {
            isResting = true;
            try {
              bot.flash.callGameFunction("world.myAvatar.pMC.stopWalking");
            } catch (_) {}
            bot.player.rest(true);
          }
          bot.sleep(200);
          continue;
        } else if (isResting) {
          isResting = false;
          resetTeamPolicyState();
        }
      } else {
        isResting = false;
      }

      const enemyInSameRoom = Boolean(tracker.getSameCellOpponent());
      const { ready: skillsReady, cdFracs: skillsCdFracs } = getSkillsReadySnapshot(now, enemyInSameRoom, tracker);

      if (now - lastClassCheckTs >= 3000) {
        lastClassCheckTs = now;
        const freshClass = bot.flash.get<string>("world.myAvatar.objData.strClassName");
        if (freshClass) cachedClassName = freshClass;
      }
      const clsLower = cachedClassName.toLowerCase();
      const isRangedClass = clsLower.includes("bard") || clsLower.includes("healer");

      const decision = inferTeam2v2Decision(
        tracker,
        cachedClassName,
        skillsReady,
        inCombat,
        oocTimer,
        0.0,
        skillsCdFracs
      );

      executeDecision2v2(decision, tracker.getSelf().isStunned, tracker, isRangedClass, enemyInSameRoom);
      bot.sleep(100);
    }
  } catch (e) {
    bot.log(`[FATAL 2v2] ${e instanceof Error ? e.stack : String(e)}`);
    throw e;
  }
}
