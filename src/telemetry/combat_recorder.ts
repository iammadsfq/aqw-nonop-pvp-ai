/**
 * @file combat_recorder.ts
 * @description Built-in AQW Server Telemetry & Combat Trace (`ct`) Recorder for Turu.
 *
 * No external packet sniffer (like Wireshark) is needed! This script hooks directly
 * into Turu's AVM2 memory (`world.actions.active`, `world.myAvatar.dataLeaf`) and
 * SmartFoxServer packet stream (`bot.events.on("extensionPacket")`) to record:
 *   1. Exact class skill specifications (`mp`, `cd`, `range`, `damage`, `tgt`, `typ`)
 *   2. Exact server-computed character stats (`$ap`, `$sp`, `$tcr`, `$scm`, `$tdo`, `$tha`, `wDPS`)
 *   3. Every real-time `ct` (Combat Trace) packet (`sarsa` damage hits/crits/dodges,
 *      `a` aura applications & durations, `p`/`m` HP & Mana deltas)
 *
 * Output is saved as JSON Lines (JSONL) in:
 *   ~/.local/share/Turu/army/aqw_combat_telemetry.log
 */

import { bot } from "turu";

const TELEMETRY_LOG_NAME = "aqw_combat_telemetry";

interface TelemetryRecord {
    ts: number;
    type:
        | "class_spec"
        | "combat_trace"
        | "player_sent_action"
        | "movement_packet"
        | "door_transition"
        | "regen_tick"
        | "map_snapshot";
    className: string | null;
    map: string;
    cell: string;
    payload: unknown;
}

let cachedMetaTs = 0;
let cachedClassName: string | null = null;
let cachedMapName = "";
let cachedCellName = "";
let cachedUsername = "";
let cachedEntId = 0;

function refreshTelemetryMeta(force = false): void {
    const now = Date.now();
    if (!force && now - cachedMetaTs < 500 && cachedMapName && cachedCellName) return;
    cachedMetaTs = now;
    try {
        const cls = bot.player.currentClass;
        if (cls) cachedClassName = cls;
        cachedMapName = bot.map.name || cachedMapName;
        cachedCellName = bot.player.cell || cachedCellName;
        if (!cachedUsername && bot.player.loggedIn) {
            cachedUsername = (bot.player.username || "").toLowerCase();
        }
        if (!cachedEntId) {
            const uid = bot.flash.get<number>("world.myAvatar.uid");
            if (typeof uid === "number" && uid > 0) cachedEntId = uid;
        }
    } catch (_) {}
}

function getStamina(): number {
    const rawSp = bot.flash.get<number>("world.myAvatar.dataLeaf.intSP");
    return typeof rawSp === "number" && !Number.isNaN(rawSp) ? rawSp : 100;
}

function writeTelemetry(type: TelemetryRecord["type"], payload: unknown, useCachedMeta = false): void {
    if (useCachedMeta) {
        refreshTelemetryMeta(false);
    } else {
        refreshTelemetryMeta(true);
    }
    const record: TelemetryRecord = {
        ts: Date.now(),
        type,
        className: cachedClassName,
        map: cachedMapName,
        cell: cachedCellName,
        payload,
    };
    bot.army.appendLog(TELEMETRY_LOG_NAME, JSON.stringify(record));
}

/**
 * Extracts and records the complete class specification and stat sheet directly
 * from the game's AVM2 memory (`world.actions.active` & `world.myAvatar.dataLeaf`).
 */
export function recordCurrentClassSpecification(): void {
    const className = bot.player.currentClass ?? "Unknown";
    const classRank = bot.player.currentClassRank;
    const stats = bot.player.stats;
    const dataLeaf = bot.flash.get<Record<string, unknown> | null>("world.myAvatar.dataLeaf");
    const activeActions = bot.flash.get<unknown[] | null>("world.actions.active");
    const equippedItems = bot.inventory.items
        .filter((i) => i.equipped)
        .map((i) => ({
            id: i.id,
            name: i.name,
            category: i.category,
            equipSlot: i.equipSlot,
            enhancementLevel: i.enhancementLevel,
            enhancementPatternId: i.enhancementPatternId,
        }));

    const specPayload = {
        username: bot.player.username,
        level: bot.player.level,
        className,
        classRank,
        maxHealth: bot.player.maxHealth,
        maxMana: bot.player.maxMana,
        walkSpeed: bot.player.walkSpeed,
        computedStats: stats,
        rawSta: dataLeaf?.sta ?? null,
        wDPS: dataLeaf?.wDPS ?? null,
        equippedItems,
        skills: activeActions ?? bot.player.skills,
    };

    writeTelemetry("class_spec", specPayload);
    bot.log(
        `[Telemetry] Recorded class spec for "${className}" (Rank ${classRank}, MaxHP=${bot.player.maxHealth}, Skills=${Array.isArray(activeActions) ? activeActions.length : 0}).`,
    );
}

/**
 * Records all cells and NPC monsters (Brawlers, Restorers, Captains) in the current map.
 */
export function recordMapSnapshot(): void {
    const cells = bot.map.cells;
    const monsters = bot.monsters.mapMonsters;
    writeTelemetry("map_snapshot", {
        mapName: bot.map.name,
        fullName: bot.map.fullName,
        roomId: bot.map.roomId,
        cells,
        monsters,
    });
    bot.log(
        `[Telemetry] Recorded map snapshot for "${bot.map.fullName}" (${cells.length} cells, ${monsters.length} NPCs).`,
    );
}

export interface TelemetryListenerOptions {
    /** Jika true, hanya catat paket `ct` yang melibatkan pemain ini sendiri (cegah 4x duplikasi I/O pada 2v2!). */
    onlySelf?: boolean;
    /** Jika false, lewati bacaan berat bot.self.snapshots/bot.target.snapshots di setiap gar. */
    includeSnapshots?: boolean;
    /** Callback opsional untuk status PvP inCombat yang akurat (karena bot.player.inCombat selalu false di PvP). */
    getInCombat?: () => boolean;
}

function ctInvolvesSelf(dataObj: any): boolean {
    if (!cachedUsername && !cachedEntId) return true;
    const pTag = cachedEntId > 0 ? `p:${cachedEntId}` : "";
    if (dataObj.p && typeof dataObj.p === "object") {
        for (const k of Object.keys(dataObj.p)) {
            if (cachedUsername && k.toLowerCase() === cachedUsername) return true;
        }
    }
    if (Array.isArray(dataObj.sarsa)) {
        for (const s of dataObj.sarsa) {
            if (pTag && s?.cInf === pTag) return true;
            if (Array.isArray(s?.a) && pTag && s.a.some((h: any) => h?.tInf === pTag)) return true;
        }
    }
    if (Array.isArray(dataObj.a)) {
        for (const a of dataObj.a) {
            if (pTag && (a?.tInf === pTag || a?.cInf === pTag)) return true;
        }
    }
    return false;
}

/**
 * Hooks into incoming SmartFox extension packets and outgoing client packets
 * to capture live server combat traces, skill activations, and player movements.
 */
export function attachCombatTelemetryListeners(options: TelemetryListenerOptions = {}): () => void {
    const onlySelf = options.onlySelf ?? false;
    const includeSnapshots = options.includeSnapshots ?? true;
    const getInCombat = options.getInCombat;
    refreshTelemetryMeta(true);

    const unsubscribeExt = bot.events.on("extensionPacket", (packet: any) => {
        try {
            const dataObj = packet?.params?.dataObj ?? packet;
            if (!dataObj || typeof dataObj !== "object") return;

            const cmd = dataObj.cmd as string | undefined;
            if (cmd === "uotls" && dataObj.o?.strFrame && cachedUsername) {
                const unm = String(dataObj.unm || dataObj.o.uoName || "").toLowerCase();
                if (unm === cachedUsername) cachedCellName = String(dataObj.o.strFrame);
            }
            if (
                cmd === "ct" ||
                cmd === "sAct" ||
                cmd === "pvpScore" ||
                cmd === "PVPS" ||
                dataObj.sarsa !== undefined ||
                dataObj.a !== undefined
            ) {
                if (onlySelf && !ctInvolvesSelf(dataObj)) return;
                writeTelemetry("combat_trace", dataObj, true);
            }
        } catch (err) {
            bot.log(`[Telemetry] Packet parse error: ${String(err)}`);
        }
    });

    const unsubscribeSent = bot.events.on("packetSent", (rawPacket: string) => {
        if (
            rawPacket.includes("%gar%") ||
            rawPacket.includes("%restRequest%") ||
            rawPacket.includes("%aggroMon%")
        ) {
            const payload: Record<string, unknown> = {
                packet: rawPacket,
                selfHp: bot.player.health,
                selfMp: bot.player.mana,
                selfSp: getStamina(),
                selfX: bot.player.x,
                selfY: bot.player.y,
            };
            if (includeSnapshots) {
                payload.selfAuras = bot.self.snapshots;
                payload.targetAuras = bot.target.snapshots;
            }
            writeTelemetry("player_sent_action", payload, true);
        } else if (rawPacket.includes("%mv%")) {
            const parts = rawPacket.split("%").filter((s) => s.length > 0);
            const mvIdx = parts.indexOf("mv");
            const targetX = mvIdx >= 0 ? Number(parts[mvIdx + 2]) : null;
            const targetY = mvIdx >= 0 ? Number(parts[mvIdx + 3]) : null;
            const speed = mvIdx >= 0 ? Number(parts[mvIdx + 4]) : null;
            writeTelemetry("movement_packet", {
                packet: rawPacket,
                fromX: bot.player.x,
                fromY: bot.player.y,
                targetX,
                targetY,
                speed,
                isSprint: speed !== null && speed > 8,
                selfSp: getStamina(),
                inCombat: getInCombat ? getInCombat() : bot.player.inCombat,
            }, true);
        }
    });

    bot.log(`[Telemetry] Live Pro-Match Telemetry hooks active (${onlySelf ? "lightweight/self-only" : "full"})! Recording to ~/.local/share/Turu/army/aqw_combat_telemetry.log`);
    return () => {
        try { unsubscribeExt(); } catch (_) {}
        try { unsubscribeSent(); } catch (_) {}
    };
}

export default function main(): void {
    bot.log("==========================================================");
    bot.log("[AQW Telemetry Recorder] Waiting for player login & load...");
    bot.log("==========================================================");

    while (!bot.player.loggedIn || !bot.player.loaded) {
        bot.sleep(500);
    }

    // Automatically join private /bludrutbrawl room if currently in battleon or another lobby
    if (bot.map.name.toLowerCase() !== "bludrutbrawl") {
        bot.log("[Telemetry] Joining private /bludrutbrawl-99999 arena for calibration...");
        bot.map.join("bludrutbrawl-99999", "Enter0", "Spawn");
        bot.wait.forMapLoad("bludrutbrawl", 30);
        bot.sleep(1000);
    }

    recordMapSnapshot();

    let lastRecordedClass = "";
    let lastRecordedMap = bot.map.name.toLowerCase();

    // 1. Hook into incoming server packets (specifically `ct` combat trace & `sAct` skill packets)
    const detachListeners = attachCombatTelemetryListeners();

    bot.log("[Telemetry] Packet hooks active! Recording to ~/.local/share/Turu/army/aqw_combat_telemetry.log");

    // Track state for Door Transitions and HP/MP/Stamina Regeneration rates
    let prevCell = bot.player.cell;
    let prevPad = bot.player.pad;
    let prevX = bot.player.x;
    let prevY = bot.player.y;

    let prevHp = bot.player.health;
    let prevMp = bot.player.mana;
    let prevSp = getStamina();
    let prevInCombat = bot.player.inCombat;
    let lastTickTs = Date.now();
    let lastCombatExitTs = bot.player.inCombat ? 0 : Date.now();

    try {
        while (!bot.shouldExit) {
            if (bot.player.loggedIn && bot.player.loaded) {
                const now = Date.now();
                const currentClass = bot.player.currentClass ?? "";
                if (currentClass && currentClass !== lastRecordedClass) {
                    recordCurrentClassSpecification();
                    lastRecordedClass = currentClass;
                }

                const currentMap = bot.map.name.toLowerCase();
                if (currentMap && currentMap !== lastRecordedMap && !bot.map.loading) {
                    recordMapSnapshot();
                    lastRecordedMap = currentMap;
                }

                const curCell = bot.player.cell;
                const curPad = bot.player.pad;
                const curX = bot.player.x;
                const curY = bot.player.y;

                // Detect screen/door transition across the 16 BludrutBrawl screens
                if (curCell && prevCell && curCell !== prevCell) {
                    writeTelemetry("door_transition", {
                        fromCell: prevCell,
                        fromPad: prevPad,
                        exitX: prevX,
                        exitY: prevY,
                        toCell: curCell,
                        toPad: curPad,
                        spawnX: curX,
                        spawnY: curY,
                    });
                    bot.log(
                        `[Telemetry] Door transition: ${prevCell} (${Math.round(prevX)}, ${Math.round(prevY)}) -> ${curCell} [pad=${curPad}] (${Math.round(curX)}, ${Math.round(curY)})`,
                    );
                }
                prevCell = curCell;
                prevPad = curPad;
                prevX = curX;
                prevY = curY;

                // Track combat exit timestamp and HP/MP/SP regeneration ticks
                const curInCombat = bot.player.inCombat;
                if (prevInCombat && !curInCombat) {
                    lastCombatExitTs = now;
                }
                prevInCombat = curInCombat;

                const curHp = bot.player.health;
                const curMp = bot.player.mana;
                const curSp = getStamina();
                const deltaHp = curHp - prevHp;
                const deltaMp = curMp - prevMp;
                const deltaSp = curSp - prevSp;

                if (deltaHp !== 0 || deltaMp !== 0 || deltaSp !== 0) {
                    const dtMs = Math.max(1, now - lastTickTs);
                    writeTelemetry("regen_tick", {
                        dtMs,
                        inCombat: curInCombat,
                        state: bot.player.state,
                        timeSinceCombatExitMs: curInCombat ? 0 : now - lastCombatExitTs,
                        hp: curHp,
                        maxHp: bot.player.maxHealth,
                        deltaHp,
                        mp: curMp,
                        maxMp: bot.player.maxMana,
                        deltaMp,
                        sp: curSp,
                        maxSp: 100,
                        deltaSp,
                    });
                    prevHp = curHp;
                    prevMp = curMp;
                    prevSp = curSp;
                    lastTickTs = now;
                }
            }
            bot.sleep(100);
        }
    } finally {
        detachListeners();
        bot.log("[Telemetry] Stopped recording.");
    }
}
