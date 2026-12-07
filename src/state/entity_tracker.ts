// src/state/entity_tracker.ts
import { bot, PlayerInfo } from "turu";

export interface CanonicalStats {
  inDmgMult: number;     // Multiplier damage masuk (<1.0 mitigasi/shield, >1.0 vulnerability)
  outDmgMult: number;    // Multiplier damage keluar (>1.0 buff/boost, <1.0 debuff)
  manaCostMult: number;  // Multiplier konsumsi mana (1.0 = normal)
  critRate: number;      // Peluang crit
  dodgeRate: number;     // Peluang dodge ($tdo)
  hitRate: number;       // Bonus hit chance di atas 0.90 base ($thi)
  haste: number;         // Cooldown reduction ($tha)
}

export interface ActiveAura {
  name: string;
  cat?: string;
  durationRem: number;
  inDmgDelta?: number;
  outDmgDelta?: number;
  hitDelta?: number;
  hasteDelta?: number;
  sourceName?: string;
  isBuffOrHot?: boolean;
  isDebuff?: boolean;
  isDot?: boolean;
}

export interface TrackedEntity {
  username: string;
  entId: number;
  team: "blue" | "red" | "unknown";
  pvpTeam: number;       // -1: Unknown, 0: Blue (Team A), 1: Red (Team B)
  isAlly: boolean;
  cell: string;
  x: number;
  y: number;
  vx: number;            // EMA velocity X (px/sec)
  vy: number;            // EMA velocity Y (px/sec)
  prevX: number;
  prevY: number;
  prevCell: string;
  currentHp: number;
  maxHp: number;
  shieldHp: number;      // Safeguard (intSG) damage absorb shield
  hp_norm: number;       // currentHp / maxHp [0.0, 1.0]
  mp_norm: number;       // mp / 100.0 [0.0, 1.0]
  sp_norm: number;       // sp / 100.0 [0.0, 1.0]
  alive: boolean;
  stats: CanonicalStats;
  activeAuras: Map<string, ActiveAura>;
  hardCcRem: number;     // Sisa durasi hard CC / stun (detik)
  isStunned: boolean;
  tauntSourceName: string; // Deprecated (Taunt has no effect in AQW PvP)
  className: string;
  roleCategory: number;  // 0 = DPS/Warrior, 1 = Healer, 2 = Bard/Support
  thinAirStacks: number; // Classic Ninja Thin Air stacks (0..6, +0.05 dodge & +0.05 haste per stack)
  searingHeatStacks: number; // Classic Dragonlord Searing Heat stacks (0..4, -0.05 hit & -0.05 haste per stack)
  respawnTimer: number;  // Remaining respawn countdown in seconds (10s on death -> 0s on respawn)
  timeSinceLastAction: number;
  lastSeenTs: number;
}

interface AuraMeta {
  cat?: string;
  inDmgDelta?: number;   // Additive delta to $cai (verified: Warrior 0.9 + On Guard -0.50 = 0.40)
  outDmgDelta?: number;  // Additive delta to $cao (verified: Bard 1.0 + Drums +0.20 = 1.20)
  hitDelta?: number;     // Additive delta to $thi (verified: Shadowblade -1.0, Searing Heat -0.05/stack)
  hasteDelta?: number;   // Additive delta to $tha (verified: Drums +0.10, Dissonance -0.15, Searing Heat -0.05/stack)
  isBuffOrHot?: boolean;
  isDebuff?: boolean;
  isDot?: boolean;
}

const STATIC_AURA_CATALOG: Record<string, AuraMeta> = {
  "on guard": { inDmgDelta: -0.50, isBuffOrHot: true },
  "prepared strike": { isBuffOrHot: true },
  "inhibition": { outDmgDelta: -0.30, isDebuff: true },
  "off balance": { cat: "stun", isDebuff: true },
  "imbalance": { cat: "stun", isDebuff: true },
  "shadowblade": { hitDelta: -1.0, isDebuff: true },
  "shadowburn": { cat: "stun", isDebuff: true },
  "thin air": { isBuffOrHot: true },
  "safeguard": { isBuffOrHot: true },
  "crushed": { outDmgDelta: -0.15, inDmgDelta: 0.10, isDebuff: true },
  "focus": { isDebuff: true },
  "searing heat": { hitDelta: -0.05, hasteDelta: -0.05, isDebuff: true },
  "cursed blood": { inDmgDelta: 0.12, isDebuff: true },
  "drums of war": { outDmgDelta: 0.20, hasteDelta: 0.10, isBuffOrHot: true },
  "healing reel": { isBuffOrHot: true },
  "radiance": { isBuffOrHot: true },
  "clear mind": { isBuffOrHot: true },
  "crescendo": { isDot: true, isDebuff: true },
  "dissonance": { outDmgDelta: -0.15, hasteDelta: -0.15, isDebuff: true },
};

export class EntityTracker {
  private entities = new Map<string, TrackedEntity>();
  private entIdToName = new Map<number, string>();
  private lastTeamProbeTs = new Map<string, number>();
  private lastClassProbeTs = new Map<string, number>();
  private lastSelfStuProbeTs = 0;
  private myUsername: string = "";
  private myPvpTeam: number = -1; // -1: Unknown, 0: Blue, 1: Red
  // Server-authoritative conservative SP tracking (anti sprint-desync)
  private serverSp: number = 100;
  private lastServerSpTs: number = Date.now();
  private lastLocalSprintTs: number = 0;
  // Server-authoritative PvP in-combat tracking (bot.player.inCombat is always false in AQW PvP!)
  private lastCombatTs: number = 0;
  // Server-confirmed skill cast timestamps from outgoing `%gar%` packets (eliminates Fake Cooldown Lockout!)
  private confirmedSkillTs: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0 };
  private confirmedGcdTs: number = 0;
  private selfLocalStats: CanonicalStats = {
    inDmgMult: 1.0,
    outDmgMult: 1.0,
    manaCostMult: 1.0,
    critRate: 0.20,
    dodgeRate: 0.20,
    hitRate: 0.10,
    haste: 0.10,
  };
  private selfBaseInDmgMult: number = 1.0;
  private selfBaseOutDmgMult: number = 1.0;
  private selfBaseDodgeRate: number = 0.2253;
  private selfBaseHitRate: number = 0.1035;
  private selfBaseHaste: number = 0.1327;
  private hasSelfStuStats: boolean = false;
  // v5 Non-OP Round Lifecycle & Safezone Reset Lock (1:1 with sim/bludrut_team_env.py)
  private selfCanEnterSz: boolean = false;
  private roundActive: boolean = true;
  // v6 Pile-Up Focus Pressure ring buffer (1:1 with sim/bludrut_team_env.py obs[50:52])
  private selfIncomingHits: Array<{ ts: number; caster: string; dmg: number }> = [];

  constructor() {
    this.initListeners();
  }

  // ==========================================
  // DISPATCHER & LISTENER SETUP
  // ==========================================

  private initListeners(): void {
    bot.events.on("extensionPacket", (pkt: any) => {
      try {
        if (typeof pkt === "string") {
          this.dispatchRawPacket(pkt);
          return;
        }

        const params = pkt?.params;
        if (params?.type === "str" && typeof params?.dataObj === "string") {
          this.dispatchRawPacket(params.dataObj);
          return;
        }

        const dataObj = params?.dataObj ?? pkt;
        if (!dataObj || typeof dataObj !== "object") return;

        // JANGAN panggil bot.map.playerNames / getPlayer di dalam extensionPacket (memicu IPC storm saat 4-player combat!).
        // Identity & entIdToName sudah disinkronkan di tick() (10Hz), moveToArea, initUserData(s), dan uotls.
        if (!this.myUsername && bot.player?.loggedIn) {
          this.myUsername = bot.player.username.toLowerCase();
        }

        const cmd = dataObj.cmd as string | undefined;
        if (!cmd) return;

        switch (cmd) {
          case "moveToArea":
            this.handleMoveToArea(dataObj);
            break;
          case "initUserData":
            this.handleInitUserData(dataObj);
            break;
          case "initUserDatas":
            this.handleInitUserDatas(dataObj);
            break;
          case "stu":
            this.handleStu(dataObj);
            break;
          case "ct":
            this.handleCt(dataObj);
            break;
          case "uotls":
            this.handleUotlsObj(dataObj);
            break;
        }
      } catch (_) {}
    });

    // Zero-IPC outgoing %gar% confirmation listener: only mark skill/GCD on cooldown when client actually transmits %gar%!
    bot.events.on("packetSent", (rawPacket: string) => {
      try {
        if (typeof rawPacket !== "string" || !rawPacket.includes("%gar%")) return;
        const now = Date.now();
        if (rawPacket.includes("%a1>") || rawPacket.includes(",a1>")) {
          this.confirmedSkillTs[1] = now;
          this.confirmedGcdTs = now;
        } else if (rawPacket.includes("%a2>") || rawPacket.includes(",a2>")) {
          this.confirmedSkillTs[2] = now;
          this.confirmedGcdTs = now;
        } else if (rawPacket.includes("%a3>") || rawPacket.includes(",a3>")) {
          this.confirmedSkillTs[3] = now;
          this.confirmedGcdTs = now;
        } else if (rawPacket.includes("%a4>") || rawPacket.includes(",a4>")) {
          this.confirmedSkillTs[4] = now;
          this.confirmedGcdTs = now;
        } else if (rawPacket.includes("%aa>") || rawPacket.includes(",aa>")) {
          this.confirmedSkillTs[0] = now;
        }
      } catch (_) {}
    });
  }

  private dispatchRawPacket(raw: string): void {
    if (raw.startsWith("%xt%exitArea%")) {
      this.handleExitAreaRaw(raw);
    } else if (raw.includes("%uotls%")) {
      this.parseRawUotls(raw);
    }
  }

  private syncPlayerIdentity(): void {
    if (!this.myUsername && bot.player?.loggedIn) {
      this.myUsername = bot.player.username.toLowerCase();
    }

    if (bot.map?.playerNames) {
      for (const name of bot.map.playerNames) {
        const p: PlayerInfo | null = bot.map.getPlayer(name);
        if (p?.entId) {
          this.entIdToName.set(p.entId, name.toLowerCase());
        }
      }
    }
  }

  // ==========================================
  // COMMAND HANDLERS
  // ==========================================

  private handleExitAreaRaw(raw: string): void {
    const parts = raw.split("%");
    const entId = Number(parts[4]);
    const uName = parts[5]?.toLowerCase();

    if (uName) this.entities.delete(uName);
    if (!isNaN(entId)) this.entIdToName.delete(entId);
  }

  private handleMoveToArea(dataObj: any): void {
    this.entities.clear();
    this.entIdToName.clear();
    this.lastTeamProbeTs.clear();
    this.lastClassProbeTs.clear();
    this.serverSp = 100;
    this.lastServerSpTs = Date.now();
    this.lastLocalSprintTs = 0;
    this.lastCombatTs = 0;
    this.selfCanEnterSz = false;
    this.roundActive = true;
    this.selfIncomingHits = [];

    if (typeof dataObj.pvpTeam === "number") {
      this.myPvpTeam = dataObj.pvpTeam;
      const selfEnt = this.getOrCreateEntity(this.myUsername || bot.player.username.toLowerCase());
      this.setEntityPvpTeam(selfEnt, this.myPvpTeam);
    }

    if (Array.isArray(dataObj.uoBranch)) {
      for (const uo of dataObj.uoBranch) {
        const uName = (uo.uoName || uo.strUsername || "").toLowerCase();
        if (!uName) continue;

        const ent = this.getOrCreateEntity(uName);
        ent.lastSeenTs = Date.now();

        if (uo.entID) {
          ent.entId = uo.entID;
          this.entIdToName.set(uo.entID, uName);
        }
        if (typeof uo.pvpTeam === "number") {
          this.setEntityPvpTeam(ent, uo.pvpTeam);
        }
        if (uo.strFrame) ent.cell = uo.strFrame;
        if (uo.strClassName) {
          ent.className = String(uo.strClassName);
          ent.roleCategory = this.resolveRoleCategory(ent.className);
          this.recalculateAuras(ent);
        }
        if (typeof uo.intHPMax === "number" && uo.intHPMax > 0) ent.maxHp = uo.intHPMax;
        if (typeof uo.intHP === "number") {
          ent.currentHp = uo.intHP;
          ent.hp_norm = ent.maxHp > 0 ? Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp)) : 0.0;
          ent.alive = ent.currentHp > 0;
        }
        if (typeof uo.intMP === "number") {
          ent.mp_norm = Math.min(1.0, Math.max(0.0, uo.intMP / 100.0));
        }
        if (typeof uo.intState === "number") {
          ent.alive = uo.intState !== 0;
        }
      }
    }

    this.refreshAllies();
  }

  private handleInitUserData(dataObj: any): void {
    const data = dataObj.data;
    if (!data) return;

    const uName = (data.strUsername || "").toLowerCase();
    if (!uName) return;

    const ent = this.getOrCreateEntity(uName);
    if (dataObj.uid) {
      ent.entId = Number(dataObj.uid);
      this.entIdToName.set(ent.entId, uName);
    }
    if (data.strClassName) {
      ent.className = String(data.strClassName);
      ent.roleCategory = this.resolveRoleCategory(ent.className);
      this.recalculateAuras(ent);
    }
  }

  private handleInitUserDatas(dataObj: any): void {
    const arr = Array.isArray(dataObj.a) ? dataObj.a : [];
    for (const entry of arr) {
      if (!entry?.data) continue;
      const uName = (entry.data.strUsername || "").toLowerCase();
      if (!uName) continue;

      const ent = this.getOrCreateEntity(uName);
      if (entry.uid) {
        ent.entId = Number(entry.uid);
        this.entIdToName.set(ent.entId, uName);
      }
      if (entry.data.strClassName) {
        ent.className = String(entry.data.strClassName);
        ent.roleCategory = this.resolveRoleCategory(ent.className);
        this.recalculateAuras(ent);
      }
    }
  }

  private handleStu(dataObj: any): void {
    if (!dataObj.sta) return;
    const s = dataObj.sta;
    this.hasSelfStuStats = true;
    const isFullSnapshot = typeof dataObj.wDPS === "number" || typeof s["$ap"] === "number";
    if (typeof s["$cai"] === "number") {
      this.selfLocalStats.inDmgMult = s["$cai"];
      if (isFullSnapshot) this.selfBaseInDmgMult = s["$cai"];
    }
    if (
      typeof s["$cao"] === "number" ||
      typeof s["$cpo"] === "number" ||
      typeof s["$cmo"] === "number"
    ) {
      let outMult = this.selfLocalStats.outDmgMult;
      if (isFullSnapshot) outMult = 1.0;
      if (typeof s["$cao"] === "number") outMult = s["$cao"];
      if (typeof s["$cpo"] === "number") outMult = Math.max(outMult, s["$cpo"]);
      if (typeof s["$cmo"] === "number") outMult = Math.max(outMult, s["$cmo"]);
      this.selfLocalStats.outDmgMult = outMult;
      if (isFullSnapshot) this.selfBaseOutDmgMult = outMult;
    }
    if (typeof s["$cmc"] === "number") this.selfLocalStats.manaCostMult = s["$cmc"];
    if (typeof s["$tcr"] === "number") this.selfLocalStats.critRate = s["$tcr"];
    if (typeof s["$tdo"] === "number") {
      this.selfLocalStats.dodgeRate = s["$tdo"];
      if (isFullSnapshot) this.selfBaseDodgeRate = s["$tdo"];
    }
    if (typeof s["$thi"] === "number") {
      this.selfLocalStats.hitRate = s["$thi"];
      if (isFullSnapshot) this.selfBaseHitRate = s["$thi"];
    }
    if (typeof s["$tha"] === "number") {
      this.selfLocalStats.haste = s["$tha"];
      if (isFullSnapshot) this.selfBaseHaste = s["$tha"];
    }

    const selfEnt = this.entities.get(this.myUsername);
    if (selfEnt) {
      selfEnt.stats.inDmgMult = this.selfLocalStats.inDmgMult;
      selfEnt.stats.outDmgMult = this.selfLocalStats.outDmgMult;
      selfEnt.stats.manaCostMult = this.selfLocalStats.manaCostMult;
      selfEnt.stats.critRate = this.selfLocalStats.critRate;
      selfEnt.stats.dodgeRate = this.selfLocalStats.dodgeRate;
      selfEnt.stats.hitRate = this.selfLocalStats.hitRate;
      selfEnt.stats.haste = this.selfLocalStats.haste;
    }
  }

  private handleCt(dataObj: any): void {
    let anyPvpDmg = false;
    // 1. Health/Resource updates & Deteksi Kematian Universal
    if (dataObj.p && typeof dataObj.p === "object") {
      for (const [uName, vObj] of Object.entries<any>(dataObj.p)) {
        if (this.isMonsterIdentifier(uName)) continue;

        const uLower = uName.toLowerCase();
        const ent = this.getOrCreateEntity(uLower);
        ent.lastSeenTs = Date.now();
        const wasAlive = ent.alive;
        let nextAlive = ent.alive;

        if (typeof vObj.intHPMax === "number" && vObj.intHPMax > 0) {
          ent.maxHp = vObj.intHPMax;
        }
        if (typeof vObj.intHP === "number") {
          const prevHp = ent.currentHp;
          ent.currentHp = Math.max(0, vObj.intHP);
          ent.hp_norm = ent.maxHp > 0 ? Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp)) : 0.0;
          nextAlive = ent.currentHp > 0;
          if (ent.currentHp < prevHp) {
            anyPvpDmg = true;
            if (uLower === this.myUsername) {
              this.lastCombatTs = Date.now();
            }
            // Classic Ninja Thin Air: +5% dodge per incoming hit (cap 6 stacks = +30%)
            if (ent.activeAuras.has("thin air") && ent.thinAirStacks < 6) {
              ent.thinAirStacks += 1;
              this.recalculateAuras(ent);
            }
          }
        }
        if (typeof vObj.intState === "number") {
          nextAlive = vObj.intState !== 0;
        }
        this.applyAliveTransition(ent, wasAlive, nextAlive);
        if (!ent.alive) {
          ent.currentHp = 0;
          ent.shieldHp = 0;
          ent.hp_norm = 0.0;
          ent.hardCcRem = 0.0;
          ent.isStunned = false;
          ent.tauntSourceName = "";
          ent.thinAirStacks = 0;
          ent.searingHeatStacks = 0;
          ent.activeAuras.clear();
          this.recalculateAuras(ent);
        }
        if (typeof vObj.intSG === "number") {
          ent.shieldHp = Math.max(0, vObj.intSG);
        }
        if (typeof vObj.intMP === "number") {
          ent.mp_norm = Math.min(1.0, Math.max(0.0, vObj.intMP / 100.0));
        }
        if (typeof vObj.intSP === "number") {
          const spVal = Math.min(100, Math.max(0, vObj.intSP));
          ent.sp_norm = spVal / 100.0;
          if (uLower === this.myUsername) {
            this.serverSp = spVal;
            this.lastServerSpTs = Date.now();
          }
        }
      }
    }

    // 2. Action reset via SARSA + deteksi PvP combat state (deal/take hit)
    const sarsa = Array.isArray(dataObj.sarsa) ? dataObj.sarsa : [];
    for (const s of sarsa) {
      const caster = this.resolveTargetName(String(s.cInf ?? ""));
      if (caster) {
        const ent = this.getOrCreateEntity(caster);
        ent.timeSinceLastAction = 0.0;
        ent.lastSeenTs = Date.now();
      }
      const hits = Array.isArray(s.a) ? s.a : [];
      for (const h of hits) {
        const tgt = this.resolveTargetName(String(h?.tInf ?? ""));
        if (caster && tgt && caster !== tgt) {
          anyPvpDmg = true;
          if (this.myUsername && (caster === this.myUsername || tgt === this.myUsername)) {
            this.lastCombatTs = Date.now();
          }
          if (this.myUsername && tgt === this.myUsername) {
            const hpDmg = typeof h?.hp === "number" ? h.hp : 0;
            const casterEnt = this.entities.get(caster);
            const isEnemyPlayer =
              !casterEnt ||
              casterEnt.pvpTeam === -1 ||
              this.myPvpTeam === -1 ||
              casterEnt.pvpTeam !== this.myPvpTeam;
            if (hpDmg > 0 && isEnemyPlayer) {
              this.selfIncomingHits.push({ ts: Date.now(), caster, dmg: hpDmg });
            }
          }
        }
      }
    }

    // New round starts when all players are alive again and combat resumes (1:1 with sim/bludrut_team_env.py)
    if (anyPvpDmg && !this.roundActive) {
      const trackedPlayers = Array.from(this.entities.values()).filter((e) => e.pvpTeam !== -1);
      if (trackedPlayers.length > 0 && trackedPlayers.every((e) => e.alive)) {
        this.roundActive = true;
        const selfEnt = this.entities.get(this.myUsername);
        const selfCell = (selfEnt?.cell || "").toLowerCase();
        if (selfCell !== "enter0" && selfCell !== "enter1") {
          this.selfCanEnterSz = false;
        }
      }
    }

    // 3. Action reset via ANIMS
    const anims = Array.isArray(dataObj.anims) ? dataObj.anims : [];
    for (const an of anims) {
      const caster = this.resolveTargetName(String(an.cInf ?? ""));
      if (caster) {
        const ent = this.getOrCreateEntity(caster);
        ent.timeSinceLastAction = 0.0;
        ent.lastSeenTs = Date.now();
      }
    }

    // 4. Aura management
    const auras = Array.isArray(dataObj.a) ? dataObj.a : [];
    for (const aEntry of auras) {
      const isRemove = aEntry.cmd === "aura-";
      const target = this.resolveTargetName(String(aEntry.tInf ?? ""));
      if (!target) continue;

      const ent = this.getOrCreateEntity(target);
      ent.lastSeenTs = Date.now();

      const auraList = Array.isArray(aEntry.auras) 
        ? aEntry.auras 
        : (aEntry.aura ? [aEntry.aura] : []);

      for (const a of auraList) {
        const nam = String(a.nam ?? "").toLowerCase();
        if (isRemove) {
          ent.activeAuras.delete(nam);
          if (nam === "thin air") ent.thinAirStacks = 0;
          if (nam === "searing heat") ent.searingHeatStacks = 0;
        } else {
          const meta = STATIC_AURA_CATALOG[nam];
          const cat = String(a.cat ?? meta?.cat ?? "").toLowerCase();
          const dur = typeof a.dur === "number" ? a.dur : 4.0;
          const outDelta: number | undefined = meta?.outDmgDelta;
          if (nam === "safeguard" && typeof a.val === "number") {
            ent.shieldHp = Math.max(ent.shieldHp, a.val);
          } else if (nam === "thin air" && !ent.activeAuras.has("thin air")) {
            ent.thinAirStacks = 1;
          } else if (nam === "searing heat") {
            ent.searingHeatStacks = ent.activeAuras.has("searing heat")
              ? Math.min(4, ent.searingHeatStacks + 1)
              : 1;
          }
          const inDelta = meta?.inDmgDelta;
          const hitDelta = meta?.hitDelta;
          const hasteDelta = meta?.hasteDelta;
          const srcName = this.resolveTargetName(String(aEntry.cInf ?? "")) ?? undefined;

          ent.activeAuras.set(nam, {
            name: nam,
            cat,
            durationRem: dur,
            outDmgDelta: outDelta,
            inDmgDelta: inDelta,
            hitDelta,
            hasteDelta,
            sourceName: srcName,
            isBuffOrHot: meta?.isBuffOrHot,
            isDebuff: meta?.isDebuff,
            isDot: meta?.isDot,
          });
        }
      }
      this.recalculateAuras(ent);
    }
  }

  private handleUotlsObj(dataObj: any): void {
    if (!dataObj.o) return;
    const uName = (dataObj.unm || dataObj.o.uoName || dataObj.o.strUsername || "").toLowerCase();
    if (!uName || this.isMonsterIdentifier(uName)) return;

    const ent = this.getOrCreateEntity(uName);
    ent.lastSeenTs = Date.now();
    const o = dataObj.o;

    if (o.entID) {
      ent.entId = o.entID;
      this.entIdToName.set(o.entID, uName);
    }

    if (typeof o.pvpTeam === "number") {
      this.setEntityPvpTeam(ent, o.pvpTeam);
      if (uName === this.myUsername && this.myPvpTeam !== o.pvpTeam) {
        this.myPvpTeam = o.pvpTeam;
        this.refreshAllies();
      }
    }

    if (o.strFrame) ent.cell = o.strFrame;
    if (o.strClassName) {
      ent.className = String(o.strClassName);
      ent.roleCategory = this.resolveRoleCategory(ent.className);
    }
    const wasAlive = ent.alive;
    let nextAlive = ent.alive;
    if (typeof o.intHPMax === "number" && o.intHPMax > 0) ent.maxHp = o.intHPMax;
    if (typeof o.intHP === "number") {
      ent.currentHp = Math.max(0, o.intHP);
      ent.hp_norm = ent.maxHp > 0 ? Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp)) : 0.0;
      nextAlive = ent.currentHp > 0;
    }
    if (typeof o.intMP === "number") {
      ent.mp_norm = Math.min(1.0, Math.max(0.0, o.intMP / 100.0));
    }
    if (typeof o.intSP === "number") {
      const spVal = Math.min(100, Math.max(0, o.intSP));
      ent.sp_norm = spVal / 100.0;
      if (uName === this.myUsername) {
        this.serverSp = spVal;
        this.lastServerSpTs = Date.now();
      }
    }
    if (typeof o.intState === "number") nextAlive = o.intState !== 0;
    this.applyAliveTransition(ent, wasAlive, nextAlive);
    if (o.strClassName) this.recalculateAuras(ent);
  }

  private parseRawUotls(raw: string): void {
    const parts = raw.split("%");
    if (parts.length < 6) return;

    const uName = parts[4]?.toLowerCase();
    const payload = parts[5];
    if (!uName || !payload || this.isMonsterIdentifier(uName)) return;

    const ent = this.getOrCreateEntity(uName);
    ent.lastSeenTs = Date.now();
    const wasAlive = ent.alive;
    let nextAlive = ent.alive;

    const kvPairs = payload.split(",");
    for (const pair of kvPairs) {
      const [k, v] = pair.split(":");
      if (!k || v === undefined) continue;

      if (k === "strFrame") ent.cell = v;
      if (k === "strPad" && v === "Spawn" && !ent.alive) {
        nextAlive = true;
        ent.currentHp = ent.maxHp;
        ent.hp_norm = 1.0;
      }
      if (k === "px") ent.x = Number(v) || ent.x;
      if (k === "py") ent.y = Number(v) || ent.y;
      if (k === "intHP") {
        ent.currentHp = Number(v);
        ent.hp_norm = ent.maxHp > 0 ? Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp)) : 0.0;
        nextAlive = ent.currentHp > 0;
      }
      if (k === "intSP") {
        const spVal = Math.min(100, Math.max(0, Number(v)));
        ent.sp_norm = spVal / 100.0;
        if (uName === this.myUsername) {
          this.serverSp = spVal;
          this.lastServerSpTs = Date.now();
        }
      }
    }
    this.applyAliveTransition(ent, wasAlive, nextAlive);
  }

  // ==========================================
  // HELPERS & STATE COMPUTATIONS
  // ==========================================

  private isMonsterIdentifier(id: string): boolean {
    const lower = id.toLowerCase();
    return lower.startsWith("m:") || lower.startsWith("mon:") || lower.includes("captain") || lower.includes("brawler");
  }

  private resolveTargetName(tInf: string): string | null {
    if (!tInf || this.isMonsterIdentifier(tInf)) return null;

    if (tInf.startsWith("p:")) {
      const entId = Number(tInf.slice(2));
      return this.entIdToName.get(entId) ?? null;
    }
    return tInf.toLowerCase();
  }

  private resolveRoleCategory(className: string): number {
    const c = className.toLowerCase();
    if (c.includes("healer") || c.includes("cleric") || c.includes("paladin")) return 1;
    if (c.includes("bard") || c.includes("lord of order") || c.includes("support")) return 2;
    return 0; // Default DPS / Warrior
  }

  private setEntityPvpTeam(ent: TrackedEntity, pvpTeam: number): void {
    ent.pvpTeam = pvpTeam;
    if (pvpTeam === 0) ent.team = "blue";
    else if (pvpTeam === 1) ent.team = "red";
    else ent.team = "unknown";

    if (this.myPvpTeam !== -1 && ent.pvpTeam !== -1) {
      ent.isAlly = ent.pvpTeam === this.myPvpTeam;
    }
  }

  private refreshAllies(): void {
    if (this.myPvpTeam === -1) return;
    for (const ent of this.entities.values()) {
      if (ent.pvpTeam !== -1) {
        ent.isAlly = ent.pvpTeam === this.myPvpTeam;
      }
    }
  }

  private getClassBaseMults(className: string): {
    baseIn: number;
    baseOut: number;
    baseDodge: number;
    baseHit: number;
    baseHaste: number;
  } {
    const c = (className || "").toLowerCase();
    if (c.includes("warrior")) return { baseIn: 0.9, baseOut: 1.1, baseDodge: 0.2253, baseHit: 0.1035, baseHaste: 0.1327 };
    if (c.includes("dragonlord")) return { baseIn: 0.9, baseOut: 1.15, baseDodge: 0.2447, baseHit: 0.1266, baseHaste: 0.2375 };
    if (c.includes("healer")) return { baseIn: 0.9, baseOut: 1.0, baseDodge: 0.1754, baseHit: 0.10, baseHaste: 0.3718 };
    if (c.includes("bard")) return { baseIn: 1.0, baseOut: 1.0, baseDodge: 0.205, baseHit: 0.0947, baseHaste: 0.3709 };
    if (c.includes("ninja")) return { baseIn: 1.0, baseOut: 1.0, baseDodge: 0.4136, baseHit: 0.1983, baseHaste: 0.2188 };
    if (c.includes("defender")) return { baseIn: 1.0, baseOut: 1.0, baseDodge: 0.2251, baseHit: 0.1034, baseHaste: 0.1326 };
    return { baseIn: 1.0, baseOut: 1.0, baseDodge: 0.2253, baseHit: 0.1035, baseHaste: 0.1327 };
  }

  private applyAliveTransition(ent: TrackedEntity, wasAlive: boolean, nextAlive: boolean): void {
    ent.alive = nextAlive;
    if (wasAlive && !nextAlive) {
      ent.respawnTimer = 10.0;
      ent.thinAirStacks = 0;
      ent.searingHeatStacks = 0;
      this.roundActive = false;
      if (this.myUsername && ent.username === this.myUsername) {
        this.selfCanEnterSz = false;
        this.selfIncomingHits = [];
      } else {
        const selfEnt = this.entities.get(this.myUsername);
        if (!selfEnt || selfEnt.alive) {
          this.selfCanEnterSz = true;
        }
      }
    } else if (!wasAlive && nextAlive) {
      ent.respawnTimer = 0.0;
    }
  }

  private recalculateAuras(ent: TrackedEntity): void {
    const isSelf = ent.username === this.myUsername;
    const clsBase = this.getClassBaseMults(ent.className);
    const baseIn = isSelf && this.hasSelfStuStats ? this.selfBaseInDmgMult : clsBase.baseIn;
    const baseOut = isSelf && this.hasSelfStuStats ? this.selfBaseOutDmgMult : clsBase.baseOut;
    const baseDodge = isSelf && this.hasSelfStuStats ? this.selfBaseDodgeRate : clsBase.baseDodge;
    const baseHit = isSelf && this.hasSelfStuStats ? this.selfBaseHitRate : clsBase.baseHit;
    const baseHaste = isSelf && this.hasSelfStuStats ? this.selfBaseHaste : clsBase.baseHaste;

    if (!ent.activeAuras.has("safeguard")) {
      ent.shieldHp = 0;
    }
    if (!ent.activeAuras.has("thin air")) {
      ent.thinAirStacks = 0;
    } else if (ent.thinAirStacks <= 0) {
      ent.thinAirStacks = 1;
    }
    if (!ent.activeAuras.has("searing heat")) {
      ent.searingHeatStacks = 0;
    } else if (ent.searingHeatStacks <= 0) {
      ent.searingHeatStacks = 1;
    }

    let sumInDelta = 0.0;
    let sumOutDelta = 0.0;
    let sumHitDelta = 0.0;
    let sumHasteDelta = 0.0;
    let isStunned = false;
    let maxCc = 0.0;

    for (const aura of ent.activeAuras.values()) {
      const stackMult = aura.name === "searing heat" ? Math.max(1, ent.searingHeatStacks) : 1;
      if (aura.cat === "stun") {
        isStunned = true;
        maxCc = Math.max(maxCc, aura.durationRem);
      }
      if (aura.outDmgDelta !== undefined) sumOutDelta += aura.outDmgDelta * stackMult;
      if (aura.inDmgDelta !== undefined) sumInDelta += aura.inDmgDelta * stackMult;
      if (aura.hitDelta !== undefined) sumHitDelta += aura.hitDelta * stackMult;
      if (aura.hasteDelta !== undefined) sumHasteDelta += aura.hasteDelta * stackMult;
    }

    // Additive stacking verified against server `stu` packets (e.g. Warrior 0.9 + On Guard -0.50 = 0.40)
    ent.stats.outDmgMult = Math.max(0.1, baseOut + sumOutDelta);
    ent.stats.inDmgMult = Math.max(0.1, baseIn + sumInDelta);
    ent.stats.dodgeRate = Math.min(0.86, Math.max(0.0, baseDodge + 0.05 * ent.thinAirStacks));
    ent.stats.hitRate = baseHit + sumHitDelta;
    ent.stats.haste = Math.min(0.50, Math.max(0.0, baseHaste + sumHasteDelta + 0.05 * ent.thinAirStacks));
    if (isSelf) {
      this.selfLocalStats.inDmgMult = ent.stats.inDmgMult;
      this.selfLocalStats.outDmgMult = ent.stats.outDmgMult;
      this.selfLocalStats.dodgeRate = ent.stats.dodgeRate;
      this.selfLocalStats.hitRate = ent.stats.hitRate;
      this.selfLocalStats.haste = ent.stats.haste;
    }
    ent.isStunned = isStunned;
    ent.hardCcRem = maxCc;
    ent.tauntSourceName = "";
  }

  private getOrCreateEntity(uName: string): TrackedEntity {
    let ent = this.entities.get(uName);
    if (!ent) {
      ent = {
        username: uName,
        entId: 0,
        team: "unknown",
        pvpTeam: -1,
        isAlly: false,
        cell: "",
        x: 0,
        y: 0,
        vx: 0,
        vy: 0,
        prevX: 0,
        prevY: 0,
        prevCell: "",
        currentHp: 8455,
        maxHp: 8455,
        shieldHp: 0,
        hp_norm: 1.0,
        mp_norm: 1.0,
        sp_norm: 1.0,
        alive: true,
        stats: {
          inDmgMult: 1.0,
          outDmgMult: 1.0,
          manaCostMult: 1.0,
          critRate: 0.20,
          dodgeRate: 0.20,
          hitRate: 0.10,
          haste: 0.10,
        },
        activeAuras: new Map(),
        hardCcRem: 0.0,
        isStunned: false,
        tauntSourceName: "",
        className: "",
        roleCategory: 0,
        thinAirStacks: 0,
        searingHeatStacks: 0,
        respawnTimer: 0.0,
        timeSinceLastAction: 0.0,
        lastSeenTs: Date.now(),
      };
      this.entities.set(uName, ent);
    }
    return ent;
  }

  // ==========================================
  // PUBLIC INTERFACE (CYCLE & QUERIES)
  // ==========================================

  public tick(dtSec: number = 0.10): void {
    if (!this.myUsername && bot.player?.loggedIn) {
      this.myUsername = bot.player.username.toLowerCase();
    }

    if (this.myPvpTeam === -1 && bot.player?.loggedIn) {
      const flashTeam =
        bot.flash?.get<number>("world.myAvatar.objData.pvpTeam") ??
        bot.flash?.get<number>("world.myAvatar.pvpTeam");
      if (typeof flashTeam === "number" && (flashTeam === 0 || flashTeam === 1)) {
        this.myPvpTeam = flashTeam;
      } else {
        const c = (bot.player.cell || "").toLowerCase();
        if (c.includes("0")) this.myPvpTeam = 0;
        else if (c.includes("1")) this.myPvpTeam = 1;
      }
      if (this.myPvpTeam !== -1) {
        const selfEnt = this.getOrCreateEntity(this.myUsername);
        this.setEntityPvpTeam(selfEnt, this.myPvpTeam);
        this.refreshAllies();
      }
    }

    if (bot.map?.playerNames) {
      const otherPlayerCount = bot.map.playerNames.filter(
        (n) => n && n.toLowerCase() !== this.myUsername
      ).length;
      const nowTick = Date.now();
      for (const rawName of bot.map.playerNames) {
        const uName = rawName.toLowerCase();
        if (!uName || uName === this.myUsername) continue;
        const p: PlayerInfo | null = bot.map.getPlayer(rawName);
        if (!p) continue;

        const ent = this.getOrCreateEntity(uName);
        if (p.entId) {
          ent.entId = p.entId;
          this.entIdToName.set(p.entId, uName);
        }
        if (p.cell) ent.cell = p.cell;
        // Prioritaskan posisi live terinterpolasi dari Flash MovieClip (world.avatars[entId].pMC.x/y)
        // agar tidak mengejar titik klik (tx/ty) yang langsung teleport 800px saat lawan klik jauh!
        let gotLivePos = false;
        if (ent.entId > 0 && ent.cell.toLowerCase() === (bot.player.cell || "").toLowerCase()) {
          try {
            const fx = bot.flash?.get<number>(`world.avatars.${ent.entId}.pMC.x`);
            const fy = bot.flash?.get<number>(`world.avatars.${ent.entId}.pMC.y`);
            if (typeof fx === "number" && typeof fy === "number" && !Number.isNaN(fx) && !Number.isNaN(fy) && (fx !== 0 || fy !== 0)) {
              ent.x = fx;
              ent.y = fy;
              gotLivePos = true;
            }
          } catch (_) {}
        }
        if (!gotLivePos) {
          if (typeof p.x === "number" && (p.x !== 0 || ent.x === 0)) ent.x = p.x;
          if (typeof p.y === "number" && (p.y !== 0 || ent.y === 0)) ent.y = p.y;
        }
        if (typeof p.maxHp === "number" && p.maxHp > 0) ent.maxHp = p.maxHp;
        if (typeof p.hp === "number") {
          ent.currentHp = Math.max(0, p.hp);
          ent.hp_norm = ent.maxHp > 0 ? Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp)) : 0.0;
        }
        if (typeof p.mp === "number") {
          ent.mp_norm = Math.min(1.0, Math.max(0.0, p.mp / 100.0));
        }
        if (typeof p.state === "number") {
          const wasOtherAlive = ent.alive;
          const nextOtherAlive = p.state !== 0 && ent.currentHp > 0;
          this.applyAliveTransition(ent, wasOtherAlive, nextOtherAlive);
        }
        if (ent.pvpTeam === -1) {
          const lastProbe = this.lastTeamProbeTs.get(uName) ?? 0;
          if (nowTick - lastProbe >= 2000) {
            this.lastTeamProbeTs.set(uName, nowTick);
            if (!ent.entId) {
              const uoId = bot.flash?.get<number>(`world.uoTree.${uName}.entID`);
              if (typeof uoId === "number" && uoId > 0) {
                ent.entId = uoId;
                this.entIdToName.set(uoId, uName);
              }
            }
            const uoTeam =
              bot.flash?.get<number>(`world.uoTree.${uName}.pvpTeam`) ??
              (ent.entId > 0 ? bot.flash?.get<number>(`world.avatars.${ent.entId}.objData.pvpTeam`) : undefined);
            if (typeof uoTeam === "number" && (uoTeam === 0 || uoTeam === 1)) {
              this.setEntityPvpTeam(ent, uoTeam);
            } else {
              const ec = (ent.cell || "").toLowerCase();
              if (ec === "enter0") {
                this.setEntityPvpTeam(ent, 0);
              } else if (ec === "enter1") {
                this.setEntityPvpTeam(ent, 1);
              } else if (otherPlayerCount === 1 && this.myPvpTeam !== -1) {
                // Mode 1v1 (hanya 1 pemain lain di map): pasti tim lawan
                this.setEntityPvpTeam(ent, 1 - this.myPvpTeam);
              }
            }
          }
        }
        // Probe className lawan/rekan dari Flash bila start di tengah map (paket initUserDatas sudah lewat!)
        const lastClsProbe = this.lastClassProbeTs.get(uName) ?? 0;
        const clsProbeInterval = ent.className ? 10000 : 1500;
        if (nowTick - lastClsProbe >= clsProbeInterval) {
          this.lastClassProbeTs.set(uName, nowTick);
          try {
            const flashCls =
              (ent.entId > 0
                ? bot.flash?.get<string>(`world.avatars.${ent.entId}.objData.strClassName`)
                : undefined) ??
              bot.flash?.get<string>(`world.uoTree.${uName}.strClassName`);
            if (typeof flashCls === "string" && flashCls.trim().length > 0 && flashCls !== ent.className) {
              ent.className = flashCls.trim();
              ent.roleCategory = this.resolveRoleCategory(ent.className);
              this.recalculateAuras(ent);
            }
          } catch (_) {}
        }
      }
    }

    // Bootstrap self className & base stu stats bila script dimulai saat sudah berada di dalam map
    if (this.myUsername && (!this.hasSelfStuStats || !this.entities.get(this.myUsername)?.className)) {
      const nowSelfProbe = Date.now();
      if (nowSelfProbe - this.lastSelfStuProbeTs >= 2500) {
        this.lastSelfStuProbeTs = nowSelfProbe;
        try {
          const selfEnt = this.getOrCreateEntity(this.myUsername);
          const myCls = bot.flash?.get<string>("world.myAvatar.objData.strClassName");
          if (typeof myCls === "string" && myCls.trim().length > 0) {
            selfEnt.className = myCls.trim();
            selfEnt.roleCategory = this.resolveRoleCategory(selfEnt.className);
          }
          if (!this.hasSelfStuStats) {
            const sta = bot.flash?.get<Record<string, number> | null>("world.myAvatar.dataLeaf.sta");
            if (sta && typeof sta === "object") {
              this.handleStu({ sta, wDPS: 1 });
            }
          }
        } catch (_) {}
      }
    }

    for (const [uName, ent] of this.entities.entries()) {
      if (uName === this.myUsername) {
        if (this.hasSelfStuStats) {
          ent.stats.manaCostMult = this.selfLocalStats.manaCostMult;
          ent.stats.critRate = this.selfLocalStats.critRate;
          ent.stats.dodgeRate = this.selfLocalStats.dodgeRate;
          ent.stats.hitRate = this.selfLocalStats.hitRate;
          ent.stats.haste = this.selfLocalStats.haste;
        }

        const prevSelfCell = (ent.prevCell || "").toLowerCase();
        const curSelfCell = (bot.player.cell || "").toLowerCase();
        // Official Non-OP rule: stepping out of Safezone re-locks Safezone entry!
        if ((prevSelfCell === "enter0" || prevSelfCell === "enter1") && curSelfCell !== "enter0" && curSelfCell !== "enter1") {
          this.selfCanEnterSz = false;
        }
        ent.cell = bot.player.cell;
        ent.x = bot.player.x;
        ent.y = bot.player.y;
        ent.currentHp = bot.player.health;
        ent.maxHp = bot.player.maxHealth > 0 ? bot.player.maxHealth : 8455;
        ent.hp_norm = Math.min(1.0, Math.max(0.0, ent.currentHp / ent.maxHp));
        ent.mp_norm = Math.min(1.0, Math.max(0.0, bot.player.mana / 100.0));

        const inCombat = this.getInCombat();
        const safeSp = this.getSafeSelfSp(inCombat);
        ent.sp_norm = Math.min(1.0, Math.max(0.0, safeSp / 100.0));
        const wasSelfAlive = ent.alive;
        this.applyAliveTransition(ent, wasSelfAlive, Boolean(bot.player.alive));
        if (!ent.alive) {
          this.serverSp = 100;
          this.lastServerSpTs = Date.now();
          this.lastLocalSprintTs = 0;
          this.lastCombatTs = 0;
        }
        ent.isAlly = true;
        ent.lastSeenTs = Date.now();
      }

      if (!ent.alive) {
        ent.respawnTimer = Math.max(0.0, ent.respawnTimer - dtSec);
      } else {
        ent.respawnTimer = 0.0;
      }

      let auraChanged = false;
      for (const [nam, aura] of ent.activeAuras.entries()) {
        aura.durationRem -= dtSec;
        if (aura.durationRem <= 0) {
          ent.activeAuras.delete(nam);
          if (nam === "thin air") ent.thinAirStacks = 0;
          if (nam === "searing heat") ent.searingHeatStacks = 0;
          auraChanged = true;
        }
      }
      if (auraChanged) {
        this.recalculateAuras(ent);
      }

      if (ent.hardCcRem > 0.0) {
        ent.hardCcRem = Math.max(0.0, ent.hardCcRem - dtSec);
        ent.isStunned = ent.hardCcRem > 0.0;
      }

      if (uName !== this.myUsername) {
        ent.timeSinceLastAction += dtSec;
      }

      // EMA entity velocity (vx, vy in px/sec) for reactive v3 pursuit & kiting
      const safeDt = Math.max(0.05, Math.min(0.5, dtSec));
      if (!ent.alive || !ent.cell || ent.prevCell !== ent.cell || (ent.prevX === 0 && ent.prevY === 0)) {
        ent.vx = 0;
        ent.vy = 0;
      } else {
        const instVx = Math.max(-650, Math.min(650, (ent.x - ent.prevX) / safeDt));
        const instVy = Math.max(-650, Math.min(650, (ent.y - ent.prevY) / safeDt));
        ent.vx = 0.5 * ent.vx + 0.5 * instVx;
        ent.vy = 0.5 * ent.vy + 0.5 * instVy;
      }
      ent.prevX = ent.x;
      ent.prevY = ent.y;
      ent.prevCell = ent.cell;
    }

    // New round starts when all tracked players are alive, healthy (>=80% HP), and not resting in SZ (1:1 with sim/bludrut_team_env.py)
    if (!this.roundActive) {
      const trackedPlayers = Array.from(this.entities.values()).filter((e) => e.pvpTeam !== -1);
      const allHealthyReady =
        trackedPlayers.length > 0 &&
        trackedPlayers.every((e) => {
          const c = (e.cell || "").toLowerCase();
          const inOwnSz = (e.pvpTeam === 0 && c === "enter0") || (e.pvpTeam === 1 && c === "enter1");
          const resting = inOwnSz && e.hp_norm < 0.999;
          return e.alive && !resting && e.hp_norm >= 0.80;
        });
      if (allHealthyReady) {
        this.roundActive = true;
        const selfEnt = this.entities.get(this.myUsername);
        const selfCell = (selfEnt?.cell || "").toLowerCase();
        if (selfCell !== "enter0" && selfCell !== "enter1") {
          this.selfCanEnterSz = false;
        }
      }
    }

    // Active round same-cell enemy engagement clears SZ permission (1:1 with sim/bludrut_team_env.py)
    if (this.roundActive && this.selfCanEnterSz) {
      const selfEnt = this.entities.get(this.myUsername);
      if (selfEnt && selfEnt.alive && this.getSameCellOpponent()) {
        this.selfCanEnterSz = false;
      }
    }
  }

  public getCanEnterSz(): boolean {
    return this.selfCanEnterSz;
  }

  public setCanEnterSzForTest(val: boolean): void {
    this.selfCanEnterSz = val;
  }

  public getSelfPileupMetrics(maxHp: number): [number, number] {
    const now = Date.now();
    if (this.selfIncomingHits.length > 0) {
      this.selfIncomingHits = this.selfIncomingHits.filter((h) => now - h.ts <= 2000);
    }
    const distinct = new Set<string>();
    let dmg15 = 0.0;
    for (const h of this.selfIncomingHits) {
      distinct.add(h.caster);
      if (now - h.ts <= 1500) dmg15 += h.dmg;
    }
    const attackersNorm = Math.min(1.0, Math.max(0.0, distinct.size / 2.0));
    const dmgFrac = Math.min(1.0, Math.max(0.0, dmg15 / Math.max(1.0, 0.35 * maxHp)));
    return [attackersNorm, dmgFrac];
  }

  public setSelfIncomingHitsForTest(hits: Array<{ ageSec: number; caster: string; dmg: number }>): void {
    const now = Date.now();
    this.selfIncomingHits = hits.map((h) => ({
      ts: now - h.ageSec * 1000.0,
      caster: h.caster,
      dmg: h.dmg,
    }));
  }

  public getConfirmedSkillTs(skillIndex: number): number {
    return this.confirmedSkillTs[skillIndex] ?? 0;
  }

  public getConfirmedGcdTs(): number {
    return this.confirmedGcdTs;
  }

  public hasAura(ent: TrackedEntity | null | undefined, auraNameLower: string): boolean {
    if (!ent) return false;
    return ent.activeAuras.has(auraNameLower);
  }

  public recordLocalSprintSpend(): void {
    this.serverSp = Math.max(0, this.serverSp - 50);
    this.lastLocalSprintTs = Date.now();
    this.lastServerSpTs = Date.now();
  }

  /**
   * Status PvP in-combat akurat dari paket `ct` server (10 detik setelah deal/take damage),
   * karena `bot.player.inCombat` di Turu selalu `false` pada PvP player-vs-player.
   */
  public getInCombat(): boolean {
    if (this.lastCombatTs > 0 && Date.now() - this.lastCombatTs < 10000) {
      return true;
    }
    return Boolean(bot.player?.inCombat);
  }

  public getTimeSinceCombatSec(): number {
    if (this.getInCombat()) return 0.0;
    if (this.lastCombatTs <= 0) return 12.0;
    return Math.min(12.0, Math.max(0.0, (Date.now() - this.lastCombatTs) / 1000.0));
  }

  /**
   * Mengembalikan estimasi SP konservatif berbasis paket server (`ct`/`uotls`)
   * agar client tidak pernah sprint (speed=24) saat SP di server masih < 50.
   */
  public getSafeSelfSp(inCombat: boolean): number {
    const flashSp = bot.flash?.get<number>("world.myAvatar.dataLeaf.intSP") ?? 100;
    const now = Date.now();
    const refTs = Math.max(this.lastServerSpTs, this.lastLocalSprintTs);
    // Hanya hitung tick regen 2 detik penuh secara konservatif (+4 in-combat, +20 OOC)
    const fullTicks = Math.floor(Math.max(0, now - refTs) / 2000);
    const regenPerTick = inCombat ? 4 : 20;
    const estServerSp = Math.min(100, this.serverSp + fullTicks * regenPerTick);
    return Math.min(flashSp, estServerSp);
  }

  public getSelf(): TrackedEntity {
    return this.getOrCreateEntity(this.myUsername || bot.player.username.toLowerCase());
  }

  public getEnemies(): TrackedEntity[] {
    return Array.from(this.entities.values()).filter(
      (e) => !e.isAlly && e.pvpTeam !== -1 && e.username !== this.myUsername
    );
  }

  public getAllies(): TrackedEntity[] {
    return Array.from(this.entities.values()).filter(
      (e) => e.isAlly && e.username !== this.myUsername
    );
  }

  /**
   * Mendapatkan musuh hidup yang berada di cell/ruangan yang sama saat ini.
   */
  public getSameCellOpponent(): TrackedEntity | null {
    const enemies = this.getEnemies();
    if (enemies.length === 0) return null;
    const myCell = (bot.player.cell || "").toLowerCase();
    return enemies.find((e) => (e.cell || "").toLowerCase() === myCell && e.alive) ?? null;
  }

  /**
   * Mendapatkan target lawan utama di arena (prioritas: musuh hidup di cell yang sama,
   * fallback ke musuh hidup di cell lain, lalu fallback ke musuh yang sedang respawn).
   */
  public getTargetOpponent(): TrackedEntity | null {
    const enemies = this.getEnemies();
    if (enemies.length === 0) return null;
    const myCell = (bot.player.cell || "").toLowerCase();
    return (
      enemies.find((e) => (e.cell || "").toLowerCase() === myCell && e.alive) ??
      enemies.find((e) => e.alive) ??
      enemies[0] ??
      null
    );
  }

  /**
   * Alias untuk kompatibilitas: memprioritaskan musuh satu cell, fallback ke target global.
   */
  public getPrimaryOpponent(): TrackedEntity | null {
    return this.getTargetOpponent();
  }

  public getGlobalTarget(): TrackedEntity | null {
    return this.getTargetOpponent();
  }
}