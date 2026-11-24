/**
 * @file record_class_spec.ts
 * @description Standalone Turu script untuk merekam spesifikasi akurat class Non-OP AQW
 * (skills, cooldown, mana cost, damage mult, target type, dan computedStats) langsung
 * dari memori Flash AVM2 ke ~/.local/share/Turu/army/aqw_class_specs.log (JSONL).
 *
 * Cara pakai:
 *   1. Equip class Non-OP legal (mis. Battle Warrior, Battle Healer, Battle Bard, Classic Ninja)
 *      beserta PvP Amulet (+5000/+5500) & enhancement standar (Full Luck / Fighter / Wiz).
 *   2. Jalankan script ini di Turu — snapshot otomatis tersimpan lalu script selesai.
 */

import { bot } from "turu";

const SPEC_LOG_NAME = "aqw_class_specs";

function captureEquippedClassSpec(): Record<string, unknown> | null {
  const className =
    bot.flash.get<string>("world.myAvatar.objData.strClassName") ??
    bot.flash.get<string>("world.myAvatar.dataLeaf.strClassName");
  if (!className) return null;

  const rawActions = bot.flash.get<any[]>("world.actions.active") ?? [];
  const skills = rawActions
    .filter((a) => a && typeof a === "object" && a.ref)
    .map((a) => ({
      ref: a.ref,
      nam: a.nam ?? "",
      cd: Number(a.cd ?? 0),
      mp: Number(a.mp ?? 0),
      range: Number(a.range ?? 0),
      damage: a.damage !== undefined ? Number(a.damage) : null,
      tgt: a.tgt ?? "",
      typ: a.typ ?? "",
      desc: a.desc ?? "",
    }));

  const sta = bot.flash.get<Record<string, any>>("world.myAvatar.dataLeaf.sta") ?? {};
  const computedStats = {
    haste: Number(sta.$tha ?? 0),
    criticalChance: Number(sta.$tcr ?? 0),
    criticalMultiplier: Number(sta.$scm ?? 0),
    evasionChance: Number(sta.$tdo ?? 0),
    attackPower: Number(sta.$ap ?? 0),
    spellPower: Number(sta.$sp ?? 0),
    strength: Number(sta.$STR ?? 0),
    intellect: Number(sta.$INT ?? 0),
    endurance: Number(sta.$END ?? 0),
    dexterity: Number(sta.$DEX ?? 0),
    wisdom: Number(sta.$WIS ?? 0),
    luck: Number(sta.$LCK ?? 0),
  };

  return {
    ts: Date.now(),
    className,
    level: bot.player.level,
    maxHealth: bot.player.maxHealth,
    maxMana: bot.player.maxMana,
    wDPS: Number(bot.flash.get<number>("world.myAvatar.dataLeaf.wDPS") ?? 0),
    computedStats,
    skills,
    rawSta: sta,
  };
}

export default async function main(): Promise<void> {
  if (!bot.player.loggedIn) {
    bot.log("[ClassSpec] Belum login ke AQW.");
    return;
  }

  // Tunggu sebentar agar dataLeaf & actions.active selesai terinisialisasi
  bot.sleep(500);
  const spec = captureEquippedClassSpec();
  if (!spec) {
    bot.log("[ClassSpec] Gagal membaca data class dari Flash AVM2.");
    return;
  }

  bot.army.appendLog(SPEC_LOG_NAME, JSON.stringify(spec));
  const skillList = (spec.skills as any[]).map((s) => `${s.ref}:${s.nam}(cd=${s.cd},mp=${s.mp})`).join(" | ");
  bot.log(`[ClassSpec] Tersimpan untuk '${spec.className}' (HP=${spec.maxHealth}, Haste=${((spec.computedStats as any).haste * 100).toFixed(2)}%)`);
  bot.log(`[ClassSpec] Skills: ${skillList}`);
  bot.log(`[ClassSpec] Output: ~/.local/share/Turu/army/${SPEC_LOG_NAME}.log`);
}
