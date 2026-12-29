import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execSync } from "node:child_process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const desktopDir = path.join(repoRoot, "apps", "desktop");
const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), "porgan-ts-test-"));

try {
  execSync(
    `npx.cmd tsc --ignoreConfig --outDir "${tmpOut}" --module commonjs --target es2022 --skipLibCheck src/types.ts src/busCatalog.ts src/i18n/locales.ts src/i18n/dictBase.ts src/i18n/dictAsia.ts src/i18n/dictEurope.ts src/i18n/dictMena.ts src/i18n.ts src/settings/dawCapabilities.ts src/settings/settingsDefaults.ts src/settings/settingsValidation.ts src/settings/settingsMigration.ts`,
    { cwd: desktopDir, stdio: "inherit" }
  );

  const require = createRequire(import.meta.url);
  const locales = require(path.join(tmpOut, "i18n", "locales.js"));
  const i18n = require(path.join(tmpOut, "i18n.js"));
  const caps = require(path.join(tmpOut, "settings", "dawCapabilities.js"));
  const defs = require(path.join(tmpOut, "settings", "settingsDefaults.js"));
  const val = require(path.join(tmpOut, "settings", "settingsValidation.js"));
  const mig = require(path.join(tmpOut, "settings", "settingsMigration.js"));

  // 1. 36 languages & RTL checks + native coverage across all 36
  assert.equal(locales.SUPPORTED_LANGUAGES.length, 36, "Expected 36 supported languages");
  assert.equal(locales.getLanguageMeta("ar-SA").dir, "rtl");
  assert.equal(locales.getLanguageMeta("he-IL").dir, "rtl");
  assert.equal(locales.getLanguageMeta("fa-IR").dir, "rtl");
  assert.equal(locales.getLanguageMeta("en-US").dir, "ltr");
  assert.equal(i18n.createT("en-US")("settings.title"), "Settings");
  assert.equal(i18n.createT("vi-VN")("settings.title"), "Cài đặt");
  assert.equal(i18n.createT("ja-JP")("settings.title"), "設定");

  const requiredNavCatKeys = [
    "nav.multitrack",
    "nav.existing",
    "nav.templates",
    "nav.settings",
    "settings.title",
    "settings.cat.general",
    "settings.cat.dawExport",
    "settings.cat.buses",
    "settings.cat.tempo",
    "settings.cat.silence",
    "settings.cat.gainstage",
    "settings.cat.compatibility",
    "settings.cat.networkUpdates",
    "settings.cat.diagnostics",
  ];
  for (const lang of locales.SUPPORTED_LANGUAGES) {
    const tr = i18n.createT(lang.code);
    for (const k of requiredNavCatKeys) {
      const v = tr(k);
      assert.ok(v && v !== k, `Missing translation for ${lang.code}:${k}`);
    }
  }

  // 2. DAW capabilities: Pro Tools removed, 8 writable DAWs + Studio One .song
  assert.equal(caps.WRITABLE_DAW_IDS.length, 8);
  assert.equal(caps.DAW_CAPABILITIES.some((d) => d.id.includes("protools")), false);

  // 3. Migration v0..v7 -> v8 strips protools, preserves recent & valid 0s, sets onboardingCompleted
  const legacyRaw = {
    schemaVersion: 5,
    mtTargetDaws: ["nuendo", "protools", "reaper"],
    silence: { fade_in_ms: 0, fade_out_ms: 0, align_window_sec: 0 },
    gainstage: { window_bars: 0, fade_ms: 0 },
    recent: [{ kind: "existing", title: "Demo", subtitle: "Nuendo", path: "a.npr", output_path: "a_Organized.npr", bpm: 120, timestamp: "12:00:00" }],
  };
  const m = mig.migrateSettings(legacyRaw, "C:\\Projects");
  assert.equal(m.settings.schemaVersion, 9);
  assert.equal(m.settings.useHybridMlStructure, true);
  assert.equal(
    mig.migrateSettings({ useHybridMlStructure: false }, "C:\\Projects").settings.useHybridMlStructure,
    false
  );
  assert.equal(m.settings.onboardingCompleted, true);
  assert.equal(mig.migrateSettings(null, "C:\\Projects").settings.onboardingCompleted, false);
  assert.deepEqual(m.settings.mtTargetDaws, ["nuendo", "reaper"]);
  assert.equal(m.settings.silence.fade_in_ms, 0);
  assert.equal(m.settings.silence.pad_pre_sec, 0.05);
  assert.equal(m.settings.gainstage.window_bars, 0);
  assert.equal(m.settings.gainstage.fade_ms, 0);
  assert.equal(m.settings.system.general.density, "compact");
  assert.equal(
    mig.migrateSettings({ system: { general: { density: "comfortable" } } }, "C:\\Projects").settings.system.general.density,
    "comfortable"
  );
  assert.equal(
    mig.migrateSettings({ system: { general: { density: "invalid" } } }, "C:\\Projects").settings.system.general.density,
    "compact"
  );
  assert.equal(m.settings.recent.length, 1);

  // 4. Malformed import rejected
  assert.equal(mig.validateImportedSettings({ foo: "bar" }).ok, false);
  assert.equal(mig.validateImportedSettings("not-json").ok, false);

  // 5. Validation catches invalid BPM, target_peak_db > peak_ceiling_db, duplicate Bus names
  assert.equal(val.validateBpmOverride("92.5").valid, true);
  assert.equal(val.validateBpmOverride("19.5").valid, false);
  assert.equal(val.validateBpmOverride("305").valid, false);
  const gsErr = val.validateGainStageConfig({ ...defs.DEFAULT_GAINSTAGE, target_peak_db: -2, peak_ceiling_db: -3 });
  assert.ok(gsErr.peak_ceiling_relation);
  const busErr = val.validateBusConfigs([
    { id: "DRUM BUS", name: "DRUM BUS", hex_color: "#E87A24", enabled: true },
    { id: "custom_1", name: "drum bus", hex_color: "#GGGGGG", isCustom: true, enabled: true },
  ]);
  assert.ok(busErr["bus_custom_1"]);
  assert.ok(busErr["bus_hex_custom_1"]);

  // 6. Reset scopes: resetAllPreferences resets mtTargetDaws & prefs while preserving recent,
  //    and resetCategorySettings stays strictly isolated per category
  const modified = {
    ...defs.createDefaultSettings("C:\\Custom"),
    quickRunOnDrop: true,
    colorChildren: false,
    groupVocals: false,
    detectMarkers: false,
    useHybridMlStructure: false,
    mtTargetDaws: ["ableton"],
    overwriteExisting: true,
    recent: legacyRaw.recent,
  };
  const afterGenReset = defs.resetCategorySettings(modified, "general", "C:\\Default");
  assert.equal(afterGenReset.quickRunOnDrop, false);
  assert.equal(afterGenReset.colorChildren, false, "General reset must not mutate colorChildren");
  assert.equal(afterGenReset.detectMarkers, false, "General reset must not mutate detectMarkers");

  const afterBusReset = defs.resetCategorySettings(modified, "buses", "C:\\Default");
  assert.equal(afterBusReset.colorChildren, true);
  assert.equal(afterBusReset.groupVocals, true);
  assert.equal(afterBusReset.quickRunOnDrop, true, "Buses reset must not mutate quickRunOnDrop");
  assert.equal(afterBusReset.detectMarkers, false, "Buses reset must not mutate detectMarkers");

  const afterDawReset = defs.resetCategorySettings(modified, "dawExport", "C:\\Default");
  assert.equal(afterDawReset.overwriteExisting, false);

  const afterTempoReset = defs.resetCategorySettings(modified, "tempo", "C:\\Default");
  assert.equal(afterTempoReset.detectMarkers, true);
  assert.equal(afterTempoReset.useHybridMlStructure, true);
  assert.equal(afterTempoReset.colorChildren, false, "Tempo reset must not mutate colorChildren");
  assert.equal(afterTempoReset.quickRunOnDrop, true, "Tempo reset must not mutate quickRunOnDrop");

  const afterReset = defs.resetAllPreferences(modified, "C:\\Default", true);
  assert.deepEqual(afterReset.mtTargetDaws, ["nuendo", "flstudio"]);
  assert.equal(afterReset.overwriteExisting, false);
  assert.equal(afterReset.recent.length, 1);

  // 7. Native DAW Templates Settings (schema v9)
  const tplMig = mig.migrateSettings({
    schemaVersion: 8,
    defaultTemplates: { nuendo: "C:\\Templates\\Master.npr", protools: "C:\\Bad.ptx", ableton: "" },
    customTemplateDirs: ["C:\\MyTemplates", "c:\\mytemplates", " "],
    pinnedTemplates: ["C:\\T\\A.npr", "c:\\t\\a.npr"],
    includeFactoryTemplates: true,
    activeProfileId: "pop_vocal",
  }, "C:\\Projects");
  assert.deepEqual(tplMig.settings.defaultTemplates, { nuendo: "C:\\Templates\\Master.npr" });
  assert.deepEqual(tplMig.settings.customTemplateDirs, ["C:\\MyTemplates"]);
  assert.deepEqual(tplMig.settings.pinnedTemplates, ["C:\\T\\A.npr"]);
  assert.equal(tplMig.settings.includeFactoryTemplates, true);

  const afterDawTplReset = defs.resetCategorySettings(tplMig.settings, "dawExport", "C:\\Default");
  assert.deepEqual(afterDawTplReset.defaultTemplates, {});

  const afterAllReset = defs.resetAllPreferences(tplMig.settings, "C:\\Default", true);
  assert.deepEqual(afterAllReset.customTemplateDirs, ["C:\\MyTemplates"]);
  assert.deepEqual(afterAllReset.pinnedTemplates, ["C:\\T\\A.npr"]);

  console.log("[PASS] test_settings_ts (36 languages, schema v9 migration, templates, validation, consolidated reset scopes)");
} finally {
  fs.rmSync(tmpOut, { recursive: true, force: true });
}
