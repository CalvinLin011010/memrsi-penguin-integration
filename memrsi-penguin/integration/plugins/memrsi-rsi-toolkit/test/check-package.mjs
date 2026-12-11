import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readLibraryPackage } from "@prismshadow/penguin-core";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));

assert.equal(pkg.name, "@penguinharness/memrsi-rsi-toolkit");
assert.equal(pkg.main, undefined, "data-only toolkit must not expose a runtime entry point");
assert.equal(pkg.dependencies, undefined, "published toolkit must not carry runtime dependencies");
assert.deepEqual(pkg.files, ["icon.svg", "skills", "ifaces.json", "LICENSE", "README.md"]);

const table = JSON.parse(fs.readFileSync(path.join(root, "ifaces.json"), "utf8"));
const modules = Object.values(table.modules ?? {});
assert.equal(modules.length, 1);
const contributions = modules[0].contributes;
const cards = contributions["PluginLibraryModule.cards"];
const skills = contributions["PluginLibraryModule.skills"];
assert.equal(cards.length, 1);
assert.equal(cards[0].category, "rsi");
assert.equal(cards[0].quickStart.skills[0], "memrsi-rsi-toolkit");
assert.equal(skills.length, 1);
assert.equal(skills[0].name, "memrsi-rsi-toolkit");
assert.ok(fs.existsSync(path.join(root, skills[0].path, "SKILL.md")));

// Exercise the real host admission path, including Skill frontmatter validation.
const admitted = readLibraryPackage(root);
assert.equal(admitted.name, "memrsi-rsi-toolkit");
assert.equal(admitted.category, "rsi");
assert.equal(admitted.skills.length, 1);
assert.equal(admitted.modules, false);

const forbidden = /(api[_-]?key|authorization\s*:|bearer\s+|sk-[a-z0-9])/i;
for (const rel of [
  "README.md",
  "skills/memrsi-rsi-toolkit/SKILL.md",
  "skills/memrsi-rsi-toolkit/references/results.md",
]) {
  const text = fs.readFileSync(path.join(root, rel), "utf8");
  assert.doesNotMatch(text, forbidden, `${rel} appears to contain credential material`);
}

const out = fs.mkdtempSync(path.join(os.tmpdir(), "memrsi-toolkit-pack-"));
const pack = () => {
  const [info] = JSON.parse(
    execFileSync(process.env.npm_execpath, ["pack", "--json", "--pack-destination", out], {
      cwd: root,
      encoding: "utf8",
      env: process.env,
    }),
  );
  const bytes = fs.readFileSync(path.join(out, info.filename));
  return { info, digest: createHash("sha512").update(bytes).digest("base64") };
};
const first = pack();
const second = pack();
assert.deepEqual(
  first.info.files.map(({ path }) => path),
  second.info.files.map(({ path }) => path),
);
assert.equal(first.digest, second.digest, "two npm packs must be byte-identical");
for (const required of [
  "package.json",
  "LICENSE",
  "README.md",
  "icon.svg",
  "ifaces.json",
  "skills/memrsi-rsi-toolkit/SKILL.md",
  "skills/memrsi-rsi-toolkit/references/results.md",
]) {
  assert.ok(
    first.info.files.some((file) => file.path === required),
    `pack is missing ${required}`,
  );
}
assert.ok(
  first.info.files.every((file) => !file.path.startsWith("src/") && !file.path.startsWith("test/")),
);

console.log(`validated ${pkg.name}: ${first.info.entryCount} packed files, sha512-${first.digest}`);
