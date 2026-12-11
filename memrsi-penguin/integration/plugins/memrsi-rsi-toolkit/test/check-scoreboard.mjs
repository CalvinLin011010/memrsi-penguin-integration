import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";
import { parse } from "yaml";

const [platform, scoreboard] = process.argv.slice(2);
assert.ok(
  platform && scoreboard,
  "Usage: node test/check-scoreboard.mjs <platform-checkout> <scoreboard.yaml>",
);
const source = fs.readFileSync(path.join(platform, "src/format/scoreboard.ts"), "utf8");
const cache = path.resolve("node_modules/.cache/memrsi-scoreboard-check");
fs.mkdirSync(cache, { recursive: true });
const compiled = path.join(cache, "upstream-scoreboard.mjs");
fs.writeFileSync(
  compiled,
  ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
  }).outputText,
);
const { parseScoreboard } = await import(pathToFileURL(compiled).href);
const text = fs.readFileSync(scoreboard, "utf8");
const raw = parse(text).evaluations;
const actual = parseScoreboard(text);
assert.ok(actual.length > 0);
assert.equal(actual.length, raw.length, "upstream parser silently dropped an invalid evaluation");
for (let i = 0; i < raw.length; i++) {
  assert.equal(actual[i].score, raw[i].score);
  assert.equal(actual[i].cases.length, raw[i].cases.length);
}
console.log(
  JSON.stringify({
    parserSha256: createHash("sha256").update(source).digest("hex"),
    evaluations: actual.map((e) => ({ agent: e.agentId, score: e.score, cases: e.cases.length })),
  }),
);
