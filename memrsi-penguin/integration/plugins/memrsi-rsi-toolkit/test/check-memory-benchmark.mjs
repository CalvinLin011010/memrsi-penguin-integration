import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";
import { parse } from "yaml";

const [platform, exported] = process.argv.slice(2);
assert.ok(
  platform && exported,
  "Usage: node test/check-memory-benchmark.mjs <platform-checkout> <export-directory>",
);

// Compile an isolated copy: never write generated files into the pinned upstream checkout.
const source = path.resolve(platform, "workbenches/benchmark/lib");
const cache = path.resolve("node_modules/.cache/memory-benchmark-check");
fs.mkdirSync(cache, { recursive: true });
fs.writeFileSync(path.join(cache, "package.json"), '{"type":"module"}\n');
function compile(dir, destination) {
  fs.mkdirSync(destination, { recursive: true });
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const from = path.join(dir, entry.name);
    const to = path.join(destination, entry.name);
    if (entry.isDirectory()) compile(from, to);
    else if (entry.name.endsWith(".ts")) {
      fs.writeFileSync(
        to.replace(/\.ts$/, ".js"),
        ts.transpileModule(fs.readFileSync(from, "utf8"), {
          compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
        }).outputText,
      );
    } else if (entry.name.endsWith(".js")) fs.copyFileSync(from, to);
  }
}
compile(source, path.join(cache, "lib"));
const { readBenchmarkArchive } = await import(pathToFileURL(path.join(cache, "lib/archive.js")));
const { parseScoreboard } = await import(
  pathToFileURL(path.join(cache, "lib/format/scoreboard.js"))
);
const manifest = JSON.parse(fs.readFileSync(path.join(exported, "export-manifest.json"), "utf8"));
const summaries = [];
for (const [kind, item] of Object.entries(manifest.benchmarks)) {
  const bytes = fs.readFileSync(path.join(exported, item.archive));
  assert.equal(createHash("sha256").update(bytes).digest("hex"), item.sha256);
  const admitted = readBenchmarkArchive(bytes);
  assert.equal(admitted.manifest.id, item.id);
  assert.equal(admitted.manifest.status, "published");
  const cases = new Set([...admitted.caseFiles.keys()].map((name) => name.split("/")[0]));
  assert.equal(cases.size, item.cases);
  const text = fs.readFileSync(path.join(exported, item.scoreboard), "utf8");
  const raw = parse(text).evaluations;
  const parsed = parseScoreboard(text);
  assert.equal(parsed.length, 5, "official parser must admit all five methods");
  assert.equal(raw.length, parsed.length, "official parser silently dropped an evaluation");
  for (let i = 0; i < parsed.length; i++) {
    assert.equal(parsed[i].cases.length, item.cases);
    assert.equal(parsed[i].score, raw[i].score);
    assert.equal(parsed[i].cost, raw[i].cost);
    for (const result of parsed[i].cases) {
      assert.ok(cases.has(result.case));
      assert.equal(result.runs.length, 1);
      assert.ok(result.runs[0].sessionId.startsWith("local-trace:"));
    }
  }
  summaries.push({ kind, id: item.id, cases: cases.size, evaluations: parsed.length });
}
console.log(
  JSON.stringify({
    archiveParserSha256: createHash("sha256")
      .update(fs.readFileSync(path.join(source, "archive.ts")))
      .digest("hex"),
    offlineContractOnly: true,
    benchmarks: summaries,
  }),
);
