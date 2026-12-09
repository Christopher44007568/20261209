'use strict';

// Benchmark: streamed patch application vs JSON.parse of the same bytes.
// SLO: stream throughput >= 70% of parser throughput on the gated scenarios.

const fs = require('node:fs');
const path = require('node:path');
const { performance } = require('node:perf_hooks');
const { JsonPatchStream, applyPatch } = require('../src');
const { loadFixture } = require('./fixtures');

const SLO_RATIO = 0.7;
const GATED = [
  { fixture: 'rich-adds', chunkSize: 64 },
  { fixture: 'rich-adds', chunkSize: 4096 },
];

function chunkString(text, size) {
  const chunks = [];
  for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size));
  return chunks;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function timeRounds(rounds, fn) {
  const times = [];
  for (let i = 0; i < rounds; i++) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  return times;
}

function round4(x) {
  return Math.round(x * 1e4) / 1e4;
}
function round1(x) {
  return Math.round(x * 10) / 10;
}

function runScenario(fixtureName, chunkSize, rounds) {
  const { target, patchText, ops } = loadFixture(fixtureName);
  const chunks = chunkString(patchText, chunkSize);
  const bytes = Buffer.byteLength(patchText);

  // Verify both paths agree before timing anything.
  const expected = applyPatch(target, JSON.parse(patchText));
  const streamed = (() => {
    const s = new JsonPatchStream(target);
    for (const c of chunks) s.write(c);
    return s.end();
  })();
  if (JSON.stringify(streamed) !== JSON.stringify(expected)) {
    throw new Error(`stream result diverges from whole-apply for ${fixtureName}@${chunkSize}`);
  }

  const runParse = () => {
    JSON.parse(patchText);
  };
  const runStream = () => {
    const s = new JsonPatchStream(target);
    for (const c of chunks) s.write(c);
    s.end();
  };

  // Warm up, then time parse/stream in interleaved rounds so both paths
  // see the same CPU/cache conditions and the ratio stays stable.
  const warmup = Math.max(5, Math.floor(rounds / 10));
  for (let i = 0; i < warmup; i++) {
    runParse();
    runStream();
  }
  const parseTimes = [];
  const streamTimes = [];
  for (let i = 0; i < rounds; i++) {
    let t0 = performance.now();
    runParse();
    parseTimes.push(performance.now() - t0);
    t0 = performance.now();
    runStream();
    streamTimes.push(performance.now() - t0);
  }
  const applyOnlyTimes = timeRounds(rounds, () => {
    applyPatch(target, ops);
  });

  const parseMedianMs = median(parseTimes);
  const streamMedianMs = median(streamTimes);
  const ratio = parseMedianMs / streamMedianMs;
  const minRatio = Math.min(...parseTimes) / Math.min(...streamTimes);
  return {
    fixture: fixtureName,
    chunkSize,
    chunkCount: chunks.length,
    bytes,
    opCount: ops.length,
    rounds,
    parseMedianMs: round4(parseMedianMs),
    streamMedianMs: round4(streamMedianMs),
    applyOnlyMedianMs: round4(median(applyOnlyTimes)),
    parseMinMs: round4(Math.min(...parseTimes)),
    streamMinMs: round4(Math.min(...streamTimes)),
    throughputRatio: round4(ratio),
    minThroughputRatio: round4(minRatio),
    parseMBps: round1(bytes / parseMedianMs / 1000),
    streamMBps: round1(bytes / streamMedianMs / 1000),
    sloRatio: SLO_RATIO,
    pass: ratio >= SLO_RATIO,
    gated: GATED.some((g) => g.fixture === fixtureName && g.chunkSize === chunkSize),
  };
}

function main() {
  const rounds = Number(process.env.BENCH_ROUNDS || 101);
  const scenarios = GATED.map((g) => runScenario(g.fixture, g.chunkSize, rounds));
  const overallPass = scenarios.every((s) => s.pass);
  const report = {
    generatedAt: new Date().toISOString(),
    node: process.version,
    platform: `${process.platform}-${process.arch}`,
    slo: { metric: 'stream_throughput / JSON.parse_throughput', ratioThreshold: SLO_RATIO },
    gatedScenarios: GATED.map((g) => `${g.fixture}@${g.chunkSize}`),
    overallPass,
    scenarios,
  };
  const outPath = path.join(__dirname, '..', 'artifacts', 'benchmark.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n');
  for (const s of scenarios) {
    const mark = s.pass ? 'PASS' : 'FAIL';
    console.log(
      `${mark} ${s.fixture}@${s.chunkSize}: ratio=${s.throughputRatio} ` +
        `(stream ${s.streamMBps} MB/s vs parse ${s.parseMBps} MB/s, ${s.opCount} ops, ${s.bytes} B)`
    );
  }
  console.log(`overall: ${overallPass ? 'PASS' : 'FAIL'} (SLO >= ${SLO_RATIO}) -> ${outPath}`);
  process.exitCode = overallPass ? 0 : 1;
}

main();
