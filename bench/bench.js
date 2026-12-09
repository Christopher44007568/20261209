import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { JsonRpcCorrelator } from '../src/index.js';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const reportPath = resolve(root, 'artifacts', 'benchmark.json');

const REQUEST_COUNT = Number(process.env.BENCH_N ?? 20_000);
const WAVE_SIZE = Number(process.env.BENCH_WAVE_SIZE ?? 500);
const MEMORY_COUNT = Number(process.env.MEMORY_N ?? 50_000);
const SLO_LIMIT_MS = 100;
const MAX_BYTES_PER_PENDING = 4096;

function quantile(sortedSamples, q) {
  if (sortedSamples.length === 0) return 0;
  const index = Math.min(sortedSamples.length - 1, Math.max(0, Math.ceil(q * sortedSamples.length) - 1));
  return sortedSamples[index];
}

function summarize(samples) {
  const sorted = [...samples].sort((left, right) => left - right);
  const total = samples.reduce((sum, value) => sum + value, 0);
  return {
    count: samples.length,
    meanMs: Number((total / samples.length).toFixed(4)),
    p50Ms: Number(quantile(sorted, 0.50).toFixed(4)),
    p95Ms: Number(quantile(sorted, 0.95).toFixed(4)),
    p99Ms: Number(quantile(sorted, 0.99).toFixed(4)),
    maxMs: Number(sorted[sorted.length - 1].toFixed(4))
  };
}

function shuffledIds(count, seed = 20261209) {
  let state = seed >>> 0;
  const ids = Array.from({ length: count }, (_, index) => index + 1);
  for (let index = ids.length - 1; index > 0; index -= 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const swapIndex = state % (index + 1);
    [ids[index], ids[swapIndex]] = [ids[swapIndex], ids[index]];
  }
  return ids;
}

function makeRequest(id) {
  return {
    jsonrpc: '2.0',
    id,
    method: 'rpc.echo',
    params: { id, label: `request-${id}`, payload: '0123456789abcdef' }
  };
}

function makeResponse(id) {
  return {
    jsonrpc: '2.0',
    id,
    result: { id, ok: true, payload: 'fedcba9876543210' }
  };
}

function runAssociationBenchmark() {
  const warmup = new JsonRpcCorrelator({ duplicateCacheSize: 0 });
  for (let id = 1; id <= 1_000; id += 1) {
    const handle = warmup.track(makeRequest(id));
    warmup.handleResponse(makeResponse(id));
    handle.promise.catch(() => {});
  }

  const active = new JsonRpcCorrelator({ duplicateCacheSize: 0 });
  for (let id = 1; id <= REQUEST_COUNT; id += 1) {
    active.track(makeRequest(id));
  }

  const handleSamples = [];
  const waitSamples = [];
  let matched = 0;
  const started = performance.now();
  for (const id of shuffledIds(REQUEST_COUNT)) {
    const sampleStart = performance.now();
    const outcome = active.handleResponse(makeResponse(id));
    handleSamples.push(performance.now() - sampleStart);
    if (outcome.status === 'matched') {
      matched += 1;
      waitSamples.push(outcome.latencyMs);
    }
  }
  const elapsedMs = performance.now() - started;

  if (active.pendingCount !== 0 || matched !== REQUEST_COUNT) {
    throw new Error(`Association benchmark incomplete: matched=${matched}, pending=${active.pendingCount}`);
  }

  return {
    requestCount: REQUEST_COUNT,
    totalLoopMs: Number(elapsedMs.toFixed(3)),
    throughputPerSecond: Math.round(REQUEST_COUNT / (elapsedMs / 1000)),
    handle: summarize(handleSamples),
    registrationToMatch: summarize(waitSamples)
  };
}

async function runInterleavedBenchmark() {
  const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 2_048 });
  const waves = [];
  const handleSamples = [];
  const waitSamples = [];
  let matched = 0;
  let duplicateDeliveries = 0;

  const drainWave = async (wave) => {
    for (const id of shuffledIds(wave.ids.length, wave.seed).map((offset) => wave.ids[offset - 1])) {
      const responseMessage = makeResponse(id);
      const sampleStart = performance.now();
      const outcome = correlator.handleResponse(responseMessage);
      handleSamples.push(performance.now() - sampleStart);
      if (outcome.status === 'matched') {
        matched += 1;
        waitSamples.push(outcome.latencyMs);
        if (id % 997 === 0) {
          const repeated = correlator.handleResponse(responseMessage);
          if (repeated.status === 'duplicate') duplicateDeliveries += 1;
        }
      }
    }
  };

  const waveCount = Math.ceil(REQUEST_COUNT / WAVE_SIZE);
  for (let waveIndex = 0; waveIndex < waveCount; waveIndex += 1) {
    const startId = waveIndex * WAVE_SIZE + 1;
    const endId = Math.min(REQUEST_COUNT, (waveIndex + 1) * WAVE_SIZE);
    const ids = Array.from({ length: endId - startId + 1 }, (_, offset) => startId + offset);
    const handles = correlator.trackBatch(ids.map(makeRequest));
    waves.push({ ids, handles, seed: 1000 + waveIndex });
    if (waveIndex > 0) await drainWave(waves[waveIndex - 1]);
  }
  await drainWave(waves[waves.length - 1]);
  await Promise.all(waves.flatMap((wave) => wave.handles).map((handle) => handle.promise));

  if (matched !== REQUEST_COUNT || correlator.pendingCount !== 0) {
    throw new Error(`Interleaved benchmark incomplete: matched=${matched}, pending=${correlator.pendingCount}`);
  }

  return {
    requestCount: REQUEST_COUNT,
    waveSize: WAVE_SIZE,
    waveCount,
    duplicateResponsesObserved: correlator.stats.duplicateResponses,
    duplicateSettlementsPrevented: duplicateDeliveries,
    maxPendingSeen: correlator.stats.maxPendingSeen,
    handle: summarize(handleSamples),
    registrationToMatch: summarize(waitSamples)
  };
}

function runMemoryBenchmark() {
  if (typeof globalThis.gc === 'function') globalThis.gc();
  const baselineHeap = process.memoryUsage().heapUsed;
  const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 0 });

  for (let id = 1; id <= MEMORY_COUNT; id += 1) {
    correlator.track(makeRequest(id));
  }
  const activeHeap = process.memoryUsage().heapUsed;
  const pendingCount = correlator.pendingCount;

  for (let id = 1; id <= MEMORY_COUNT; id += 1) {
    correlator.handleResponse(makeResponse(id));
  }
  if (typeof globalThis.gc === 'function') globalThis.gc();
  const settledHeap = process.memoryUsage().heapUsed;

  const activeGrowthBytes = activeHeap - baselineHeap;
  return {
    pendingCount,
    baselineHeapMb: Number((baselineHeap / 1024 / 1024).toFixed(2)),
    activeHeapMb: Number((activeHeap / 1024 / 1024).toFixed(2)),
    settledHeapMb: Number((settledHeap / 1024 / 1024).toFixed(2)),
    activeGrowthMb: Number((activeGrowthBytes / 1024 / 1024).toFixed(2)),
    bytesPerPending: Number((activeGrowthBytes / pendingCount).toFixed(1)),
    maxBytesPerPendingBudget: MAX_BYTES_PER_PENDING
  };
}

function printRow(label, metric) {
  console.log(
    `${label.padEnd(34)} p50=${String(metric.p50Ms).padStart(8)}ms ` +
    `p95=${String(metric.p95Ms).padStart(8)}ms p99=${String(metric.p99Ms).padStart(8)}ms ` +
    `max=${String(metric.maxMs).padStart(9)}ms`
  );
}

const association = runAssociationBenchmark();
const interleaved = await runInterleavedBenchmark();
const memory = runMemoryBenchmark();

const checks = {
  associationP95Under100Ms: association.handle.p95Ms < SLO_LIMIT_MS,
  interleavedHandleP95Under100Ms: interleaved.handle.p95Ms < SLO_LIMIT_MS,
  interleavedWaitP95Under100Ms: interleaved.registrationToMatch.p95Ms < SLO_LIMIT_MS,
  memoryPerPendingWithinBudget: memory.bytesPerPending <= MAX_BYTES_PER_PENDING,
  noPendingAfterDrain: interleaved.maxPendingSeen <= WAVE_SIZE * 2
};
const pass = Object.values(checks).every(Boolean);

const report = {
  generatedAt: new Date().toISOString(),
  runtime: { node: process.version, platform: process.platform, arch: process.arch },
  requirements: { percentile: 95, latencyLimitMs: SLO_LIMIT_MS, memoryModel: 'O(pending requests)' },
  association,
  interleaved,
  memory,
  checks,
  pass
};

await mkdir(dirname(reportPath), { recursive: true });
await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');

console.log('JSON-RPC correlator benchmark');
console.log(`N=${REQUEST_COUNT}, wave=${WAVE_SIZE}, memoryN=${MEMORY_COUNT}, gc=${typeof globalThis.gc === 'function'}`);
console.log(`association throughput: ${association.throughputPerSecond.toLocaleString()} responses/s`);
printRow('association handle', association.handle);
printRow('association register->match', association.registrationToMatch);
printRow('interleaved handle', interleaved.handle);
printRow('interleaved register->match', interleaved.registrationToMatch);
console.log(`memory: ${memory.activeGrowthMb} MiB active growth for ${memory.pendingCount} pending ` +
  `(${memory.bytesPerPending} bytes/pending, budget ${memory.maxBytesPerPendingBudget})`);
console.log(`interleaved max pending seen: ${interleaved.maxPendingSeen}`);
for (const [name, ok] of Object.entries(checks)) console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}`);
console.log(`report: ${reportPath}`);

if (!pass) {
  console.error('BENCHMARK THRESHOLD FAILED');
  process.exitCode = 1;
} else {
  console.log('BENCHMARK OK');
}
