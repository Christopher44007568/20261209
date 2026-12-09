import { test } from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { JsonRpcCorrelator } from '../src/index.js';

function quantile(samples, q) {
  const sorted = [...samples].sort((left, right) => left - right);
  return sorted[Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1)];
}

function shuffledIds(count) {
  const ids = Array.from({ length: count }, (_, index) => index + 1);
  let state = 987654321;
  for (let index = ids.length - 1; index > 0; index -= 1) {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    const swapIndex = state % (index + 1);
    [ids[index], ids[swapIndex]] = [ids[swapIndex], ids[index]];
  }
  return ids;
}

test('association lookup p95 is below the 100 ms SLO', () => {
  const count = 2_000;
  const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 0 });
  for (let id = 1; id <= count; id += 1) {
    correlator.track({ jsonrpc: '2.0', id, method: 'perf' });
  }

  const handleSamples = [];
  for (const id of shuffledIds(count)) {
    const start = performance.now();
    const outcome = correlator.handleResponse({ jsonrpc: '2.0', id, result: { id } });
    handleSamples.push(performance.now() - start);
    assert.equal(outcome.status, 'matched');
  }

  const p95 = quantile(handleSamples, 0.95);
  assert.ok(p95 < 100, `association p95 was ${p95.toFixed(3)} ms`);
  assert.equal(correlator.pendingCount, 0);
  assert.equal(correlator.stats.matched, count);
});

test('interleaved wave correlation wait p95 is below the 100 ms SLO', async () => {
  const count = 1_200;
  const waveSize = 100;
  const correlator = new JsonRpcCorrelator();
  const waves = [];
  const waitSamples = [];

  const drain = (wave) => {
    for (const offset of shuffledIds(wave.ids.length)) {
      const id = wave.ids[offset - 1];
      const outcome = correlator.handleResponse({ jsonrpc: '2.0', id, result: { id } });
      assert.equal(outcome.status, 'matched');
      waitSamples.push(outcome.latencyMs);
    }
  };

  const waveCount = Math.ceil(count / waveSize);
  for (let waveIndex = 0; waveIndex < waveCount; waveIndex += 1) {
    const startId = waveIndex * waveSize + 1;
    const endId = Math.min(count, (waveIndex + 1) * waveSize);
    const ids = Array.from({ length: endId - startId + 1 }, (_, offset) => startId + offset);
    const handles = correlator.trackBatch(ids.map((id) => ({ jsonrpc: '2.0', id, method: 'wave' })));
    waves.push({ ids, handles });
    if (waveIndex > 0) drain(waves[waveIndex - 1]);
  }
  drain(waves[waves.length - 1]);
  await Promise.all(waves.flatMap((wave) => wave.handles).map((handle) => handle.promise));

  const p95 = quantile(waitSamples, 0.95);
  assert.ok(p95 < 100, `interleaved wait p95 was ${p95.toFixed(3)} ms`);
  assert.equal(correlator.pendingCount, 0);
});

test('pending storage grows and shrinks with outstanding requests', () => {
  const correlator = new JsonRpcCorrelator();
  const handles = [];
  for (let id = 1; id <= 500; id += 1) {
    handles.push(correlator.track({ id, method: 'memory-shape' }));
  }
  assert.equal(correlator.pendingCount, 500);
  assert.equal(correlator.stats.maxPendingSeen, 500);

  for (let id = 1; id <= 500; id += 1) {
    correlator.handleResponse({ id, result: id });
  }
  assert.equal(correlator.pendingCount, 0);
  assert.equal(correlator.stats.matched, 500);
  return Promise.all(handles.map((handle) => handle.promise));
});
