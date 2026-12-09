import { test } from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import {
  JsonRpcCorrelator,
  DuplicatePendingIdError,
  DuplicateResponseError,
  InvalidJsonRpcMessageError,
  RequestTimeoutError,
  CorrelatorClosedError,
  UnknownResponseError
} from '../src/index.js';

function request(id, seq = id) {
  return { jsonrpc: '2.0', id, method: 'echo', params: { seq } };
}

function response(id, payload) {
  return { jsonrpc: '2.0', id, ...payload };
}

function deterministicOrder(count, seed = 7) {
  let state = seed >>> 0;
  const values = Array.from({ length: count }, (_, index) => index + 1);
  for (let i = values.length - 1; i > 0; i -= 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = state % (i + 1);
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

test('binds numeric, string, and null ids to their own requests', async () => {
  const correlator = new JsonRpcCorrelator();
  const promises = [
    correlator.register(request(1, 'number')),
    correlator.register(request('req-2', 'string')),
    correlator.register(request(null, 'null'))
  ];

  correlator.handleResponse(response('req-2', { result: { bound: 'string' } }));
  correlator.handleResponse(response(null, { error: { code: -32600, message: 'invalid' } }));
  correlator.handleResponse(response(1, { result: { bound: 'number' } }));

  const [numeric, string, nullResponse] = await Promise.all(promises);
  assert.equal(numeric.result.bound, 'number');
  assert.equal(string.result.bound, 'string');
  assert.equal(nullResponse.error.code, -32600);
  assert.equal(correlator.pendingCount, 0);
  assert.deepEqual(correlator.stats, {
    registered: 3,
    matched: 3,
    duplicateResponses: 0,
    unknownResponses: 0,
    invalidResponses: 0,
    timeouts: 0,
    cancelled: 0,
    pending: 0,
    maxPendingSeen: 3
  });
});

test('correlates many interleaved batch and single messages out of order', async () => {
  const correlator = new JsonRpcCorrelator();
  const firstBatch = Array.from({ length: 8 }, (_, index) => request(index + 1, `a-${index + 1}`));
  const firstHandles = correlator.trackBatch(firstBatch);

  const firstBatchOutcomes = correlator.feed([
    response(8, { result: { id: 8, seq: 'a-8' } }),
    response(5, { result: { id: 5, seq: 'a-5' } })
  ]);
  assert.deepEqual(firstBatchOutcomes.map((item) => item.status), ['matched', 'matched']);

  const secondBatch = Array.from({ length: 8 }, (_, index) => request(index + 9, `b-${index + 1}`));
  const secondHandles = correlator.trackBatch(secondBatch);

  correlator.handleResponse(response(14, { result: { id: 14, seq: 'b-6' } }));
  correlator.handleResponse(response(1, { result: { id: 1, seq: 'a-1' } }));

  const remainingFirst = [2, 7, 3, 6, 4].map((id) =>
    response(id, { result: { id, seq: `a-${id}` } }));
  const remainingSecond = deterministicOrder(8).map((offset) => offset + 8)
    .filter((id) => id !== 14)
    .map((id) => response(id, { result: { id, seq: `b-${id - 8}` } }));

  const outcomes = correlator.feed([...remainingFirst, ...remainingSecond]);
  assert.equal(outcomes.filter((item) => item.status === 'matched').length, 12);

  const allHandles = [...firstHandles, ...secondHandles];
  const responses = await Promise.all(allHandles.map((handle) => handle.promise));
  assert.equal(responses.length, 16);
  for (const responseMessage of responses) {
    assert.ok(responseMessage.result.seq.startsWith(responseMessage.result.id <= 8 ? 'a-' : 'b-'));
    assert.equal(Number(responseMessage.result.seq.split('-')[1]), responseMessage.result.id <= 8
      ? responseMessage.result.id
      : responseMessage.result.id - 8);
  }
  assert.equal(correlator.pendingCount, 0);
  assert.equal(correlator.stats.matched, 16);
});

test('duplicate responses settle a request only once', async () => {
  const matchedEvents = [];
  const duplicateEvents = [];
  const correlator = new JsonRpcCorrelator({
    duplicateCacheSize: 32,
    onMatched: (event) => matchedEvents.push(event),
    onDuplicate: (event) => duplicateEvents.push(event)
  });
  const handle = correlator.track(request('once', 'only'));
  const duplicateResponse = response('once', { result: { value: 42 } });

  const first = correlator.handleResponse(duplicateResponse);
  const secondSameObject = correlator.handleResponse(duplicateResponse);
  const secondParsedCopy = correlator.handleResponse(structuredClone(duplicateResponse));

  assert.equal(first.status, 'matched');
  assert.equal(secondSameObject.status, 'duplicate');
  assert.equal(secondParsedCopy.status, 'duplicate');
  const resolved = await handle.promise;
  assert.deepEqual(resolved.result, { value: 42 });
  assert.equal(matchedEvents.length, 1);
  assert.equal(duplicateEvents.length, 2);
  assert.equal(correlator.stats.matched, 1);
  assert.equal(correlator.stats.duplicateResponses, 2);
  assert.equal(correlator.pendingCount, 0);
});

test('duplicate ids inside one batch are accepted once and rejected as repeats', async () => {
  const correlator = new JsonRpcCorrelator();
  const handle = correlator.track(request('batch-dup'));
  const outcomes = correlator.feed([
    response('batch-dup', { result: { attempt: 1 } }),
    response('batch-dup', { result: { attempt: 2 } })
  ]);

  assert.equal(outcomes[0].status, 'matched');
  assert.equal(outcomes[1].status, 'duplicate');
  const resolved = await handle.promise;
  assert.deepEqual(resolved.result, { attempt: 1 });
  assert.equal(correlator.stats.duplicateResponses, 1);
});
