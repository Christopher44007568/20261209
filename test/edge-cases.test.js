import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  JsonRpcCorrelator,
  DuplicatePendingIdError,
  DuplicateResponseError,
  InvalidJsonRpcMessageError,
  UnknownResponseError
} from '../src/index.js';

test('unknown responses and non-response messages do not affect pending requests', async () => {
  const correlator = new JsonRpcCorrelator();
  const handle = correlator.track({ jsonrpc: '2.0', id: 1, method: 'ping' });

  const unknown = correlator.handleResponse({ jsonrpc: '2.0', id: 999, result: true });
  const serverRequest = correlator.feed({ jsonrpc: '2.0', id: 'server-1', method: 'client/request' });
  const nullEntry = correlator.feed([null, { not: 'json-rpc' }]);
  const matched = correlator.handleResponse({ jsonrpc: '2.0', id: 1, result: 'pong' });

  assert.equal(unknown.status, 'unknown');
  assert.equal(serverRequest[0].status, 'ignored');
  assert.equal(nullEntry[0].status, 'ignored');
  assert.equal(nullEntry[1].status, 'ignored');
  assert.equal(matched.status, 'matched');
  assert.equal(correlator.stats.unknownResponses, 1);
  assert.equal(correlator.pendingCount, 0);
  assert.equal(await handle.promise, matched.response);
});

test('strict policies convert orphan and duplicate outcomes into errors', () => {
  const strictUnknown = new JsonRpcCorrelator({ unknownPolicy: 'throw' });
  assert.throws(
    () => strictUnknown.handleResponse({ id: 404, result: null }),
    UnknownResponseError
  );

  const strictDuplicate = new JsonRpcCorrelator({ duplicatePolicy: 'throw', duplicateCacheSize: 8 });
  strictDuplicate.track({ id: 7, method: 'x' });
  strictDuplicate.handleResponse({ id: 7, result: 'first' });
  assert.throws(
    () => strictDuplicate.handleResponse({ id: 7, result: 'second' }),
    DuplicateResponseError
  );
});

test('validates JSON-RPC ids and response shapes', () => {
  const correlator = new JsonRpcCorrelator();
  assert.throws(() => correlator.track({ id: NaN, method: 'x' }), InvalidJsonRpcMessageError);
  assert.throws(() => correlator.track({ id: true, method: 'x' }), InvalidJsonRpcMessageError);
  assert.throws(() => correlator.track({ id: ['x'], method: 'x' }), InvalidJsonRpcMessageError);
  assert.throws(
    () => correlator.handleResponse({ id: 1, result: 1, error: { code: -1, message: 'x' } }),
    InvalidJsonRpcMessageError
  );
  assert.throws(
    () => correlator.handleResponse({ id: 1, error: { code: 'bad', message: 'x' } }),
    InvalidJsonRpcMessageError
  );
  assert.throws(() => correlator.feedJson('{not-json'), InvalidJsonRpcMessageError);
});

test('rejects duplicate active ids without removing the existing request', async () => {
  const correlator = new JsonRpcCorrelator();
  const first = correlator.register({ id: 'shared', method: 'first' });
  assert.throws(
    () => correlator.track({ id: 'shared', method: 'second' }),
    DuplicatePendingIdError
  );
  assert.equal(correlator.pendingCount, 1);

  correlator.handleResponse({ id: 'shared', result: 'correct' });
  const resolved = await first;
  assert.equal(resolved.result, 'correct');
});

test('trackBatch skips notifications and registers requests atomically', () => {
  const correlator = new JsonRpcCorrelator();
  correlator.track({ id: 'existing', method: 'old' });

  assert.throws(() => correlator.trackBatch([
    { jsonrpc: '2.0', method: 'notify', params: [] },
    { jsonrpc: '2.0', id: 'new-1', method: 'one' },
    { jsonrpc: '2.0', id: 'existing', method: 'duplicate' }
  ]), DuplicatePendingIdError);
  assert.equal(correlator.has('new-1'), false);
  assert.equal(correlator.pendingCount, 1);

  const handles = correlator.trackBatch([
    { jsonrpc: '2.0', method: 'notification-only', params: { ok: true } },
    { jsonrpc: '2.0', id: 10, method: 'request-one' },
    { jsonrpc: '2.0', method: 'another-notification' }
  ]);
  assert.equal(handles[0], null);
  assert.ok(handles[1]);
  assert.equal(handles[2], null);
  assert.equal(correlator.pendingCount, 2);
});

test('bounded duplicate cache evicts old ids but never redelivers', async () => {
  const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 4 });
  for (let id = 1; id <= 20; id += 1) {
    const promise = correlator.register({ id, method: 'sequential' });
    correlator.handleResponse({ id, result: { id } });
    await promise;
  }
  assert.ok(correlator._completedIds.size <= 4);
  const stale = correlator.handleResponse({ id: 1, result: 'late duplicate' });
  assert.equal(stale.status, 'unknown');
  assert.equal(correlator.stats.unknownResponses, 1);
  assert.equal(correlator.pendingCount, 0);
});
