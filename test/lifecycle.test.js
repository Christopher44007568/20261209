import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  JsonRpcCorrelator,
  RequestTimeoutError,
  CorrelatorClosedError
} from '../src/index.js';

test('times out pending requests and releases their map entries', async () => {
  const correlator = new JsonRpcCorrelator();
  const promise = correlator.register(
    { jsonrpc: '2.0', id: 'timeout', method: 'slow' },
    { timeoutMs: 20 }
  );

  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof RequestTimeoutError);
    assert.equal(error.code, 'ERR_REQUEST_TIMEOUT');
    assert.equal(error.id, 'timeout');
    return true;
  });
  assert.equal(correlator.pendingCount, 0);
  assert.equal(correlator.stats.timeouts, 1);
});

test('abort signals cancel the correlated promise', async () => {
  const correlator = new JsonRpcCorrelator();
  const controller = new AbortController();
  const handle = correlator.track(
    { id: 'abort', method: 'cancellable' },
    { signal: controller.signal }
  );

  controller.abort(new Error('transport aborted'));
  await assert.rejects(handle.promise, /transport aborted/);
  assert.equal(correlator.pendingCount, 0);
  assert.equal(correlator.stats.cancelled, 1);
});

test('explicit cancel removes only the targeted request', async () => {
  const correlator = new JsonRpcCorrelator();
  const first = correlator.track({ id: 1, method: 'one' });
  const second = correlator.track({ id: 2, method: 'two' });

  assert.equal(correlator.cancel(1, new Error('client gone')), true);
  assert.equal(correlator.cancel(1), false);
  await assert.rejects(first.promise, /client gone/);

  correlator.handleResponse({ id: 2, result: 'still alive' });
  assert.equal((await second.promise).result, 'still alive');
  assert.equal(correlator.pendingCount, 0);
});

test('close rejects all pending requests and prevents new tracks', async () => {
  const correlator = new JsonRpcCorrelator();
  const first = correlator.register({ id: 1, method: 'one' });
  const second = correlator.register({ id: 2, method: 'two' });

  const closed = correlator.close(new Error('session closed'));
  assert.deepEqual(closed, { closed: true, cancelled: 2 });
  assert.equal(correlator.closed, true);
  await assert.rejects(first, /session closed/);
  await assert.rejects(second, /session closed/);
  assert.throws(() => correlator.track({ id: 3, method: 'three' }), CorrelatorClosedError);
  assert.equal(correlator.pendingCount, 0);
  assert.deepEqual(correlator.close(), { closed: true, cancelled: 0 });
});

test('per-request timeout overrides the correlator default', async () => {
  const correlator = new JsonRpcCorrelator({ timeoutMs: 10_000 });
  const promise = correlator.register({ id: 'fast-timeout', method: 'x' }, { timeoutMs: 15 });
  await assert.rejects(promise, RequestTimeoutError);
  assert.equal(correlator.stats.timeouts, 1);
});
