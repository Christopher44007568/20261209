import { test } from 'node:test';
import assert from 'node:assert/strict';
import { JsonRpcCorrelator } from '../src/index.js';

function mulberry32(seed) {
  let state = seed;
  return () => {
    state += 0x6D2B79F5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function shuffle(values, random) {
  for (let index = values.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(random() * (index + 1));
    [values[index], values[swapIndex]] = [values[swapIndex], values[index]];
  }
  return values;
}

test('fuzz: random batch chunks, ordering, and repeats bind exactly once', async () => {
  for (let trial = 0; trial < 100; trial += 1) {
    const random = mulberry32(4242 + trial);
    const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 256 });
    const idCount = 1 + Math.floor(random() * 80);
    const ids = Array.from({ length: idCount }, (_, index) => trial * 1_000 + index + 1);
    const requests = ids.map((id) => ({
      jsonrpc: '2.0',
      id,
      method: 'fuzz.echo',
      params: { trial, id }
    }));
    const handlesById = new Map();

    for (let offset = 0; offset < requests.length;) {
      const chunkSize = 1 + Math.floor(random() * 7);
      const chunk = requests.slice(offset, offset + chunkSize);
      const handles = correlator.trackBatch(chunk);
      chunk.forEach((request, index) => handlesById.set(request.id, handles[index]));
      offset += chunk.length;
    }

    const events = [];
    for (const id of ids) {
      const responseMessage = {
        jsonrpc: '2.0',
        id,
        result: { trial, id, nonce: Math.floor(random() * 1_000_000_000) }
      };
      events.push({ response: responseMessage });
      if (random() < 0.35) events.push({ response: responseMessage });
    }
    shuffle(events, random);

    const firstResults = new Map();
    let matched = 0;
    let duplicateOutcomes = 0;
    let unknownOutcomes = 0;

    for (const event of events) {
      const message = random() < 0.5 ? event.response : [event.response];
      const outcomes = correlator.feed(message);
      for (const outcome of outcomes) {
        if (outcome.status === 'matched') {
          matched += 1;
          firstResults.set(outcome.id, outcome.response.result);
        } else if (outcome.status === 'duplicate') {
          duplicateOutcomes += 1;
        } else if (outcome.status === 'unknown') {
          unknownOutcomes += 1;
        }
      }
    }

    const resolved = await Promise.all(ids.map((id) => handlesById.get(id).promise));
    assert.equal(matched, idCount, `trial ${trial}: matched count`);
    assert.equal(correlator.stats.matched, idCount, `trial ${trial}: stats matched`);
    assert.equal(correlator.pendingCount, 0, `trial ${trial}: pending leak`);
    assert.equal(unknownOutcomes, 0, `trial ${trial}: unexpected unknown`);
    assert.equal(resolved.length, idCount);

    for (const responseMessage of resolved) {
      const expected = firstResults.get(responseMessage.id);
      assert.ok(expected, `trial ${trial}: missing result for ${responseMessage.id}`);
      assert.deepEqual(responseMessage.result, expected);
    }
    assert.ok(duplicateOutcomes >= 0);
  }
});

test('fuzz: duplicate cache disabled still never resolves a request twice', async () => {
  const correlator = new JsonRpcCorrelator({ duplicateCacheSize: 0 });
  const handle = correlator.track({ id: 'no-cache', method: 'x' });
  const responseMessage = { id: 'no-cache', result: { value: 'once' } };

  const first = correlator.handleResponse(responseMessage);
  const second = correlator.handleResponse({ ...responseMessage });
  const thirdBatch = correlator.feed([responseMessage, responseMessage]);

  assert.equal(first.status, 'matched');
  assert.equal(second.status, 'unknown');
  assert.equal(thirdBatch[0].status, 'unknown');
  assert.equal(thirdBatch[1].status, 'duplicate');
  assert.deepEqual(await handle.promise, responseMessage);
  assert.equal(correlator.stats.matched, 1);
});
