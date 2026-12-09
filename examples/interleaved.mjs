import { JsonRpcCorrelator } from '../src/index.js';

const correlator = new JsonRpcCorrelator({
  duplicateCacheSize: 64,
  onDuplicate: (event) => console.warn(`duplicate response ignored: id=${String(event.id)}`),
  onUnknown: (event) => console.warn(`unknown response ignored: id=${String(event.id)}`)
});

const firstBatch = [
  { jsonrpc: '2.0', id: 'a-1', method: 'math.add', params: { a: 1, b: 2 } },
  { jsonrpc: '2.0', id: 'a-2', method: 'math.add', params: { a: 3, b: 4 } },
  { jsonrpc: '2.0', method: 'log.event', params: { message: 'notification has no id' } }
];
const firstHandles = correlator.trackBatch(firstBatch);

const secondBatch = [
  { jsonrpc: '2.0', id: 101, method: 'echo', params: { query: 'first' } },
  { jsonrpc: '2.0', id: 102, method: 'echo', params: { query: 'second' } }
];
const secondHandles = correlator.trackBatch(secondBatch);

correlator.feed([
  { jsonrpc: '2.0', id: 102, result: { echo: 'second' } },
  { jsonrpc: '2.0', id: 'a-2', result: 7 }
]);

correlator.handleResponse({ jsonrpc: '2.0', id: 101, result: { echo: 'first' } });

correlator.feed([
  { jsonrpc: '2.0', id: 'a-1', result: 3 },
  { jsonrpc: '2.0', id: 'a-1', result: 3 }
]);

const handles = [...firstHandles.filter(Boolean), ...secondHandles];
const responses = await Promise.all(handles.map((handle) => handle.promise));

console.log('correlated responses:');
console.log(JSON.stringify(responses, null, 2));
console.log('stats:', JSON.stringify(correlator.stats, null, 2));
