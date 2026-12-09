'use strict';
const { performance } = require('node:perf_hooks');
const { loadFixture } = require('./fixtures');
const { applyPatch, JsonPatchStream } = require('../src');

const { target, patchText, ops } = loadFixture('rich-adds');
const chunks = [];
for (let i = 0; i < patchText.length; i += 64) chunks.push(patchText.slice(i, i + 64));

function med(f, n = 151) {
  const ts = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    const r = f();
    ts.push(typeof r === 'number' ? r : performance.now() - t0);
  }
  ts.sort((a, b) => a - b);
  return ts[Math.floor(n / 2)];
}

for (let i = 0; i < 20; i++) {
  JSON.parse(patchText);
  applyPatch(target, ops);
}

console.log('parse cached   ', med(() => JSON.parse(patchText)).toFixed(4));
console.log('parse freshjoin', med(() => JSON.parse(chunks.join(''))).toFixed(4));
console.log('apply          ', med(() => applyPatch(target, ops)).toFixed(4));
console.log('join           ', med(() => chunks.join('')).toFixed(4));
console.log('parse+apply    ', med(() => applyPatch(target, JSON.parse(patchText))).toFixed(4));
console.log(
  'stream 1-chunk ',
  med(() => {
    const s = new JsonPatchStream(target);
    s.write(patchText);
    s.end();
  }).toFixed(4)
);
console.log(
  'stream 64-chunk',
  med(() => {
    const s = new JsonPatchStream(target);
    for (const c of chunks) s.write(c);
    s.end();
  }).toFixed(4)
);
console.log(
  'end only       ',
  med(() => {
    const s = new JsonPatchStream(target);
    for (const c of chunks) s.write(c);
    const t0 = performance.now();
    s.end();
    return performance.now() - t0;
  }, 51).toFixed(4)
);
