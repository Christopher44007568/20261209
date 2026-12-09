'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {
  JsonPatchStream,
  JsonPatchStreamError,
  JsonPatchApplyError,
  applyPatch,
  applyPatchChunks,
} = require('../src');

function chunkString(text, size) {
  const chunks = [];
  for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size));
  return chunks;
}

// Every chunking of the same bytes must produce the same outcome.
function forEachChunking(text, fn) {
  for (const size of [1, 2, 3, 7, 64, 4096, text.length]) {
    fn(chunkString(text, size), size);
  }
}

const TARGET = {
  foo: ['bar', 'baz'],
  nested: { a: 1, b: { c: [1, 2, 3] } },
  'til~de': { 'sla/sh': true },
  num: 42,
};

const PATCH_OPS = [
  { op: 'add', path: '/foo/-', value: 'qux' },
  { op: 'replace', path: '/nested/a', value: 99 },
  { op: 'add', path: '/nested/b/c/1', value: 1.5 },
  { op: 'remove', path: '/foo/0' },
  { op: 'copy', from: '/nested/b', path: '/copied' },
  { op: 'move', from: '/num', path: '/movedNum' },
  { op: 'test', path: '/nested/a', value: 99 },
  { op: 'add', path: '/til~0de/sla~1sh', value: null },
  { op: 'add', path: '/deep', value: { x: [1, { y: 'z' }], w: { '': [true, false] } } },
];

test('streamed result equals whole-buffer application', () => {
  const text = JSON.stringify(PATCH_OPS);
  const expected = applyPatch(TARGET, JSON.parse(text));
  forEachChunking(text, (chunks, size) => {
    const got = applyPatchChunks(TARGET, chunks);
    assert.deepEqual(got, expected, `chunk size ${size}`);
  });
});

test('pretty-printed patch with whitespace and escapes streams identically', () => {
  const text = JSON.stringify(PATCH_OPS, null, 2);
  const expected = applyPatch(TARGET, PATCH_OPS);
  forEachChunking(text, (chunks, size) => {
    assert.deepEqual(applyPatchChunks(TARGET, chunks), expected, `chunk size ${size}`);
  });
});

test('strings containing braces, brackets and quotes do not fool the scanner', () => {
  const ops = [
    { op: 'add', path: '/a', value: '}{][","\\' },
    { op: 'add', path: '/b', value: { '}{': ['["', ']"]'] } },
    { op: 'add', path: '/c', value: '́😀 emoji and é' },
  ];
  const text = JSON.stringify(ops);
  const expected = applyPatch({}, ops);
  forEachChunking(text, (chunks, size) => {
    assert.deepEqual(applyPatchChunks({}, chunks), expected, `chunk size ${size}`);
  });
});

function deepFreezeClone(value) {
  const clone = JSON.parse(JSON.stringify(value));
  (function freeze(node) {
    if (node && typeof node === 'object') {
      for (const k of Object.keys(node)) freeze(node[k]);
      Object.freeze(node);
    }
  })(clone);
  return clone;
}

test('target document is never mutated and never exposed half-patched', () => {
  const target = deepFreezeClone(TARGET);
  const stream = new JsonPatchStream(target);
  const text = JSON.stringify(PATCH_OPS);
  const half = Math.floor(text.length / 2);
  stream.write(text.slice(0, half));
  // Mid-stream there is no accessor for the working document at all.
  assert.equal(stream.finished, false);
  assert.deepEqual(target, deepFreezeClone(TARGET));
  stream.write(text.slice(half));
  const result = stream.end();
  assert.deepEqual(target, deepFreezeClone(TARGET));
  assert.deepEqual(result, applyPatch(TARGET, PATCH_OPS));
  // Mutating the result must not affect the caller's target.
  result.nested.a = 'changed';
  assert.equal(target.nested.a, 1);
});

test('root-level operations: replace root, remove root, add after remove', () => {
  assert.deepEqual(applyPatchChunks({ a: 1 }, [JSON.stringify([{ op: 'replace', path: '', value: [1, 2] }])]), [1, 2]);
  assert.deepEqual(
    applyPatchChunks({ a: 1 }, [JSON.stringify([{ op: 'remove', path: '' }, { op: 'add', path: '', value: { b: 2 } }])]),
    { b: 2 }
  );
  assert.deepEqual(applyPatchChunks({ a: 1 }, [JSON.stringify([{ op: 'test', path: '/a', value: 1 }])]), { a: 1 });
});

test('apply errors are identical for every chunking', () => {
  const failing = JSON.stringify([
    { op: 'add', path: '/ok', value: 1 },
    { op: 'remove', path: '/missing/deep' },
    { op: 'add', path: '/never', value: 2 },
  ]);
  let reference;
  forEachChunking(failing, (chunks, size) => {
    let captured;
    const stream = new JsonPatchStream(TARGET);
    try {
      for (const c of chunks) stream.write(c);
      stream.end();
    } catch (err) {
      captured = err;
    }
    assert.ok(captured instanceof JsonPatchApplyError, `chunk size ${size}`);
    assert.equal(captured.opIndex, 1);
    if (reference === undefined) reference = captured.message;
    assert.equal(captured.message, reference, `chunk size ${size}`);
    // After failure the stream stays failed and the target is untouched.
    assert.throws(() => stream.write(' '), (e) => e === captured);
    assert.throws(() => stream.end(), (e) => e === captured);
    assert.equal(TARGET.nested.a, 1);
  });
});

test('syntax errors are identical for every chunking', () => {
  const bad = '[{"op":"add","path":"/a","value":1}, {"op":"add", broken]';
  let reference;
  forEachChunking(bad, (chunks, size) => {
    let captured;
    try {
      applyPatchChunks({}, chunks);
    } catch (err) {
      captured = err;
    }
    assert.ok(captured instanceof JsonPatchStreamError, `chunk size ${size}`);
    if (reference === undefined) reference = captured.message;
    assert.equal(captured.message, reference, `chunk size ${size}`);
  });
});

test('truncated streams and trailing garbage fail cleanly', () => {
  assert.throws(() => applyPatchChunks({}, ['[{"op":"add","path":"/a","value":1}']), JsonPatchStreamError);
  assert.throws(() => applyPatchChunks({}, ['']), JsonPatchStreamError);
  assert.throws(() => applyPatchChunks({}, ['{}']), JsonPatchStreamError);
  assert.throws(() => applyPatchChunks({}, ['[] x']), JsonPatchStreamError);
  assert.throws(() => applyPatchChunks({}, ['[1]']), JsonPatchApplyError);
  assert.deepEqual(applyPatchChunks({}, ['[]']), {});
});

test('empty and whitespace-only chunks are harmless', () => {
  const stream = new JsonPatchStream({ a: 1 });
  stream.write('');
  stream.write('  \n\t');
  stream.write('  ');
  assert.throws(() => stream.end(), JsonPatchStreamError); // never saw '['
});

test('test-op failure aborts before later ops and reports op index', () => {
  const ops = [
    { op: 'test', path: '/a', value: 2 },
    { op: 'add', path: '/b', value: 1 },
  ];
  assert.throws(
    () => applyPatchChunks({ a: 1 }, chunkString(JSON.stringify(ops), 5)),
    (err) => err instanceof JsonPatchApplyError && err.opIndex === 0
  );
});

test('move into own descendant is rejected', () => {
  const ops = [{ op: 'move', from: '/a', path: '/a/b' }];
  assert.throws(() => applyPatchChunks({ a: { b: 1 } }, [JSON.stringify(ops)]), JsonPatchApplyError);
});

test('write after end and double end are rejected', () => {
  const stream = new JsonPatchStream({});
  stream.write('[]');
  stream.end();
  assert.throws(() => stream.write('[]'), JsonPatchStreamError);
  assert.throws(() => stream.end(), JsonPatchStreamError);
});
