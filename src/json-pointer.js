'use strict';

// RFC 6901 JSON Pointer resolution + RFC 6902 operation application.
//
// All apply errors are raised as JsonPatchApplyError with a stable shape
// ({ opIndex, path, pointer, reason }) so callers see identical failures
// regardless of how the patch bytes were chunked.
//
// The hot path walks pointer strings in place: no segment arrays are
// allocated, array indices are parsed directly from the pointer characters,
// and object keys are only sliced out of the pointer when actually needed.

class JsonPatchApplyError extends Error {
  constructor(reason, opIndex, path, pointer) {
    super(
      `patch op ${opIndex} (${path}): ${reason}` +
        (pointer !== undefined ? ` at pointer ${JSON.stringify(pointer)}` : '')
    );
    this.name = 'JsonPatchApplyError';
    this.code = 'ERR_JSON_PATCH_APPLY';
    this.reason = reason;
    this.opIndex = opIndex;
    this.path = path;
    this.pointer = pointer;
  }
}

function fail(reason, opIndex, path, pointer) {
  throw new JsonPatchApplyError(reason, opIndex, path, pointer);
}

function checkPointer(pointer, opIndex, path) {
  if (typeof pointer !== 'string') {
    fail('pointer must be a string', opIndex, path);
  }
  if (pointer.length !== 0 && pointer.charCodeAt(0) !== 47 /* / */) {
    fail('pointer must be empty or start with "/"', opIndex, path, pointer);
  }
}

// Unescape one ~-sequence-bearing segment. Only called when the segment
// actually contains '~', so the common case costs nothing.
function unescapeSegment(segment) {
  return segment.replace(/~1/g, '/').replace(/~0/g, '~');
}

// Parse a decimal array index directly from pointer[start..end).
// Returns -1 when the segment is not a canonical non-negative index.
function parseArrayIndex(pointer, start, end) {
  if (start === end) return -1;
  if (end - start > 1 && pointer.charCodeAt(start) === 48) return -1; // leading zero
  let value = 0;
  for (let i = start; i < end; i++) {
    const c = pointer.charCodeAt(i) - 48;
    if (c < 0 || c > 9) return -1;
    value = value * 10 + c;
    if (value > 9007199254740991) return -1;
  }
  return value;
}

// Descend one step into `node` using the segment pointer[segStart..segEnd).
// `tilde` tells whether the segment contains '~' and needs unescaping.
function descend(node, pointer, segStart, segEnd, tilde, opIndex, path) {
  if (Array.isArray(node)) {
    const idx = parseArrayIndex(pointer, segStart, segEnd);
    if (idx < 0) {
      fail(`invalid array index ${JSON.stringify(pointer.slice(segStart, segEnd))}`, opIndex, path, pointer);
    }
    if (idx >= node.length) {
      fail(`array index ${idx} out of bounds`, opIndex, path, pointer);
    }
    return node[idx];
  }
  if (node !== null && typeof node === 'object') {
    let key = pointer.slice(segStart, segEnd);
    if (tilde) key = unescapeSegment(key);
    if (!Object.prototype.hasOwnProperty.call(node, key)) {
      fail(`missing object member ${JSON.stringify(key)}`, opIndex, path, pointer);
    }
    return node[key];
  }
  fail(`cannot traverse into ${node === null ? 'null' : typeof node}`, opIndex, path, pointer);
}

// Resolve the value at `pointer`. An empty pointer resolves to the root.
function getByPointer(root, pointer, opIndex, path) {
  checkPointer(pointer, opIndex, path);
  const len = pointer.length;
  if (len === 0) return root;
  let node = root;
  let segStart = 1;
  let tilde = false;
  for (let i = 1; i < len; i++) {
    const c = pointer.charCodeAt(i);
    if (c === 47 /* / */) {
      node = descend(node, pointer, segStart, i, tilde, opIndex, path);
      segStart = i + 1;
      tilde = false;
    } else if (c === 126 /* ~ */) {
      tilde = true;
    }
  }
  return descend(node, pointer, segStart, len, tilde, opIndex, path);
}

// Reused result slot for parentOfPointer; callers consume it immediately,
// before any nested pointer resolution, so no per-op allocation is needed.
const _resolve = { parent: null, key: null, keyStart: 0 };

// Resolve the parent of `pointer`'s target plus the final segment as a key.
// Only valid for non-empty pointers. Returns the shared _resolve object.
function parentOfPointer(root, pointer, opIndex, path) {
  const len = pointer.length;
  let node = root;
  let segStart = 1;
  let tilde = false;
  for (let i = 1; i < len; i++) {
    const c = pointer.charCodeAt(i);
    if (c === 47 /* / */) {
      node = descend(node, pointer, segStart, i, tilde, opIndex, path);
      segStart = i + 1;
      tilde = false;
    } else if (c === 126 /* ~ */) {
      tilde = true;
    }
  }
  let key = pointer.slice(segStart, len);
  if (tilde) key = unescapeSegment(key);
  _resolve.parent = node;
  _resolve.key = key;
  _resolve.keyStart = segStart;
  return _resolve;
}

function deepClone(value) {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) {
    const out = new Array(value.length);
    for (let i = 0; i < value.length; i++) out[i] = deepClone(value[i]);
    return out;
  }
  const out = {};
  for (const k of Object.keys(value)) out[k] = deepClone(value[k]);
  return out;
}

function deepEqual(a, b) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  const aArr = Array.isArray(a);
  if (aArr !== Array.isArray(b)) return false;
  if (aArr) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (!deepEqual(a[i], b[i])) return false;
    return true;
  }
  const ka = Object.keys(a);
  const kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  for (const k of ka) {
    if (!Object.prototype.hasOwnProperty.call(b, k)) return false;
    if (!deepEqual(a[k], b[k])) return false;
  }
  return true;
}

const ROOT_REMOVED = Symbol('root-removed');

// The op handlers mutate the working document in place and return the
// (possibly replaced) document root. ROOT_REMOVED signals root removal.

function opAdd(root, pointer, value, opIndex) {
  if (pointer.length === 0) return value;
  const { parent, key, keyStart } = parentOfPointer(root, pointer, opIndex, 'add');
  if (Array.isArray(parent)) {
    if (key === '-') {
      parent.push(value);
    } else {
      const idx = parseArrayIndex(pointer, keyStart, pointer.length);
      if (idx < 0) fail(`invalid array index ${JSON.stringify(key)}`, opIndex, 'add', pointer);
      if (idx > parent.length) fail(`array index ${idx} out of bounds`, opIndex, 'add', pointer);
      parent.splice(idx, 0, value);
    }
    return root;
  }
  if (parent !== null && typeof parent === 'object') {
    parent[key] = value;
    return root;
  }
  fail(`cannot add into ${parent === null ? 'null' : typeof parent}`, opIndex, 'add', pointer);
}

function opRemove(root, pointer, opIndex, path) {
  if (pointer.length === 0) return ROOT_REMOVED;
  const { parent, key, keyStart } = parentOfPointer(root, pointer, opIndex, path);
  if (Array.isArray(parent)) {
    const idx = parseArrayIndex(pointer, keyStart, pointer.length);
    if (idx < 0) fail(`invalid array index ${JSON.stringify(key)}`, opIndex, path, pointer);
    if (idx >= parent.length) fail(`array index ${idx} out of bounds`, opIndex, path, pointer);
    parent.splice(idx, 1);
    return root;
  }
  if (parent !== null && typeof parent === 'object') {
    if (!Object.prototype.hasOwnProperty.call(parent, key)) {
      fail(`missing object member ${JSON.stringify(key)}`, opIndex, path, pointer);
    }
    delete parent[key];
    return root;
  }
  fail(`cannot remove from ${parent === null ? 'null' : typeof parent}`, opIndex, path, pointer);
}

function opReplace(root, pointer, value, opIndex) {
  if (pointer.length === 0) return value;
  const { parent, key, keyStart } = parentOfPointer(root, pointer, opIndex, 'replace');
  if (Array.isArray(parent)) {
    const idx = parseArrayIndex(pointer, keyStart, pointer.length);
    if (idx < 0) fail(`invalid array index ${JSON.stringify(key)}`, opIndex, 'replace', pointer);
    if (idx >= parent.length) fail(`array index ${idx} out of bounds`, opIndex, 'replace', pointer);
    parent[idx] = value;
    return root;
  }
  if (parent !== null && typeof parent === 'object') {
    if (!Object.prototype.hasOwnProperty.call(parent, key)) {
      fail(`missing object member ${JSON.stringify(key)}`, opIndex, 'replace', pointer);
    }
    parent[key] = value;
    return root;
  }
  fail(`cannot replace in ${parent === null ? 'null' : typeof parent}`, opIndex, 'replace', pointer);
}

// Apply one parsed operation object to the working document.
// Returns the (possibly replaced) document root, or ROOT_REMOVED.
function applyOperation(doc, op, opIndex) {
  if (op === null || typeof op !== 'object' || Array.isArray(op)) {
    fail('operation must be an object', opIndex, undefined);
  }
  const name = op.op;
  const path = op.path;
  switch (name) {
    case 'add':
      if (!('value' in op)) fail('add requires "value"', opIndex, name, path);
      checkPointer(path, opIndex, name);
      return opAdd(doc, path, op.value, opIndex);
    case 'remove':
      checkPointer(path, opIndex, name);
      return opRemove(doc, path, opIndex, name);
    case 'replace':
      if (!('value' in op)) fail('replace requires "value"', opIndex, name, path);
      checkPointer(path, opIndex, name);
      return opReplace(doc, path, op.value, opIndex);
    case 'move': {
      const from = op.from;
      checkPointer(from, opIndex, name);
      checkPointer(path, opIndex, name);
      // RFC 6902: the "from" location MUST NOT be moved into one of its children.
      if (
        path.length > from.length &&
        path.charCodeAt(from.length) === 47 &&
        path.startsWith(from)
      ) {
        fail('cannot move a location into one of its children', opIndex, name, path);
      }
      const value = getByPointer(doc, from, opIndex, name);
      const afterRemove = opRemove(doc, from, opIndex, name);
      const base = afterRemove === ROOT_REMOVED ? undefined : afterRemove;
      if (path.length === 0) return value;
      return opAdd(base, path, value, opIndex);
    }
    case 'copy': {
      const from = op.from;
      checkPointer(from, opIndex, name);
      checkPointer(path, opIndex, name);
      const value = deepClone(getByPointer(doc, from, opIndex, name));
      if (path.length === 0) return value;
      return opAdd(doc, path, value, opIndex);
    }
    case 'test': {
      if (!('value' in op)) fail('test requires "value"', opIndex, name, path);
      checkPointer(path, opIndex, name);
      const actual = getByPointer(doc, path, opIndex, name);
      if (!deepEqual(actual, op.value)) {
        fail('test operation failed: values differ', opIndex, name, path);
      }
      return doc;
    }
    default:
      if (typeof name !== 'string') fail('operation is missing "op"', opIndex, undefined);
      fail(`unknown op ${JSON.stringify(name)}`, opIndex, name);
  }
}

// Apply a fully parsed patch array to a document, returning a new document.
// The input document is never mutated.
function applyPatch(document, ops) {
  if (!Array.isArray(ops)) {
    fail('patch must be an array of operations', -1, undefined);
  }
  let doc = deepClone(document);
  for (let i = 0; i < ops.length; i++) {
    const out = applyOperation(doc, ops[i], i);
    doc = out === ROOT_REMOVED ? undefined : out;
  }
  return doc;
}

// Parse an RFC 6901 pointer into an array of unescaped segments.
// Kept for API consumers; the apply hot path walks pointers in place.
function parsePointer(pointer, opIndex, path) {
  checkPointer(pointer, opIndex === undefined ? -1 : opIndex, path);
  if (pointer === '') return [];
  const parts = pointer.split('/');
  const segments = new Array(parts.length - 1);
  for (let i = 1; i < parts.length; i++) {
    segments[i - 1] = parts[i].indexOf('~') === -1 ? parts[i] : unescapeSegment(parts[i]);
  }
  return segments;
}

module.exports = {
  JsonPatchApplyError,
  parsePointer,
  applyOperation,
  applyPatch,
  deepClone,
  deepEqual,
  ROOT_REMOVED,
};
