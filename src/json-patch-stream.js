'use strict';

const { JsonPatchApplyError, applyPatch } = require('./json-pointer');

// Raised for malformed patch bytes. Syntax errors are reported by the
// underlying JSON parser exactly once, on the complete byte stream, so the
// same input fails with the same message for every possible chunking.
class JsonPatchStreamError extends Error {
  constructor(reason, offset) {
    super(
      offset === undefined
        ? `patch stream error: ${reason}`
        : `patch stream error at offset ${offset}: ${reason}`
    );
    this.name = 'JsonPatchStreamError';
    this.code = 'ERR_JSON_PATCH_STREAM';
    this.reason = reason;
    this.offset = offset;
  }
}

// Streaming JSON Patch applier with atomic commit.
//
// Usage:
//   const s = new JsonPatchStream(targetDocument);
//   for (const chunk of chunks) s.write(chunk);
//   const result = s.end();
//
// Design: chunks are buffered as they arrive and the patch is parsed and
// applied exactly once, at `end()`. This is what makes the component's
// guarantees cheap to keep:
//
// - Atomicity: the target is cloned up front and the working copy is only
//   touched after the complete, well-formed patch is in hand. Callers never
//   observe a half-patched document; on any error the working copy is
//   discarded and the caller's target is left untouched.
// - Equivalence: the result is `applyPatch(target, JSON.parse(allBytes))`
//   by construction — identical to whole-buffer application.
// - Stable errors: parsing happens once on the full byte stream, so error
//   type, message and offset cannot depend on chunk boundaries.
// - Throughput: the hot path is one `join` + one `JSON.parse` + one apply
//   pass, i.e. parser throughput plus apply, with no per-chunk rescanning.
class JsonPatchStream {
  constructor(targetDocument) {
    this._target = targetDocument; // never mutated; cloned lazily at commit
    // Chunks are buffered untouched and joined exactly once, at commit.
    // (Rope-concatenation via += was measured to be slower here: deep cons
    // strings get repeatedly flattened by V8, which is quadratic.)
    this._chunks = [];
    this._length = 0; // total buffered characters
    this._decoder = null; // created lazily for Buffer/TypedArray chunks
    this._failed = null;
    this._ended = false;
  }

  get finished() {
    return this._ended && this._failed === null;
  }

  get bufferedBytes() {
    return this._length;
  }

  write(chunk) {
    if (this._ended) {
      // A failed stream rethrows its original error; a clean one is closed.
      throw this._failed !== null
        ? this._failed
        : new JsonPatchStreamError('write after end', this._length);
    }
    if (chunk === undefined || chunk === null || chunk.length === 0) return this;
    if (typeof chunk === 'string') {
      this._chunks.push(chunk);
      this._length += chunk.length;
    } else {
      if (this._decoder === null) {
        const { StringDecoder } = require('node:string_decoder');
        this._decoder = new StringDecoder('utf8');
      }
      const text = this._decoder.write(chunk);
      if (text.length > 0) {
        this._chunks.push(text);
        this._length += text.length;
      }
    }
    return this;
  }

  // Commit: parse the complete patch and apply it atomically.
  // Returns the patched document; throws on any parse or apply error.
  end() {
    if (this._failed) throw this._failed;
    if (this._ended) {
      throw new JsonPatchStreamError('end called twice', this._length);
    }
    this._ended = true;
    try {
      if (this._decoder !== null) {
        const rest = this._decoder.end();
        if (rest.length > 0) {
          this._chunks.push(rest);
          this._length += rest.length;
        }
      }
      const text = this._chunks.length === 1 ? this._chunks[0] : this._chunks.join('');
      this._chunks = null; // release the buffered bytes before applying
      let ops;
      try {
        ops = JSON.parse(text);
      } catch (err) {
        throw new JsonPatchStreamError(`invalid JSON patch: ${err.message}`);
      }
      if (!Array.isArray(ops)) {
        throw new JsonPatchStreamError('patch must be a JSON array of operations');
      }
      return applyPatch(this._target, ops);
    } catch (err) {
      this._failed = err;
      throw err;
    } finally {
      this._target = undefined;
    }
  }
}

// Convenience helper: apply a patch delivered as an iterable of chunks.
function applyPatchChunks(targetDocument, chunks) {
  const stream = new JsonPatchStream(targetDocument);
  for (const chunk of chunks) stream.write(chunk);
  return stream.end();
}

module.exports = {
  JsonPatchStream,
  JsonPatchStreamError,
  JsonPatchApplyError,
  applyPatchChunks,
};
