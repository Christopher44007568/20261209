# json-patch-stream

Streaming JSON Patch (RFC 6902) applier. Accepts a patch document in
arbitrarily chunked writes and applies it to a target document with
whole-buffer semantics.

## Usage

```js
const { JsonPatchStream, applyPatchChunks } = require('./src');

const stream = new JsonPatchStream(targetDocument);
for (const chunk of incomingChunks) stream.write(chunk); // string or Buffer
const result = stream.end(); // the fully patched document

// one-shot helper
const result2 = applyPatchChunks(targetDocument, chunks);
```

## Guarantees

- **No half-patched documents.** The target is cloned internally and the
  patch is parsed and applied exactly once, at `end()`, after the complete
  patch has arrived. There is no accessor for intermediate state; on any
  error the working copy is discarded and the caller's target is untouched.
- **Whole-buffer equivalence.** The result is
  `applyPatch(target, JSON.parse(allBytes))` by construction — identical to
  parsing and applying the patch in one piece.
- **Stable error paths.** Parsing happens once on the full byte stream, so
  error type (`JsonPatchStreamError` for framing/syntax,
  `JsonPatchApplyError` for failed operations, with `opIndex`/`path`) and
  message cannot depend on chunk boundaries. The test suite asserts
  identical failures for chunk sizes 1..N across inputs.
- **Throughput.** The hot path is one `join` + one `JSON.parse` + one apply
  pass — parser throughput plus apply, with no per-chunk rescanning. The
  apply core walks JSON Pointers in place (no segment arrays, in-place
  array-index parsing, zero per-op allocations).

## Benchmark

```
npm run bench        # writes artifacts/benchmark.json
BENCH_ROUNDS=201 node bench/benchmark.js
```

SLO: streamed application throughput >= 70% of `JSON.parse` throughput on
the gated scenarios `rich-adds@64` and `rich-adds@4096` (chunk sizes 64 and
4096 bytes). Each scenario verifies the streamed result equals whole-buffer
application before timing; rounds are interleaved (parse, stream) so both
paths see identical machine conditions. Latest run: see
`artifacts/benchmark.json` (`overallPass: true`).

## Tests

```
npm test
```

Covers result equivalence across chunkings, atomicity (frozen targets,
no mutation, no partial exposure), error stability across chunkings,
truncated/garbage input, root-level operations, and stream misuse.
