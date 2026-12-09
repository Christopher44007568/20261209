export function createNumericIdGenerator(start = 1, step = 1) {
  if (!Number.isSafeInteger(start) || start < 0) {
    throw new TypeError('start must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(step) || step <= 0) {
    throw new TypeError('step must be a positive safe integer');
  }
  let next = start;
  return () => {
    const id = next;
    next += step;
    return id;
  };
}

export function createStringIdGenerator(prefix = 'rpc', start = 1) {
  if (typeof prefix !== 'string' || prefix.length === 0) {
    throw new TypeError('prefix must be a non-empty string');
  }
  const numeric = createNumericIdGenerator(start);
  return () => `${prefix}-${numeric()}`;
}

export function createUuidLikeIdGenerator() {
  let sequence = 0;
  return () => {
    sequence += 1;
    const random = globalThis.crypto?.randomUUID?.() ??
      `${Date.now().toString(16)}-${sequence.toString(16)}-${Math.random().toString(16).slice(2)}`;
    return random;
  };
}
