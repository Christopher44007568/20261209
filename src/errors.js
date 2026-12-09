export class JsonRpcCorrelatorError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.name = 'JsonRpcCorrelatorError';
    this.code = code;
    if (details.id !== undefined) this.id = details.id;
    if (details.cause !== undefined) this.cause = details.cause;
  }

  toJSON() {
    return {
      name: this.name,
      code: this.code,
      message: this.message,
      ...(this.id !== undefined ? { id: this.id } : {})
    };
  }
}

export class InvalidJsonRpcMessageError extends JsonRpcCorrelatorError {
  constructor(message, details = {}) {
    super('ERR_INVALID_JSON_RPC_MESSAGE', message, details);
    this.name = 'InvalidJsonRpcMessageError';
  }
}

export class DuplicatePendingIdError extends JsonRpcCorrelatorError {
  constructor(id) {
    super('ERR_DUPLICATE_PENDING_ID', `JSON-RPC request id is already pending: ${String(id)}`, { id });
    this.name = 'DuplicatePendingIdError';
  }
}

export class DuplicateResponseError extends JsonRpcCorrelatorError {
  constructor(id) {
    super('ERR_DUPLICATE_RESPONSE', `Duplicate JSON-RPC response for id: ${String(id)}`, { id });
    this.name = 'DuplicateResponseError';
  }
}

export class UnknownResponseError extends JsonRpcCorrelatorError {
  constructor(id) {
    super('ERR_UNKNOWN_RESPONSE', `No pending JSON-RPC request for id: ${String(id)}`, { id });
    this.name = 'UnknownResponseError';
  }
}

export class RequestTimeoutError extends JsonRpcCorrelatorError {
  constructor(id, timeoutMs) {
    super('ERR_REQUEST_TIMEOUT', `JSON-RPC request ${String(id)} timed out after ${timeoutMs} ms`, { id });
    this.name = 'RequestTimeoutError';
    this.timeoutMs = timeoutMs;
  }
}

export class CorrelatorClosedError extends JsonRpcCorrelatorError {
  constructor() {
    super('ERR_CORRELATOR_CLOSED', 'JSON-RPC correlator is closed');
    this.name = 'CorrelatorClosedError';
  }
}

export class CorrelatorCapacityError extends JsonRpcCorrelatorError {
  constructor(maxPending) {
    super('ERR_CORRELATOR_CAPACITY', `Pending request capacity exceeded: ${maxPending}`);
    this.name = 'CorrelatorCapacityError';
    this.maxPending = maxPending;
  }
}

export const ERROR_CODES = Object.freeze({
  INVALID_MESSAGE: 'ERR_INVALID_JSON_RPC_MESSAGE',
  DUPLICATE_PENDING_ID: 'ERR_DUPLICATE_PENDING_ID',
  DUPLICATE_RESPONSE: 'ERR_DUPLICATE_RESPONSE',
  UNKNOWN_RESPONSE: 'ERR_UNKNOWN_RESPONSE',
  TIMEOUT: 'ERR_REQUEST_TIMEOUT',
  CLOSED: 'ERR_CORRELATOR_CLOSED',
  CAPACITY: 'ERR_CORRELATOR_CAPACITY'
});
