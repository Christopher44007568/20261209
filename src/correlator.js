import { performance } from 'node:perf_hooks';
import {
  CorrelatorCapacityError,
  CorrelatorClosedError,
  DuplicatePendingIdError,
  DuplicateResponseError,
  InvalidJsonRpcMessageError,
  JsonRpcCorrelatorError,
  RequestTimeoutError,
  UnknownResponseError
} from './errors.js';

const DEFAULT_TIMEOUT_POLICY = 'ignore';

export function isValidJsonRpcId(id) {
  if (id === null) return true;
  if (typeof id === 'string') return true;
  return typeof id === 'number' && Number.isFinite(id);
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function normalizeRequest(request) {
  if (!isPlainObject(request)) {
    throw new InvalidJsonRpcMessageError('JSON-RPC request must be a plain object');
  }
  if (!Object.prototype.hasOwnProperty.call(request, 'id') || !isValidJsonRpcId(request.id)) {
    throw new InvalidJsonRpcMessageError('JSON-RPC request id must be a string, finite number, or null', {
      id: request.id
    });
  }
  if (request.jsonrpc !== undefined && request.jsonrpc !== '2.0') {
    throw new InvalidJsonRpcMessageError('JSON-RPC jsonrpc member must be "2.0" when present');
  }
  if (request.method !== undefined && typeof request.method !== 'string') {
    throw new InvalidJsonRpcMessageError('JSON-RPC request method must be a string when present');
  }
  return request;
}

export function normalizeResponse(response) {
  if (!isPlainObject(response)) {
    throw new InvalidJsonRpcMessageError('JSON-RPC response must be a plain object');
  }
  if (!Object.prototype.hasOwnProperty.call(response, 'id') || !isValidJsonRpcId(response.id)) {
    throw new InvalidJsonRpcMessageError('JSON-RPC response id must be a string, finite number, or null', {
      id: response.id
    });
  }
  if (response.jsonrpc !== undefined && response.jsonrpc !== '2.0') {
    throw new InvalidJsonRpcMessageError('JSON-RPC jsonrpc member must be "2.0" when present');
  }
  const hasResult = Object.prototype.hasOwnProperty.call(response, 'result');
  const hasError = Object.prototype.hasOwnProperty.call(response, 'error');
  if (hasResult && hasError) {
    throw new InvalidJsonRpcMessageError('JSON-RPC response cannot contain both result and error', {
      id: response.id
    });
  }
  if (hasError && (!isPlainObject(response.error) ||
      typeof response.error.code !== 'number' ||
      typeof response.error.message !== 'string')) {
    throw new InvalidJsonRpcMessageError('JSON-RPC error must contain numeric code and string message', {
      id: response.id
    });
  }
  return response;
}

export function isJsonRpcResponse(message) {
  return isPlainObject(message) &&
    Object.prototype.hasOwnProperty.call(message, 'id') &&
    isValidJsonRpcId(message.id) &&
    (Object.prototype.hasOwnProperty.call(message, 'result') ||
      Object.prototype.hasOwnProperty.call(message, 'error'));
}

export class CorrelationHandle {
  constructor(correlator, entry) {
    this._correlator = correlator;
    this.id = entry.id;
    this.request = entry.request;
    this.promise = entry.promise;
    this.createdAt = entry.createdAt;
  }

  get settled() {
    return this._correlator.isHandleSettled(this.id);
  }

  cancel(reason) {
    return this._correlator.cancel(this.id, reason);
  }

  then(onFulfilled, onRejected) {
    return this.promise.then(onFulfilled, onRejected);
  }

  catch(onRejected) {
    return this.promise.catch(onRejected);
  }

  finally(onFinally) {
    return this.promise.finally(onFinally);
  }
}

export class JsonRpcCorrelator {
  constructor(options = {}) {
    this._options = {
      timeoutMs: normalizeTimeout(options.timeoutMs ?? 0),
      maxPending: options.maxPending ?? Number.MAX_SAFE_INTEGER,
      duplicatePolicy: options.duplicatePolicy ?? DEFAULT_TIMEOUT_POLICY,
      unknownPolicy: options.unknownPolicy ?? DEFAULT_TIMEOUT_POLICY,
      duplicateCacheSize: options.duplicateCacheSize ?? 1024,
      validateMessages: options.validateMessages ?? true,
      onMatched: options.onMatched ?? null,
      onDuplicate: options.onDuplicate ?? null,
      onUnknown: options.onUnknown ?? null,
      onTimeout: options.onTimeout ?? null,
      onCancel: options.onCancel ?? null
    };
    if (!Number.isFinite(this._options.maxPending) || this._options.maxPending < 1) {
      throw new InvalidJsonRpcMessageError('maxPending must be a positive finite number');
    }
    if (!['ignore', 'throw'].includes(this._options.duplicatePolicy)) {
      throw new InvalidJsonRpcMessageError('duplicatePolicy must be "ignore" or "throw"');
    }
    if (!['ignore', 'throw'].includes(this._options.unknownPolicy)) {
      throw new InvalidJsonRpcMessageError('unknownPolicy must be "ignore" or "throw"');
    }
    if (!Number.isInteger(this._options.duplicateCacheSize) || this._options.duplicateCacheSize < 0) {
      throw new InvalidJsonRpcMessageError('duplicateCacheSize must be a non-negative integer');
    }
    this._pending = new Map();
    this._completedIds = new Map();
    this._closed = false;
    this._maxPendingSeen = 0;
    this._stats = {
      registered: 0,
      matched: 0,
      duplicateResponses: 0,
      unknownResponses: 0,
      invalidResponses: 0,
      timeouts: 0,
      cancelled: 0
    };
  }

  get pendingCount() {
    return this._pending.size;
  }

  get closed() {
    return this._closed;
  }

  get stats() {
    return {
      ...this._stats,
      pending: this._pending.size,
      maxPendingSeen: this._maxPendingSeen
    };
  }

  has(id) {
    return this._pending.has(id);
  }

  isHandleSettled(id) {
    return !this._pending.has(id);
  }

  track(request, options = {}) {
    if (this._closed) throw new CorrelatorClosedError();
    const normalizedRequest = normalizeRequest(request);
    return this._createEntry(normalizedRequest, options);
  }

  register(request, options = {}) {
    return this.track(request, options).promise;
  }

  trackBatch(requests, options = {}) {
    const messages = Array.from(requests);
    const prepared = [];
    const batchIds = new Set();
    let requestCount = 0;

    for (const message of messages) {
      if (!isPlainObject(message) || !Object.prototype.hasOwnProperty.call(message, 'id')) {
        prepared.push({ kind: 'notification', message });
        continue;
      }
      const request = normalizeRequest(message);
      if (this._pending.has(request.id) || batchIds.has(request.id)) {
        throw new DuplicatePendingIdError(request.id);
      }
      if (this._pending.size + requestCount >= this._options.maxPending) {
        throw new CorrelatorCapacityError(this._options.maxPending);
      }
      batchIds.add(request.id);
      requestCount += 1;
      prepared.push({ kind: 'request', request });
    }

    return prepared.map((item) => {
      if (item.kind === 'notification') return null;
      return this._createEntry(item.request, options);
    });
  }

  registerBatch(requests, options = {}) {
    return this.trackBatch(requests, options).map((handle) => (handle === null ? null : handle.promise));
  }

  _createEntry(request, options) {
    const id = request.id;
    if (this._pending.has(id)) throw new DuplicatePendingIdError(id);
    if (this._pending.size >= this._options.maxPending) {
      throw new CorrelatorCapacityError(this._options.maxPending);
    }

    const timeoutMs = normalizeTimeout(options.timeoutMs ?? this._options.timeoutMs);
    let resolvePromise;
    let rejectPromise;
    const promise = new Promise((resolve, reject) => {
      resolvePromise = resolve;
      rejectPromise = reject;
    });
    const entry = {
      id,
      request,
      promise,
      resolve: resolvePromise,
      reject: rejectPromise,
      createdAt: nowMs(),
      timeoutMs,
      timer: null,
      signal: options.signal ?? null,
      abortListener: null,
      settled: false
    };

    this._pending.set(id, entry);
    this._completedIds.delete(id);
    this._stats.registered += 1;
    if (this._pending.size > this._maxPendingSeen) this._maxPendingSeen = this._pending.size;

    if (timeoutMs > 0) {
      entry.timer = setTimeout(() => this._timeoutEntry(entry), timeoutMs);
      if (typeof entry.timer.unref === 'function') entry.timer.unref();
    }

    if (entry.signal) {
      if (entry.signal.aborted) {
        this._cancelEntry(entry, entry.signal.reason);
      } else {
        entry.abortListener = () => this._cancelEntry(entry, entry.signal.reason);
        entry.signal.addEventListener('abort', entry.abortListener, { once: true });
      }
    }

    return new CorrelationHandle(this, entry);
  }

  feed(message) {
    if (Array.isArray(message)) {
      const batchIds = new Set();
      return message.map((item) => this._feedItem(item, batchIds));
    }
    return [this._feedItem(message, new Set())];
  }

  handleResponse(response) {
    return this._matchResponse(this._normalizeIncoming(response));
  }

  feedJson(text) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (cause) {
      throw new InvalidJsonRpcMessageError('Invalid JSON in JSON-RPC message', { cause });
    }
    return this.feed(parsed);
  }

  cancel(id, reason) {
    const entry = this._pending.get(id);
    if (!entry) return false;
    this._cancelEntry(entry, reason);
    return true;
  }

  close(reason) {
    if (this._closed) return { closed: true, cancelled: 0 };
    this._closed = true;
    const entries = [...this._pending.values()];
    for (const entry of entries) {
      this._cancelEntry(entry, reason ?? new CorrelatorClosedError());
    }
    return { closed: true, cancelled: entries.length };
  }

  _feedItem(message, batchIds) {
    if (!isJsonRpcResponse(message)) {
      return Object.freeze({ status: 'ignored', reason: 'not-a-response', message });
    }
    const response = this._normalizeIncoming(message);
    if (batchIds.has(response.id)) {
      return this._handleDuplicate(response, 'duplicate-in-batch');
    }
    batchIds.add(response.id);
    return this._matchResponse(response);
  }

  _normalizeIncoming(message) {
    if (this._options.validateMessages) return normalizeResponse(message);
    if (!isPlainObject(message) ||
        !Object.prototype.hasOwnProperty.call(message, 'id') ||
        !isValidJsonRpcId(message.id)) {
      throw new InvalidJsonRpcMessageError('JSON-RPC response id must be a string, finite number, or null');
    }
    return message;
  }

  _matchResponse(response) {
    const entry = this._pending.get(response.id);
    if (!entry) return this._handleUnknown(response);
    return this._settleMatched(entry, response);
  }

  _settleMatched(entry, response) {
    entry.settled = true;
    this._pending.delete(entry.id);
    this._clearEntryTimers(entry);

    const latencyMs = Math.max(0, nowMs() - entry.createdAt);
    this._stats.matched += 1;
    this._rememberCompletedId(entry.id);

    const outcome = Object.freeze({
      status: 'matched',
      id: entry.id,
      response,
      request: entry.request,
      latencyMs
    });
    entry.resolve(response);
    this._emit(this._options.onMatched, outcome);
    return outcome;
  }

  _handleUnknown(response) {
    if (this._completedIds.has(response.id)) {
      return this._handleDuplicate(response, 'duplicate-after-completion');
    }

    this._stats.unknownResponses += 1;
    const outcome = Object.freeze({ status: 'unknown', id: response.id, response });
    this._emit(this._options.onUnknown, outcome);
    if (this._options.unknownPolicy === 'throw') {
      throw new UnknownResponseError(response.id);
    }
    return outcome;
  }

  _rememberCompletedId(id) {
    const cacheSize = this._options.duplicateCacheSize;
    if (cacheSize === 0) return;
    if (this._completedIds.has(id)) this._completedIds.delete(id);
    this._completedIds.set(id, true);
    while (this._completedIds.size > cacheSize) {
      const oldestId = this._completedIds.keys().next().value;
      this._completedIds.delete(oldestId);
    }
  }

  _handleDuplicate(response, reason) {
    this._stats.duplicateResponses += 1;
    const outcome = Object.freeze({ status: 'duplicate', id: response.id, response, reason });
    this._emit(this._options.onDuplicate, outcome);
    if (this._options.duplicatePolicy === 'throw') {
      throw new DuplicateResponseError(response.id);
    }
    return outcome;
  }

  _timeoutEntry(entry) {
    if (entry.settled) return;
    entry.settled = true;
    this._pending.delete(entry.id);
    this._clearEntryTimers(entry);
    this._stats.timeouts += 1;

    const error = new RequestTimeoutError(entry.id, entry.timeoutMs);
    entry.reject(error);
    this._emit(this._options.onTimeout, {
      id: entry.id,
      request: entry.request,
      timeoutMs: entry.timeoutMs,
      error
    });
  }

  _cancelEntry(entry, reason) {
    if (entry.settled) return;
    entry.settled = true;
    this._pending.delete(entry.id);
    this._clearEntryTimers(entry);
    this._stats.cancelled += 1;

    const rejection = reason === undefined
      ? new JsonRpcCorrelatorError(
          'ERR_REQUEST_CANCELLED',
          `JSON-RPC request ${String(entry.id)} was cancelled`,
          { id: entry.id }
        )
      : reason;
    entry.reject(rejection);
    this._emit(this._options.onCancel, { id: entry.id, request: entry.request, reason: rejection });
  }

  _clearEntryTimers(entry) {
    if (entry.timer !== null) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }
    if (entry.signal && entry.abortListener) {
      entry.signal.removeEventListener('abort', entry.abortListener);
      entry.abortListener = null;
    }
  }

  _emit(callback, payload) {
    if (typeof callback === 'function') callback(payload);
  }
}

function normalizeTimeout(value) {
  if (value === undefined || value === null) return 0;
  const timeoutMs = Number(value);
  if (!Number.isFinite(timeoutMs) || timeoutMs < 0) {
    throw new InvalidJsonRpcMessageError('timeoutMs must be a non-negative finite number');
  }
  return timeoutMs;
}

function nowMs() {
  return Number(performance.now().toFixed(3));
}
