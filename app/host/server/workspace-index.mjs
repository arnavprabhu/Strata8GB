/**
 * Strata Hybrid Workspace Code & Symbol Index (Tier 1 Retrieval).
 *
 * Indexes workspace source & documentation files into `<dataDir>/memory/workspaces/<hash>.db`
 * (never polluting the user's git tree). Combines:
 *   1. Exact / prefix AST-lite Symbol Graph matching (`symbols` table)
 *   2. Lexical SQLite FTS5 BM25 ranking (`chunks_fts` table)
 *   3. Dense 256-dim Int8 Semantic Vector similarity (`chunks` table)
 * fused via Reciprocal Rank Fusion (RRF) with contextual `File | Scope | Lines` provenance headers.
 *
 * All filesystem scanning, chunking, embedding, and SQLite access run inside a dedicated
 * `node:worker_threads` worker (`workspace-index-worker.mjs`) so the host event loop stays
 * responsive for live SSE streams and concurrent HTTP requests.
 */
import { Worker } from 'node:worker_threads';
import { normalizeWorkspaceKey } from './cognitive-memory.mjs';
export { chunkSourceFile, extractSymbolsAndScopes } from './workspace-index-worker.mjs';

const WORKER_URL = new URL('./workspace-index-worker.mjs', import.meta.url);
const DEFAULT_CLOSE_TIMEOUT_MS = 3000;

export function createWorkspaceIndexManager({ dataDir, maxOpenDbs = 4, closeTimeoutMs = DEFAULT_CLOSE_TIMEOUT_MS }) {
  const effectiveCloseTimeoutMs = Number.isFinite(closeTimeoutMs) && closeTimeoutMs >= 0
    ? closeTimeoutMs
    : DEFAULT_CLOSE_TIMEOUT_MS;
  let worker = null;
  let nextId = 1;
  let openCount = 0;
  let closing = false;
  let closed = false;
  let closingPromise = null;
  const pending = new Map();
  const inFlightSyncs = new Map();

  function deserializeError(errInfo) {
    const err = new Error(errInfo?.message ?? 'Workspace index worker request failed.');
    if (errInfo?.name) err.name = errInfo.name;
    if (errInfo?.code !== undefined) err.code = errInfo.code;
    return err;
  }

  function updateWorkerRef(w) {
    if (!w) return;
    let hasPending = false;
    for (const entry of pending.values()) {
      if (entry.worker === w) {
        hasPending = true;
        break;
      }
    }
    if (hasPending) w.ref();
    else w.unref();
  }

  function rejectPendingForWorker(w, reason) {
    for (const [id, entry] of pending) {
      if (entry.worker !== w) continue;
      pending.delete(id);
      entry.reject(reason);
    }
    if (worker === w) {
      worker = null;
      openCount = 0;
      inFlightSyncs.clear();
    }
  }

  function ensureWorker() {
    if (closing || closed) {
      throw new Error('Workspace index manager is closed.');
    }
    if (worker) return worker;
    const w = new Worker(WORKER_URL, {
      workerData: { dataDir, maxOpenDbs },
    });
    w.unref();

    w.on('message', msg => {
      if (typeof msg?.openCount === 'number' && worker === w) {
        openCount = msg.openCount;
      }
      const entry = pending.get(msg?.id);
      if (!entry) return;
      pending.delete(msg.id);
      updateWorkerRef(w);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(deserializeError(msg.error));
      }
    });

    w.on('error', err => {
      const failure = err instanceof Error
        ? err
        : new Error(`Workspace index worker error: ${String(err)}`);
      rejectPendingForWorker(w, failure);
    });

    w.on('exit', code => {
      const reason = new Error(`Workspace index worker exited unexpectedly (code ${code}).`);
      rejectPendingForWorker(w, reason);
    });

    worker = w;
    return w;
  }

  function callWorker(op, payload, targetWorker = null) {
    if (!targetWorker && (closing || closed)) {
      return Promise.reject(new Error('Workspace index manager is closed.'));
    }
    const w = targetWorker ?? ensureWorker();
    const id = nextId++;
    return new Promise((resolvePromise, rejectPromise) => {
      pending.set(id, { worker: w, resolve: resolvePromise, reject: rejectPromise });
      w.ref();
      try {
        w.postMessage({ id, op, payload });
      } catch (err) {
        pending.delete(id);
        updateWorkerRef(w);
        rejectPromise(err);
      }
    });
  }

  function syncWorkspace(workspacePath, options = {}) {
    if (closing || closed) {
      return Promise.reject(new Error('Workspace index manager is closed.'));
    }
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) {
      return Promise.reject(new Error('A valid workspace folder is required for workspace_search.'));
    }
    const { blockedFolders = [], force = false } = options ?? {};
    const dedupeKey = `${wsKey}|${force ? '1' : '0'}|${JSON.stringify(blockedFolders)}`;
    const existing = inFlightSyncs.get(dedupeKey);
    if (existing) return existing;

    const promise = callWorker('syncWorkspace', {
      workspacePath,
      options: { blockedFolders, force },
    }).finally(() => {
      if (inFlightSyncs.get(dedupeKey) === promise) {
        inFlightSyncs.delete(dedupeKey);
      }
    });
    inFlightSyncs.set(dedupeKey, promise);
    return promise;
  }

  function searchWorkspace(params = {}) {
    return callWorker('searchWorkspace', params);
  }

  function removeWorkspace(workspacePath) {
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (wsKey) {
      const prefix = `${wsKey}|`;
      for (const key of inFlightSyncs.keys()) {
        if (key.startsWith(prefix)) inFlightSyncs.delete(key);
      }
    }
    return callWorker('removeWorkspace', { workspacePath });
  }

  async function close() {
    if (closingPromise) return closingPromise;
    if (closed) return;
    closing = true;
    const w = worker;
    worker = null;
    openCount = 0;
    inFlightSyncs.clear();
    if (!w) {
      closing = false;
      closed = true;
      return;
    }

    closingPromise = (async () => {
      const keepAlive = setTimeout(() => {}, Math.max(5_000, effectiveCloseTimeoutMs + 5_000));
      let closeTimer = null;
      try {
        await Promise.race([
          callWorker('close', null, w).catch(() => {}),
          new Promise(resolveTimeout => {
            closeTimer = setTimeout(resolveTimeout, effectiveCloseTimeoutMs);
            closeTimer.unref?.();
          }),
        ]);
      } catch {
        // Worker may have already exited
      } finally {
        if (closeTimer) clearTimeout(closeTimer);
        try { await w.terminate(); } catch { /* ignore */ }
        clearTimeout(keepAlive);
        closing = false;
        closed = true;
        closingPromise = null;
      }
    })();
    return closingPromise;
  }

  return {
    syncWorkspace,
    searchWorkspace,
    removeWorkspace,
    close,
    _openCount: () => openCount,
    _getWorker: () => worker,
  };
}
