/**
 * Dedicated worker thread host for Strata Cognitive Memory Store (Tier 2).
 *
 * Runs all synchronous `node:sqlite` queries, 256-dim Int8 vector scoring, WAL writes,
 * and file-citation `statSync`/`readFileSync`/SHA-256 verification off the main Node.js
 * event loop so active SSE streams and concurrent HTTP requests stay responsive.
 */
import { isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createCognitiveMemoryStore } from './cognitive-memory.mjs';

if (!isMainThread && parentPort) {
  const store = createCognitiveMemoryStore(workerData ?? {});
  parentPort.on('message', msg => {
    const { id, op, payload } = msg ?? {};
    try {
      let result;
      if (op === 'remember') {
        result = store.remember(payload ?? {});
      } else if (op === 'recall') {
        result = store.recall(payload);
      } else if (op === 'list') {
        result = store.list(payload);
      } else if (op === 'forget') {
        result = store.forget(payload);
      } else if (op === 'forgetWorkspace') {
        result = store.forgetWorkspace(typeof payload === 'string' ? payload : payload?.workspacePath);
      } else if (op === 'recallForFirstTurn') {
        result = store.recallForFirstTurn(payload);
      } else if (op === 'consolidateTurn') {
        result = store.consolidateTurn(payload);
      } else if (op === 'close') {
        store.close();
        result = true;
      } else {
        throw new Error(`Unknown cognitive memory worker operation: ${op}`);
      }
      parentPort.postMessage({ id, ok: true, result });
    } catch (err) {
      parentPort.postMessage({
        id,
        ok: false,
        error: {
          message: err?.message ?? String(err),
          name: err?.name ?? 'Error',
          code: err?.code,
        },
      });
    }
  });
}
