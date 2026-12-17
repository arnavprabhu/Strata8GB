/** Best-effort job history: a failed status save must not stop inference. */
import * as fs from 'node:fs';
import { randomUUID } from 'node:crypto';

export function createJobStore(path, {
  io = fs, warn = message => console.warn(message), now = Date.now,
  setTimer = setTimeout, clearTimer = clearTimeout,
} = {}) {
  const asyncIo = io.promises ?? fs.promises;
  let saved = null, pending = null, timer = null, retries = 0;
  let retryAfter = 0, warningAt = -Infinity, failed = false, closed = false;
  let inFlight = false, active = null;
  const delays = [250, 1000, 3000];
  const report = message => { try { warn(message); } catch { /* logging cannot stop the host */ } };
  const reportFailure = error => {
    if (!failed || now() - warningAt >= 60000) {
      warningAt = now();
      report(`[strata host] Job history save failed (${error.code ?? 'UNKNOWN'}, errno ${error.errno ?? '?'}, ${error.syscall ?? 'write'}): ${error.message}. Keeping in-memory state; inference continues.`);
    }
    failed = true;
  };

  async function attempt() {
    timer = null;
    if (closed || inFlight || pending === null) return;
    if (pending === saved) { pending = null; return; }
    inFlight = true;
    let resolveActive;
    active = new Promise(resolve => { resolveActive = resolve; });
    const text = pending, temporary = `${path}.${process.pid}.${randomUUID()}.tmp`;
    let renamed = false;
    try {
      // Write beside the destination, then replace it: preserve the last good JSON on failure.
      await asyncIo.writeFile(temporary, text, { mode: 0o600 });
      if (closed) return;
      await asyncIo.rename(temporary, path);
      renamed = true;
      if (closed) {
        const target = pending ?? saved;
        saved = text;
        if (pending === text) pending = null;
        if (target !== null && target !== text) {
          pending = target;
          flushSync();
        }
        return;
      }
      saved = text;
      if (pending === text) pending = null;
      retries = 0;
      retryAfter = 0;
      if (failed) report('[strata host] Job history persistence recovered.');
      failed = false;
    } catch (error) {
      if (!closed) {
        reportFailure(error);
        if (retries < delays.length) {
          timer = setTimer(() => { void attempt(); }, delays[retries++]);
          timer.unref?.();
        } else {
          retries = 0;
          retryAfter = now() + 30000;
        }
      }
    } finally {
      // Only our uniquely named temporary file is eligible for cleanup.
      if (!renamed) {
        try { await asyncIo.rm(temporary, { force: true }); } catch { /* try no other files */ }
      }
      inFlight = false;
      if (!closed && pending !== null && pending !== saved && timer === null && now() >= retryAfter) {
        void attempt();
      } else {
        active = null;
      }
      resolveActive();
    }
  }

  function flushSync() {
    if (pending === null || pending === saved) return;
    const text = pending, temporary = `${path}.${process.pid}.${randomUUID()}.tmp`;
    let renamed = false;
    try {
      io.writeFileSync(temporary, text, { mode: 0o600 });
      io.renameSync(temporary, path);
      renamed = true;
      saved = text;
      pending = null;
      retries = 0;
      retryAfter = 0;
      if (failed) report('[strata host] Job history persistence recovered.');
      failed = false;
    } catch (error) {
      reportFailure(error);
    } finally {
      if (!renamed) {
        try { io.rmSync(temporary, { force: true }); } catch { /* try no other files */ }
      }
    }
  }

  return {
    save(jobs) {
      if (closed) return;
      let text;
      try { text = JSON.stringify(jobs); }
      catch (error) {
        // A value JSON cannot hold (a BigInt, a cycle) is a programming error, not a disk problem: say so and keep the last good file.
        report(`[strata host] Job history could not be turned into JSON (${error.message}); the last saved history is kept, inference continues.`);
        return;
      }
      if (!inFlight && text === saved) {
        pending = null;
        if (timer !== null) clearTimer(timer);
        timer = null;
        return;
      }
      pending = text; // Retries and coalesced writes always write the newest state, never an older snapshot.
      if (!inFlight && timer === null && now() >= retryAfter) void attempt();
    },
    async flush() {
      while (active) {
        const current = active;
        await current;
      }
    },
    close() {
      if (closed) return;
      closed = true;
      if (timer !== null) clearTimer(timer);
      timer = null;
      flushSync(); // One final synchronous best-effort save, with no retry timer after shutdown.
    },
  };
}
