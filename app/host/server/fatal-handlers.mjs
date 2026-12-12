/**
 * Format fatal host errors and coordinate one bounded shutdown for every way the host is told to stop.
 * Zero runtime dependencies (node: built-ins only); server/index.mjs runs its shutdown through createFatalShutdown.
 */
import { inspect } from 'node:util';

/**
 * Describe any thrown value without ever throwing: an Error's stack, a JSON object, or util.inspect for values
 * JSON and String cannot handle (cyclic objects, null-prototype objects, revoked proxies, throwing getters).
 */
export function formatFatalError(err) {
  let isError = false;
  try { isError = err instanceof Error; } catch { /* a proxy trap threw */ }
  if (isError) {
    try { const stack = err.stack; if (typeof stack === 'string' && stack) return stack; } catch { /* a throwing stack getter */ }
    try { return `${err.name}: ${err.message}`; } catch { /* throwing name or message: describe it another way */ }
  }
  if (err === null || (typeof err !== 'object' && typeof err !== 'function')) {
    try { return String(err); } catch { /* unreachable for primitives; kept so this function cannot throw */ }
  }
  try { const json = JSON.stringify(err); if (typeof json === 'string') return json; } catch { /* cyclic, BigInt, or a throwing toJSON */ }
  try { return inspect(err, { depth: 3, breakLength: Infinity }); } catch { /* a proxy whose traps throw */ }
  try { return String(err); } catch { /* no toString (null prototype) */ }
  return `[unprintable ${typeof err}]`;
}

/**
 * Create the host's one shutdown coordinator.
 *
 * - shutdown(code) starts teardown once; a later call (another signal, a fatal error while stopping) joins the same run.
 * - The exit status only gets worse: once a fatal error or a failed teardown step asked for a non-zero code, the host exits
 *   with it, even if an ordinary signal started the shutdown with 0.
 * - Exit is guaranteed: after teardown, after a teardown that throws, and, if teardown hangs, after timeoutMs (a timer that
 *   keeps the process alive, so the host cannot quietly end with status 0 before it fires). The exit itself waits one
 *   event-loop turn, so a fatal error raised by the last teardown step still counts.
 * - teardown receives { step }: step(name, fn) runs one part of the teardown, logs a failure and marks the exit non-zero,
 *   and never stops the parts after it from running (a failed server.close() must not leave engines running).
 *
 * Nothing in this coordinator throws: diagnostics go through a guarded writeError.
 */
export function createFatalShutdown({
  teardown,
  exit = code => process.exit(code),
  timeoutMs = 10_000,
  writeError = line => console.error(line),
  setTimer = (fn, ms) => setTimeout(fn, ms),
  clearTimer = handle => clearTimeout(handle),
  setExitCode = code => { process.exitCode = code; },
  defer = fn => setImmediate(fn),
} = {}) {
  let stopping = false;
  let exited = false;
  let exitStatus = 0;
  let running = null;
  let timer = null;

  const log = line => { try { writeError(line); } catch { /* stderr is gone: nothing else to tell */ } };
  const raise = code => {
    const n = Number.isInteger(code) && code > 0 && code < 256 ? code : (code ? 1 : 0);
    if (n !== 0 && exitStatus === 0) exitStatus = n;
    // Should the process end on its own before exit() runs, it still ends with the right status.
    if (exitStatus !== 0) { try { setExitCode(exitStatus); } catch { /* ignore */ } }
  };
  const finish = () => {
    if (exited) return;
    exited = true;
    if (timer !== null) { try { clearTimer(timer); } catch { /* ignore */ } timer = null; }
    // One more turn of the event loop first: a rejection or exception raised by the last teardown step (which can finish
    // entirely in microtasks) is delivered to onFatalError and raises the status before the process exits.
    try { defer(() => exit(exitStatus)); } catch { exit(exitStatus); }
  };
  const step = async (name, fn) => {
    try {
      return await fn();
    } catch (err) {
      log(`[strata] shutdown step ${name} failed: ${formatFatalError(err)}`);
      raise(1);
      return undefined;
    }
  };

  const shutdown = (exitCode = 0) => {
    raise(exitCode);
    if (stopping) return running;
    stopping = true;
    try {
      timer = setTimer(() => {
        log(`[strata] shutdown did not finish within ${timeoutMs} ms; exiting with status ${exitStatus || 0}`);
        finish();
      }, timeoutMs);
    } catch (err) {
      log(`[strata] could not arm the shutdown deadline: ${formatFatalError(err)}`);
    }
    running = (async () => {
      try {
        await teardown({ step });
      } catch (err) {
        log(`[strata] error during shutdown: ${formatFatalError(err)}`);
        raise(1);
      } finally {
        finish();
      }
    })();
    return running;
  };

  const onFatalError = (kind, err) => {
    log(`[strata] fatal ${kind}: ${formatFatalError(err)}`);
    void shutdown(1);
  };

  return { shutdown, onFatalError, isStopping: () => stopping, exitStatus: () => exitStatus };
}
