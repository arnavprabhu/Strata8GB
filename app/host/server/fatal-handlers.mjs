/**
 * Format fatal host errors and coordinate bounded, non-reentrant shutdown.
 * Zero runtime dependencies; shared between server/index.mjs and unit tests.
 */

export function formatFatalError(err) {
  if (err instanceof Error) return err.stack || `${err.name}: ${err.message}`;
  if (err && typeof err === 'object') {
    try { return JSON.stringify(err); } catch { /* fall through */ }
  }
  return String(err);
}

/**
 * Create a bounded, non-reentrant shutdown runner and fatal-error handler pair.
 * A second call while teardown is already running is ignored so teardown hooks execute once.
 */
export function createFatalShutdown({
  teardown,
  exit = code => process.exit(code),
  timeoutMs = 10_000,
  writeError = line => console.error(line),
} = {}) {
  let stopping = false;
  const shutdown = async (exitCode = 0) => {
    if (stopping) return;
    stopping = true;
    const code = Number.isInteger(exitCode) ? exitCode : 0;
    const timeout = setTimeout(() => exit(code), timeoutMs);
    timeout.unref?.();
    try {
      await teardown();
    } catch (err) {
      writeError(`[strata] error during shutdown: ${formatFatalError(err)}`);
    } finally {
      clearTimeout(timeout);
      exit(code);
    }
  };
  const onFatalError = (kind, err) => {
    writeError(`[strata] fatal ${kind}: ${formatFatalError(err)}`);
    void shutdown(1);
  };
  return { shutdown, onFatalError, isStopping: () => stopping };
}
