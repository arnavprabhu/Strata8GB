import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'node:net';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { createFatalShutdown, formatFatalError } from '../server/fatal-handlers.mjs';
import { endChild, runCli } from '../server/control-runtime.mjs';
import { pollMetrics } from '../server/supervisor.mjs';
import { createNativeControl } from '../server/native-control.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));

async function freePort() {
  const s = createServer();
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const p = s.address().port;
  await new Promise(r => s.close(r));
  return p;
}

function captureConsoleError(fn) {
  const lines = [];
  const orig = console.error;
  console.error = (...args) => lines.push(args.map(String).join(' '));
  const restore = () => { console.error = orig; };
  try {
    const out = fn();
    if (out && typeof out.then === 'function') {
      return out.finally(restore).then(value => ({ value, lines }));
    }
    restore();
    return { value: out, lines };
  } catch (err) {
    restore();
    throw err;
  }
}

/* ---------------------------------------------------------------- coordinator --- */

// A coordinator whose exit, deadline and stderr are recorded instead of acted on.
function harness({ teardown, timeoutMs = 5000 } = {}) {
  const lines = [];
  const exits = [];
  const timers = [];
  const coordinator = createFatalShutdown({
    teardown,
    timeoutMs,
    exit: code => exits.push(code),
    writeError: line => lines.push(line),
    setTimer: (fn, ms) => { const timer = { fn, ms, cleared: false }; timers.push(timer); return timer; },
    clearTimer: timer => { timer.cleared = true; },
    setExitCode: () => {},
    defer: fn => fn(),
  });
  return { ...coordinator, lines, exits, timers };
}

test('a fatal error logs, runs teardown once and exits 1; a second fatal error is logged and joins the same run', async () => {
  for (const kind of ['unhandledRejection', 'uncaughtException']) {
    let teardownCalls = 0;
    const h = harness({ teardown: async () => { teardownCalls += 1; await delay(20); } });
    const proc = new EventEmitter();
    proc.on(kind, err => h.onFatalError(kind, err));
    proc.emit(kind, new Error(`boom-${kind}`));
    proc.emit(kind, new Error(`second-${kind}`));
    await delay(60);
    assert.equal(teardownCalls, 1, `${kind}: teardown must run exactly once`);
    assert.deepEqual(h.exits, [1], `${kind}: exit exactly once with code 1`);
    assert.equal(h.lines.length, 2, `${kind}: both fatal errors are logged`);
    assert.match(h.lines[0], new RegExp(`\\[strata\\] fatal ${kind}: Error: boom-${kind}`));
    assert.match(h.lines[1], new RegExp(`\\[strata\\] fatal ${kind}: Error: second-${kind}`));
    assert.equal(h.timers[0].cleared, true, `${kind}: the deadline is cleared after a finished teardown`);
  }
});

test('an ordinary stop exits 0; a fatal error during it keeps the exit status at 1', async () => {
  const clean = harness({ teardown: async () => { await delay(5); } });
  await clean.shutdown(0);
  assert.deepEqual(clean.exits, [0]);

  let release;
  const h = harness({ teardown: () => new Promise(resolve => { release = resolve; }) });
  const run = h.shutdown(0);
  h.onFatalError('uncaughtException', new Error('during-stop'));
  h.shutdown(0);   // another signal must not lower the status again
  release();
  await run;
  assert.deepEqual(h.exits, [1]);
  assert.equal(h.exitStatus(), 1);
});

test('a teardown that throws still exits, once, with status 1', async () => {
  const h = harness({ teardown: async () => { throw new Error('teardown-broke'); } });
  await h.shutdown(0);
  assert.deepEqual(h.exits, [1]);
  assert.ok(h.lines.some(line => line.includes('error during shutdown') && line.includes('teardown-broke')));
});

test('a failed teardown step is logged, marks status 1 and does not skip the steps after it', async () => {
  const ran = [];
  const h = harness({
    teardown: async ({ step }) => {
      await step('server.close', () => { throw new Error('close-broke'); });
      await step('engines', async () => { ran.push('engines'); });
    },
  });
  await h.shutdown(0);
  assert.deepEqual(ran, ['engines']);
  assert.deepEqual(h.exits, [1]);
  assert.ok(h.lines.some(line => /shutdown step server\.close failed: Error: close-broke/.test(line)));
});

test('a hung teardown is ended by the deadline with the fatal status, and exit runs only once', async () => {
  const h = harness({ teardown: () => new Promise(() => {}), timeoutMs: 1234 });
  h.shutdown(0);
  h.onFatalError('unhandledRejection', new Error('while-hung'));
  assert.equal(h.timers.length, 1);
  assert.equal(h.timers[0].ms, 1234);
  h.timers[0].fn();
  h.timers[0].fn();
  assert.deepEqual(h.exits, [1]);
  assert.ok(h.lines.some(line => line.includes('did not finish within 1234 ms')));
});

test('the coordinator survives a writeError that throws', async () => {
  const exits = [];
  const { onFatalError } = createFatalShutdown({
    teardown: async () => {},
    exit: code => exits.push(code),
    writeError: () => { throw new Error('EPIPE'); },
    setExitCode: () => {},
  });
  assert.doesNotThrow(() => onFatalError('uncaughtException', new Error('x')));
  await delay(10);
  assert.deepEqual(exits, [1]);
});

test('formatFatalError formats Error stacks, objects and primitives, and never throws', () => {
  assert.match(formatFatalError(new Error('kaboom')), /Error: kaboom/);
  assert.equal(formatFatalError({ code: 'EFAIL' }), '{"code":"EFAIL"}');
  assert.equal(formatFatalError('plain reason'), 'plain reason');
  assert.equal(formatFatalError(undefined), 'undefined');

  const cyclic = Object.create(null);
  cyclic.self = cyclic;
  cyclic.name = 'cyclic-null-proto';
  assert.match(formatFatalError(cyclic), /cyclic-null-proto/);

  const { proxy, revoke } = Proxy.revocable({}, {});
  revoke();
  const stackThrows = new Error('getter');
  Object.defineProperty(stackThrows, 'stack', { get() { throw new Error('no stack'); } });
  const odd = [proxy, stackThrows, Object.create(null), { n: 1n }, Symbol('s'), { toJSON() { throw new Error('toJSON'); } },
    new Proxy({}, { getPrototypeOf() { throw new Error('trap'); }, ownKeys() { throw new Error('trap'); }, get() { throw new Error('trap'); } })];
  for (const value of odd) {
    let out;
    assert.doesNotThrow(() => { out = formatFatalError(value); });
    assert.equal(typeof out, 'string');
    assert.ok(out.length > 0);
  }
  assert.match(formatFatalError(stackThrows), /getter/);
});

/* ------------------------------------------------------- the real host process --- */

// Shared preload code: hooks the host's own HTTP server (the one on STRATA_PORT) so a test can act once it listens and
// interfere with server.close(); everything else in server/index.mjs runs unchanged.
const PRELOAD_PRELUDE = `
import http from 'node:http';
const hostPort = Number(process.env.STRATA_PORT);
let hostServer = null;
const isHost = server => server === hostServer;
// Windows terminates the process on a real SIGTERM, bypassing the Node handler.
function requestShutdown() {
  if (process.platform === 'win32') process.emit('SIGTERM');
  else process.kill(process.pid, 'SIGTERM');
}
const onListening = [];
const onClose = [];
const listen = http.Server.prototype.listen;
http.Server.prototype.listen = function (...args) {
  this.once('listening', () => {
    let port = null;
    try { port = this.address()?.port; } catch { /* not a TCP server */ }
    if (port !== hostPort) return;
    hostServer = this;
    for (const fn of onListening) fn(this);
  });
  return listen.apply(this, args);
};
const close = http.Server.prototype.close;
http.Server.prototype.close = function (...args) {
  if (isHost(this)) for (const fn of onClose) fn(this);
  return close.apply(this, args);
};
const closeAll = http.Server.prototype.closeAllConnections;
http.Server.prototype.closeAllConnections = function (...args) {
  if (isHost(this)) process.stderr.write('[test] closeAllConnections ran\\n');
  return closeAll.apply(this, args);
};
`;

// Runs server/index.mjs with the given preload body. The scratch folder's name holds '#', which a plain path given to
// --import would read as a URL fragment.
async function runHost(t, name, preloadBody) {
  const home = await mkdtemp(join(tmpdir(), `strata-host-fatal-#-${name}-`));
  t.after(() => rm(home, { recursive: true, force: true }));
  const preloadPath = join(home, 'preload.mjs');
  await writeFile(preloadPath, PRELOAD_PRELUDE + preloadBody, 'utf8');
  const started = Date.now();
  const child = spawn(process.execPath, ['--import', pathToFileURL(preloadPath).href, 'server/index.mjs'], {
    cwd: root,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      HOME: home, USERPROFILE: home,
      STRATA_HOME: home,
      STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
      STRATA_COMPONENTS_DIR: join(home, 'components'),
      XDG_DATA_HOME: join(home, 'xdg-data'), XDG_STATE_HOME: join(home, 'xdg-state'), XDG_CONFIG_HOME: join(home, 'xdg-config'),
      STRATA_MODELS_DIR: join(home, 'models'),
      STRATA_PORT: String(await freePort()),
      STRATA_SHARE_PORT: String(await freePort()),
      STRATA_TUNNEL_PORT: String(await freePort()),
      STRATA_REAL_ENGINE: '1',
    },
  });
  let stderr = '';
  child.stderr.on('data', chunk => { stderr += String(chunk); });
  child.stdout.resume();
  t.after(() => { try { child.kill('SIGKILL'); } catch { /* gone */ } });
  const exited = new Promise(resolve => child.once('exit', (code, signal) => resolve({ code, signal })));
  let deadline;
  const result = await Promise.race([exited, new Promise(resolve => { deadline = setTimeout(() => resolve(null), 30000); })]);
  clearTimeout(deadline);
  assert.ok(result, `${name}: host did not exit; stderr was:\n${stderr}`);
  return { ...result, stderr, ms: Date.now() - started };
}

test('real host: unhandledRejection and uncaughtException exit 1 with diagnostics', async t => {
  for (const kind of ['unhandledRejection', 'uncaughtException']) {
    const trigger = kind === 'unhandledRejection'
      ? `Promise.reject(new Error('injected-unhandled-rejection'));`
      : `setImmediate(() => { throw new Error('injected-uncaught-exception'); });`;
    const r = await runHost(t, kind, `onListening.push(() => { ${trigger} });`);
    assert.equal(r.code, 1, `${kind}: expected exit code 1, stderr was:\n${r.stderr}`);
    assert.match(r.stderr, new RegExp(`\\[strata\\] fatal ${kind}:`));
    assert.match(r.stderr, /injected-(unhandled-rejection|uncaught-exception)/);
    assert.match(r.stderr, /closeAllConnections ran/, `${kind}: teardown ran`);
  }
});

test('real host: SIGTERM stops cleanly with exit 0', async t => {
  const r = await runHost(t, 'sigterm', `onListening.push(requestShutdown);`);
  assert.equal(r.code, 0, `stderr was:\n${r.stderr}`);
  assert.equal(r.signal, null);
  assert.doesNotMatch(r.stderr, /\[strata\] (fatal|shutdown step|error during shutdown)/);
  assert.match(r.stderr, /closeAllConnections ran/);
});

test('real host: a fatal error during a SIGTERM shutdown makes the exit status 1', async t => {
  const r = await runHost(t, 'fatal-during-sigterm', `
    onListening.push(requestShutdown);
    onClose.push(() => { Promise.reject(new Error('injected-during-shutdown')); });
  `);
  assert.equal(r.code, 1, `stderr was:\n${r.stderr}`);
  assert.match(r.stderr, /\[strata\] fatal unhandledRejection: Error: injected-during-shutdown/);
  assert.match(r.stderr, /closeAllConnections ran/);
});

test('real host: server.close() throwing during a fatal shutdown still exits 1 and runs the rest of teardown', async t => {
  const r = await runHost(t, 'close-throws-fatal', `
    onListening.push(() => setImmediate(() => { throw new Error('injected-uncaught-exception'); }));
    onClose.push(() => { throw new Error('injected-close-failure'); });
  `);
  assert.equal(r.code, 1, `stderr was:\n${r.stderr}`);
  assert.match(r.stderr, /\[strata\] shutdown step server\.close failed: Error: injected-close-failure/);
  assert.match(r.stderr, /closeAllConnections ran/, 'steps after the failed one still run');
  assert.doesNotMatch(r.stderr, /did not finish within/, 'exit came from the finished teardown, not the deadline');
});

test('real host: server.close() throwing during a SIGTERM shutdown exits 1', async t => {
  const r = await runHost(t, 'close-throws-sigterm', `
    onListening.push(requestShutdown);
    onClose.push(() => { throw new Error('injected-close-failure'); });
  `);
  assert.equal(r.code, 1, `stderr was:\n${r.stderr}`);
  assert.match(r.stderr, /shutdown step server\.close failed: Error: injected-close-failure/);
  assert.match(r.stderr, /closeAllConnections ran/);
});

test('real host: throwing a cyclic null-prototype object exits 1 through the clean path, not 7', async t => {
  const r = await runHost(t, 'cyclic-null-proto', `
    onListening.push(() => setImmediate(() => { const o = Object.create(null); o.self = o; o.tag = 'cyclic-thrown'; throw o; }));
  `);
  assert.equal(r.code, 1, `stderr was:\n${r.stderr}`);
  assert.match(r.stderr, /\[strata\] fatal uncaughtException: .*cyclic-thrown/);
  assert.match(r.stderr, /closeAllConnections ran/);
});

/* ------------------------------------------------------- lifecycle catch blocks --- */

test('runCli logs unexpected tracker and kill errors while ignoring ESRCH', async () => {
  const makeFakeChild = killImpl => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = killImpl;
    return child;
  };
  const fakeControl = { dir: '/tmp', python: '/usr/bin/python3', cli: '/tmp/strata.py' };

  // 1) Unexpected tracker error + unexpected EPERM on abort kill are logged.
  const ac1 = new AbortController();
  ac1.abort();
  const { lines: unexpectedLines } = await captureConsoleError(async () => {
    const promise = runCli(fakeControl, ['status'], {
      signal: ac1.signal,
      track: () => { throw new Error('tracker exploded'); },
      spawnProcess: () => {
        const child = makeFakeChild(() => {
          const e = new Error('operation not permitted');
          e.code = 'EPERM';
          throw e;
        });
        setImmediate(() => child.emit('close', 0));
        return child;
      },
    });
    await promise;
  });
  assert.ok(unexpectedLines.some(l => l.includes('child tracker failed') && l.includes('tracker exploded')));
  assert.ok(unexpectedLines.some(l => l.includes('abort kill failed') && l.includes('operation not permitted')));

  // 2) ESRCH on abort kill remains silent.
  const ac2 = new AbortController();
  ac2.abort();
  const { lines: esrchLines } = await captureConsoleError(async () => {
    await runCli(fakeControl, ['status'], {
      signal: ac2.signal,
      spawnProcess: () => {
        const child = makeFakeChild(() => {
          const e = new Error('no such process');
          e.code = 'ESRCH';
          throw e;
        });
        setImmediate(() => child.emit('close', 0));
        return child;
      },
    });
  });
  assert.deepEqual(esrchLines, []);
});

test('endChild logs unexpected kill errors while ignoring ESRCH', () => {
  const epermChild = {
    exitCode: null,
    signalCode: null,
    kill() {
      const e = new Error('kill denied');
      e.code = 'EPERM';
      throw e;
    },
  };
  const { lines: epermLines } = captureConsoleError(() => endChild(epermChild));
  assert.equal(epermLines.length, 1);
  assert.match(epermLines[0], /endChild failed.*kill denied/);

  const esrchChild = {
    exitCode: null,
    signalCode: null,
    kill() {
      const e = new Error('already exited');
      e.code = 'ESRCH';
      throw e;
    },
  };
  const { lines: esrchLines } = captureConsoleError(() => endChild(esrchChild));
  assert.deepEqual(esrchLines, []);
});

test('pollMetrics logs unexpected fetch and parse errors and marks metrics unavailable', async () => {
  const { value: metrics, lines } = await captureConsoleError(() =>
    pollMetrics({
      force: true,
      fetcher: async () => { throw new Error('ECONNREFUSED metrics'); },
    }),
  );
  assert.equal(metrics.source, 'unavailable');
  assert.equal(lines.length, 1);
  assert.match(lines[0], /\[strata supervisor\] pollMetrics failed: ECONNREFUSED metrics/);
});

test('native-control close logs unexpected killChildren errors while ignoring ESRCH', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-native-close-'));
  t.after(() => rm(dir, { recursive: true, force: true }));

  const ncUnexpected = createNativeControl({
    directory: dir,
    control: {
      killChildren: async () => {
        const e = new Error('killChildren denied');
        e.code = 'EPERM';
        throw e;
      },
    },
  });
  const { lines: unexpectedLines } = await captureConsoleError(() => ncUnexpected.close());
  assert.ok(unexpectedLines.some(l => l.includes('close killChildren failed') && l.includes('killChildren denied')));

  const ncEsrch = createNativeControl({
    directory: dir,
    control: {
      killChildren: async () => {
        const e = new Error('no such process');
        e.code = 'ESRCH';
        throw e;
      },
    },
  });
  const { lines: esrchLines } = await captureConsoleError(() => ncEsrch.close());
  assert.deepEqual(esrchLines, []);
});
