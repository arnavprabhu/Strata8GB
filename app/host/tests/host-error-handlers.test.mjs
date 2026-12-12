import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer } from 'node:net';
import { fileURLToPath } from 'node:url';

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

test('fatal error harness logs diagnostics, runs teardown once, and exits non-zero on unhandledRejection and uncaughtException', async () => {
  for (const kind of ['unhandledRejection', 'uncaughtException']) {
    const proc = new EventEmitter();
    const stderrLines = [];
    const exitCodes = [];
    let teardownCalls = 0;

    const { onFatalError } = createFatalShutdown({
      teardown: async () => {
        teardownCalls += 1;
        await delay(20);
      },
      exit: code => exitCodes.push(code),
      timeoutMs: 5000,
      writeError: line => stderrLines.push(line),
    });

    proc.on('unhandledRejection', reason => onFatalError('unhandledRejection', reason));
    proc.on('uncaughtException', error => onFatalError('uncaughtException', error));

    const first = new Error(`boom-${kind}`);
    const second = new Error(`second-${kind}`);
    proc.emit(kind, first);
    // A second fatal error while teardown is in progress must still be logged,
    // but must NOT re-enter teardown.
    proc.emit(kind, second);

    await delay(60);

    assert.equal(teardownCalls, 1, `${kind}: teardown must run exactly once`);
    assert.deepEqual(exitCodes, [1], `${kind}: process must exit with code 1`);
    assert.equal(stderrLines.length, 2, `${kind}: both fatal errors are logged`);
    assert.match(stderrLines[0], new RegExp(`\\[strata\\] fatal ${kind}: Error: boom-${kind}`));
    assert.match(stderrLines[1], new RegExp(`\\[strata\\] fatal ${kind}: Error: second-${kind}`));
  }
});

test('formatFatalError formats Error stacks, objects, and primitives', () => {
  const err = new Error('kaboom');
  assert.match(formatFatalError(err), /Error: kaboom/);
  assert.equal(formatFatalError({ code: 'EFAIL' }), '{"code":"EFAIL"}');
  assert.equal(formatFatalError('plain reason'), 'plain reason');
});

test('real host process exits with code 1 and writes diagnostics to stderr on unhandledRejection and uncaughtException', async t => {
  for (const kind of ['unhandledRejection', 'uncaughtException']) {
    const home = await mkdtemp(join(tmpdir(), `strata-host-fatal-${kind}-`));
    t.after(() => rm(home, { recursive: true, force: true }));
    const port = await freePort();
    const preloadPath = join(home, `trigger-${kind}.mjs`);
    const triggerCode = kind === 'unhandledRejection'
      ? `const t = setInterval(() => { if (process.listenerCount('unhandledRejection') > 0) { clearInterval(t); Promise.reject(new Error('injected-unhandled-rejection')); } }, 50);`
      : `const t = setInterval(() => { if (process.listenerCount('uncaughtException') > 0) { clearInterval(t); throw new Error('injected-uncaught-exception'); } }, 50);`;
    await writeFile(preloadPath, triggerCode, 'utf8');

    const child = spawn(process.execPath, ['--import', preloadPath, 'server/index.mjs'], {
      cwd: root,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        STRATA_HOME: home,
        STRATA_MODELS_DIR: join(home, 'models'),
        STRATA_PORT: String(port),
        STRATA_SHARE_PORT: String(await freePort()),
        STRATA_TUNNEL_PORT: String(await freePort()),
        STRATA_REAL_ENGINE: '1',
      },
    });
    let stderr = '';
    child.stderr.on('data', chunk => { stderr += String(chunk); });
    t.after(() => { try { child.kill('SIGKILL'); } catch { /* gone */ } });

    const exited = new Promise(resolve => child.once('exit', (code, sig) => resolve({ code, sig })));
    const result = await Promise.race([exited, delay(20000).then(() => 'timeout')]);
    assert.notEqual(result, 'timeout', `${kind}: host did not exit`);
    assert.equal(result.code, 1, `${kind}: expected exit code 1, stderr was:\n${stderr}`);
    assert.match(stderr, new RegExp(`\\[strata\\] fatal ${kind}:`), `${kind}: missing fatal diagnostic on stderr`);
    assert.match(stderr, new RegExp(`injected-${kind === 'unhandledRejection' ? 'unhandled-rejection' : 'uncaught-exception'}`));
  }
});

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
