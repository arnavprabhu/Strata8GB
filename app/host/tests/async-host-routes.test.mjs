/**
 * Regression tests for async host routes (GET /api/workspace, GET /api/workspace/file,
 * POST /api/native/logs/save) and async visual browser teardown / temp-dir sweeping.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { createVisualBrowserManager, sweepTempDirsAsync } from '../server/visual-browser.mjs';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => {
  const s = createServer();
  s.listen(0, '127.0.0.1', () => {
    const p = s.address().port;
    s.close(() => r(p));
  });
});
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function startHost(t, { user, home, workspace, runtimeDir, componentsDir }) {
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_WORKSPACE: workspace,
    USERPROFILE: user,
    HOME: user,
    STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: componentsDir ?? join(home, 'components'),
    ...(runtimeDir ? { STRATA_RUNTIME_DIR: runtimeDir } : {}),
  };
  const child = spawn(process.execPath, [join(HOST_DIR, 'server', 'index.mjs')], {
    cwd: HOST_DIR,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  let log = '';
  child.stdout.on('data', d => { log += d; });
  child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode !== null) return;
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
    else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`${base}/api/workspaces`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-400)}`);
    await sleep(100);
  }
  return { base };
}

function createMockBrowserExecutable(workDir, name, scriptBody) {
  const scriptPath = join(workDir, `${name}.mjs`);
  writeFileSync(scriptPath, scriptBody, 'utf8');
  if (process.platform === 'win32') {
    const cmdPath = join(workDir, `${name}.cmd`);
    writeFileSync(cmdPath, `@echo off\r\n"${process.execPath}" "${scriptPath}" %*\r\n`, 'utf8');
    return cmdPath;
  }
  const shPath = join(workDir, `${name}.sh`);
  writeFileSync(shPath, `#!/bin/sh\nexec "${process.execPath}" "${scriptPath}" "$@"\n`, 'utf8');
  chmodSync(shPath, 0o755);
  return shPath;
}

function sendWsText(socket, text) {
  const payload = Buffer.from(text, 'utf8');
  let head;
  if (payload.length < 126) {
    head = Buffer.from([0x81, payload.length]);
  } else {
    head = Buffer.alloc(4);
    head[0] = 0x81;
    head[1] = 126;
    head.writeUInt16BE(payload.length, 2);
  }
  socket.write(Buffer.concat([head, payload]));
}

function attachMockCdpWebSocketServer(server, onCommand) {
  const sockets = new Set();
  server.on('upgrade', (req, socket) => {
    const accept = createHash('sha1')
      .update(`${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
      .digest('base64');
    socket.write(
      'HTTP/1.1 101 Switching Protocols\r\n'
      + 'Upgrade: websocket\r\n'
      + 'Connection: Upgrade\r\n'
      + `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let buf = Buffer.alloc(0);
    socket.on('data', chunk => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= 2) {
        const opcode = buf[0] & 0x0f;
        const masked = (buf[1] & 0x80) !== 0;
        let len = buf[1] & 0x7f;
        let offset = 2;
        if (len === 126) {
          if (buf.length < 4) return;
          len = buf.readUInt16BE(2);
          offset = 4;
        }
        const maskLen = masked ? 4 : 0;
        if (buf.length < offset + maskLen + len) return;
        const payload = Buffer.from(buf.subarray(offset + maskLen, offset + maskLen + len));
        if (masked) {
          const mask = buf.subarray(offset, offset + 4);
          for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
        }
        buf = buf.subarray(offset + maskLen + len);
        if (opcode === 0x8) { socket.end(); return; }
        if (opcode === 0x1) {
          let msg;
          try { msg = JSON.parse(payload.toString('utf8')); } catch { continue; }
          onCommand(msg, reply => sendWsText(socket, JSON.stringify(reply)), socket);
        }
      }
    });
  });
  return () => { for (const s of sockets) { try { s.destroy(); } catch {} } };
}

test('GET /api/workspace preserves depth limit, 60-entry cap, filters, sort order, and entry schema asynchronously', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ws-list-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  // Filtered directories & files
  mkdirSync(join(workspace, 'node_modules', 'pkg'), { recursive: true });
  writeFileSync(join(workspace, 'node_modules', 'pkg', 'index.js'), 'ignored');
  mkdirSync(join(workspace, '.git'), { recursive: true });
  writeFileSync(join(workspace, '.git', 'HEAD'), 'ignored');
  writeFileSync(join(workspace, '.DS_Store'), 'ignored');

  // Depth 0 -> 1 -> 2 -> 3 (depth 3 must be excluded)
  mkdirSync(join(workspace, 'alpha', 'nested', 'deep'), { recursive: true });
  writeFileSync(join(workspace, 'alpha', 'nested', 'd2.txt'), 'depth2');
  writeFileSync(join(workspace, 'alpha', 'nested', 'deep', 'd3.txt'), 'depth3-excluded');

  // 60-entry cap inside a single directory
  const manyDir = join(workspace, 'many');
  mkdirSync(manyDir);
  for (let i = 0; i < 75; i++) {
    writeFileSync(join(manyDir, `file-${String(i).padStart(2, '0')}.txt`), 'x');
  }

  // Top-level files
  writeFileSync(join(workspace, 'zeta.txt'), 'hello');
  writeFileSync(join(workspace, 'beta.txt'), 'world!');

  const { base } = await startHost(t, { user, home, workspace });
  const res = await fetch(`${base}/api/workspace`);
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.path, workspace);

  const paths = body.entries.map(e => e.path);
  assert.ok(!paths.some(p => p.startsWith('node_modules') || p.startsWith('.git') || p.includes('.DS_Store')));
  assert.ok(paths.includes('alpha/nested/d2.txt'), 'depth 2 file should be included');
  assert.ok(paths.includes('alpha/nested/deep'), 'depth 2 dir should be included');
  assert.ok(!paths.includes('alpha/nested/deep/d3.txt'), 'depth 3 file must be excluded');

  const manyFiles = body.entries.filter(e => e.path.startsWith('many/'));
  assert.equal(manyFiles.length, 60, 'each directory must cap at 60 entries');

  // Verify directory-first localeCompare sort order
  const firstFileIdx = body.entries.findIndex(e => e.kind === 'file');
  assert.ok(firstFileIdx > 0, 'directories should appear before files');
  for (let i = 1; i < body.entries.length; i++) {
    const prev = body.entries[i - 1];
    const curr = body.entries[i];
    if (prev.kind === curr.kind) {
      assert.ok(prev.path.localeCompare(curr.path) <= 0, `expected ${prev.path} <= ${curr.path}`);
    } else {
      assert.equal(prev.kind, 'dir');
      assert.equal(curr.kind, 'file');
    }
  }

  // Verify exact fields on dir and file entries
  const dirEntry = body.entries.find(e => e.path === 'alpha');
  assert.deepEqual(Object.keys(dirEntry).sort(), ['kind', 'path']);
  assert.equal(dirEntry.kind, 'dir');

  const fileEntry = body.entries.find(e => e.path === 'beta.txt');
  assert.deepEqual(Object.keys(fileEntry).sort(), ['kind', 'path', 'sizeKb', 'updatedAt']);
  assert.equal(fileEntry.kind, 'file');
  assert.equal(fileEntry.sizeKb, 6 / 1024);
  assert.ok(!Number.isNaN(Date.parse(fileEntry.updatedAt)));
});

test('GET /api/workspace/file handles text, tooLarge, binary, folder, and missing paths asynchronously', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ws-file-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(join(workspace, 'subdir'), { recursive: true });

  writeFileSync(join(workspace, 'note.txt'), 'hello async');
  writeFileSync(join(workspace, 'big.txt'), 'a'.repeat(201 * 1024));
  writeFileSync(join(workspace, 'bin.dat'), Buffer.from([0x68, 0x69, 0x00, 0x21]));

  const { base } = await startHost(t, { user, home, workspace });

  const okRes = await fetch(`${base}/api/workspace/file?path=note.txt`);
  assert.equal(okRes.status, 200);
  const okBody = await okRes.json();
  assert.equal(okBody.text, 'hello async');
  assert.equal(okBody.path, 'note.txt');
  assert.ok(typeof okBody.updatedAt === 'string');

  const largeRes = await fetch(`${base}/api/workspace/file?path=big.txt`);
  assert.equal(largeRes.status, 200);
  const largeBody = await largeRes.json();
  assert.equal(largeBody.tooLarge, true);
  assert.equal(largeBody.text, '');

  const binRes = await fetch(`${base}/api/workspace/file?path=bin.dat`);
  assert.equal(binRes.status, 200);
  const binBody = await binRes.json();
  assert.equal(binBody.binary, true);
  assert.equal(binBody.text, '');

  const dirRes = await fetch(`${base}/api/workspace/file?path=subdir`);
  assert.equal(dirRes.status, 400);
  assert.match(await dirRes.text(), /folder, not a file/);

  const missingRes = await fetch(`${base}/api/workspace/file?path=nope.txt`);
  assert.equal(missingRes.status, 404);
  assert.match(await missingRes.text(), /doesn't exist/);
});

test('POST /api/native/logs/save writes diagnostics asynchronously with exact sections, tails, and missing-dir fallback', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-logs-save-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const componentsDir = join(home, 'components');
  const desktopLogsDir = join(home, 'logs');
  const runtimeDir = join(home, 'runtime');
  mkdirSync(user, { recursive: true });
  mkdirSync(componentsDir, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  const { base } = await startHost(t, { user, home, workspace, componentsDir, runtimeDir });

  // Case 1: Missing desktop logs & runtime dirs -> silent fallback, still succeeds
  const emptyRes = await fetch(`${base}/api/native/logs/save`, { method: 'POST' });
  assert.equal(emptyRes.status, 200);
  const emptyBody = await emptyRes.json();
  assert.ok(existsSync(emptyBody.path));
  const emptyText = readFileSync(emptyBody.path, 'utf8');
  assert.match(emptyText, /== Engine messages ==/);
  assert.match(emptyText, /== Operations ==/);
  assert.ok(!emptyText.includes('== Desktop shell:'));

  // Case 2: Populated crash logs (4 -> newest 3 reversed), run logs (3 -> newest 2 reversed, tail 300), server logs (tail 200)
  mkdirSync(desktopLogsDir, { recursive: true });
  mkdirSync(runtimeDir, { recursive: true });
  for (let i = 1; i <= 4; i++) {
    writeFileSync(join(desktopLogsDir, `desktop-crash-${i}.log`), `crash-${i}-body`);
  }
  for (let i = 1; i <= 3; i++) {
    const runLines = Array.from({ length: 350 }, (_, idx) => `run-${i}-line-${idx + 1}`).join('\n');
    writeFileSync(join(desktopLogsDir, `desktop-run-${i}.log`), runLines);
  }
  const serverLines = Array.from({ length: 260 }, (_, idx) => `srv-line-${idx + 1}`).join('\n');
  writeFileSync(join(runtimeDir, 'qwen.server.log'), serverLines);
  writeFileSync(join(runtimeDir, 'ignored.txt'), 'should-not-appear');

  const fullRes = await fetch(`${base}/api/native/logs/save`, { method: 'POST' });
  assert.equal(fullRes.status, 200);
  const fullBody = await fullRes.json();
  const fullText = readFileSync(fullBody.path, 'utf8');

  assert.match(fullText, /== Desktop shell: window crash logs \(3 newest\) ==/);
  assert.ok(fullText.includes('-- desktop-crash-4.log'));
  assert.ok(fullText.includes('-- desktop-crash-3.log'));
  assert.ok(fullText.includes('-- desktop-crash-2.log'));
  assert.ok(!fullText.includes('-- desktop-crash-1.log'));
  assert.ok(fullText.indexOf('-- desktop-crash-4.log') < fullText.indexOf('-- desktop-crash-2.log'));

  assert.match(fullText, /== Desktop shell: last lines of the newest 2 run logs ==/);
  assert.ok(fullText.includes('-- desktop-run-3.log'));
  assert.ok(fullText.includes('-- desktop-run-2.log'));
  assert.ok(!fullText.includes('-- desktop-run-1.log'));
  assert.ok(fullText.includes('run-3-line-350'));
  assert.ok(fullText.includes('run-3-line-51'));
  assert.ok(!fullText.includes('run-3-line-50\n'));

  assert.match(fullText, /== qwen\.server\.log \(last lines\) ==/);
  assert.ok(fullText.includes('srv-line-260'));
  assert.ok(fullText.includes('srv-line-61'));
  assert.ok(!fullText.includes('srv-line-60\n'));
  assert.ok(!fullText.includes('should-not-appear'));
});

test('concurrent requests complete without blocking during large workspace walks and log exports', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-async-conc-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const componentsDir = join(home, 'components');
  const runtimeDir = join(home, 'runtime');
  mkdirSync(user, { recursive: true });
  mkdirSync(componentsDir, { recursive: true });
  mkdirSync(runtimeDir, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  // 15 x 15 x 15 = 3,375 files
  for (let i = 0; i < 15; i++) {
    const d1 = join(workspace, `d${i}`);
    mkdirSync(d1);
    for (let j = 0; j < 15; j++) {
      const d2 = join(d1, `s${j}`);
      mkdirSync(d2);
      for (let k = 0; k < 15; k++) {
        writeFileSync(join(d2, `f${k}.txt`), 'x');
      }
    }
  }

  // ~24 MB server logs
  const chunk = '2026-12-17T00:00:00.000Z INFO server diagnostic line 0123456789abcdef\n'.repeat(120_000);
  writeFileSync(join(runtimeDir, 'a.server.log'), chunk);
  writeFileSync(join(runtimeDir, 'b.server.log'), chunk);
  writeFileSync(join(runtimeDir, 'c.server.log'), chunk);

  const { base } = await startHost(t, { user, home, workspace, componentsDir, runtimeDir });
  // Warm up
  await fetch(`${base}/api/workspaces`).then(r => r.text());

  const runWithProbes = async (heavyFn) => {
    let done = false;
    const latencies = [];
    const probeLoop = (async () => {
      while (!done) {
        const t0 = performance.now();
        const r = await fetch(`${base}/api/workspaces`);
        assert.equal(r.status, 200);
        await r.text();
        latencies.push(performance.now() - t0);
        await sleep(5);
      }
    })();
    const heavyStart = performance.now();
    await heavyFn();
    const heavyMs = performance.now() - heavyStart;
    done = true;
    await probeLoop;
    const sorted = [...latencies].sort((a, b) => a - b);
    return {
      heavyMs,
      probeCount: latencies.length,
      medianMs: sorted[Math.floor(sorted.length / 2)] ?? 0,
    };
  };

  const wsStats = await runWithProbes(async () => {
    const r = await fetch(`${base}/api/workspace`);
    assert.equal(r.status, 200);
    const body = await r.json();
    assert.equal(body.entries.length, 3375 + 15 + 225);
  });
  assert.ok(wsStats.probeCount >= 5, `expected multiple concurrent probes during workspace walk, got ${wsStats.probeCount}`);
  assert.ok(wsStats.medianMs < wsStats.heavyMs * 0.5, `expected median probe (${wsStats.medianMs.toFixed(1)}ms) well below walk (${wsStats.heavyMs.toFixed(1)}ms)`);

  const logStats = await runWithProbes(async () => {
    const r = await fetch(`${base}/api/native/logs/save`, { method: 'POST' });
    assert.equal(r.status, 200);
    const body = await r.json();
    assert.ok(existsSync(body.path));
  });
  assert.ok(logStats.probeCount >= 3, `expected multiple concurrent probes during log export, got ${logStats.probeCount}`);
  assert.ok(logStats.medianMs < logStats.heavyMs * 0.5, `expected median probe (${logStats.medianMs.toFixed(1)}ms) well below log save (${logStats.heavyMs.toFixed(1)}ms)`);
});

test('sweepTempDirsAsync deletes stale strata-vbrowser-* directories asynchronously and keeps recent ones', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-sweep-async-'));
  try {
    const stale = join(root, 'strata-vbrowser-stale');
    const fresh = join(root, 'strata-vbrowser-fresh');
    const unrelated = join(root, 'other-dir');
    mkdirSync(join(stale, 'nested'), { recursive: true });
    writeFileSync(join(stale, 'nested', 'cache.dat'), 'old');
    mkdirSync(fresh, { recursive: true });
    mkdirSync(unrelated, { recursive: true });

    const oldDate = new Date(Date.now() - 3 * 3600_000);
    utimesSync(stale, oldDate, oldDate);
    utimesSync(unrelated, oldDate, oldDate);

    const swept = await sweepTempDirsAsync({ baseDir: root, maxAgeMs: 2 * 3600_000 });
    assert.equal(swept, 1);
    assert.equal(existsSync(stale), false);
    assert.equal(existsSync(fresh), true);
    assert.equal(existsSync(unrelated), true);

    assert.equal(await sweepTempDirsAsync({ baseDir: join(root, 'does-not-exist') }), 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('teardownSessionResources cleans up browser processes and profile dirs asynchronously without unhandled rejections when deleted or temporarily locked', async () => {
  const unhandled = [];
  const onUnhandled = (reason) => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);

  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-async-td-'));
  const pidLog = join(workDir, 'spawned.json');

  const cdpServer = http.createServer((req, res) => {
    const port = cdpServer.address().port;
    if (req.url === '/json/list') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify([{ type: 'page', webSocketDebuggerUrl: `ws://127.0.0.1:${port}/devtools/page/1` }]));
      return;
    }
    res.writeHead(404);
    res.end();
  });
  const closeSockets = attachMockCdpWebSocketServer(cdpServer, (msg, reply) => {
    if (msg.method === 'Runtime.evaluate') {
      reply({
        id: msg.id,
        result: {
          result: {
            value: { title: 'Mock', url: 'https://example.test', text: 'ok', viewport: { width: 1280, height: 800 }, elements: [] },
          },
        },
      });
      return;
    }
    reply({ id: msg.id, result: {} });
  });
  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-td', `
    import { appendFileSync } from 'node:fs';
    const profileArg = process.argv.find(a => a.startsWith('--user-data-dir=')) || '';
    const profileDir = profileArg.slice('--user-data-dir='.length);
    appendFileSync(${JSON.stringify(pidLog)}, JSON.stringify({ pid: process.pid, profileDir }) + '\\n');
    process.stderr.write('DevTools listening on ws://127.0.0.1:${cdpPort}/devtools/browser/mock-td\\n');
    setInterval(() => {}, 1000);
  `);

  const manager = createVisualBrowserManager({
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  let lockedSubdir = null;
  try {
    // 1. Already-deleted profileDir
    await manager.snapshot('s_already_deleted');
    let records = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    const first = records[0];
    rmSync(first.profileDir, { recursive: true, force: true });
    await manager.close('s_already_deleted');
    assert.equal(existsSync(first.profileDir), false);

    // 2. Temporarily locked profileDir (fails immediate rm with EACCES on POSIX, cleaned on 800ms retry)
    await manager.snapshot('s_locked_retry');
    records = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    const second = records[1];
    if (process.platform !== 'win32' && typeof process.getuid === 'function' && process.getuid() !== 0) {
      lockedSubdir = join(second.profileDir, 'locked');
      mkdirSync(lockedSubdir, { recursive: true });
      writeFileSync(join(lockedSubdir, 'hold.txt'), 'locked');
      chmodSync(lockedSubdir, 0o500);

      // Immediate pass fails to delete locked subdir, but must not throw or emit unhandledRejection
      await manager.close('s_locked_retry');
      assert.equal(existsSync(second.profileDir), true, 'locked profileDir should still exist immediately after EACCES');

      // Unlock before the 800ms retry timer fires
      chmodSync(lockedSubdir, 0o700);
      lockedSubdir = null;
      await sleep(1100);
      assert.equal(existsSync(second.profileDir), false, '800ms async retry timer should remove unlocked profileDir');
    } else {
      await manager.close('s_locked_retry');
      assert.equal(existsSync(second.profileDir), false);
    }

    assert.deepEqual(unhandled, [], 'teardown must not emit unhandled promise rejections');
  } finally {
    process.off('unhandledRejection', onUnhandled);
    if (lockedSubdir) { try { chmodSync(lockedSubdir, 0o700); } catch {} }
    await manager.close();
    closeSockets();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
    rmSync(workDir, { recursive: true, force: true });
  }
});
