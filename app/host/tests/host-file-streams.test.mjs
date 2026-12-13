/**
 * Regression tests for file stream error and client-disconnect handling in
 * staticFile (200 and 206) and GET /api/timeskip/file.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn, spawnSync } from 'node:child_process';
import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => {
  const s = createServer();
  s.listen(0, '127.0.0.1', () => {
    const p = s.address().port;
    s.close(() => r(p));
  });
});
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function startHost(t, { dir, dist, timeskipDir, preloadCode } = {}) {
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  const port = await freePort();
  const sharePort = await freePort();
  const tunnelPort = await freePort();
  const args = [];
  if (preloadCode) {
    const preloadPath = join(dir, 'preload.mjs');
    writeFileSync(preloadPath, preloadCode, 'utf8');
    args.push('--import', pathToFileURL(preloadPath).href);
  }
  args.push(join(HOST_DIR, 'server', 'index.mjs'));

  const env = {
    ...process.env,
    HOME: user,
    USERPROFILE: user,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(sharePort),
    STRATA_TUNNEL_PORT: String(tunnelPort),
    STRATA_WORKSPACE: workspace,
    STRATA_REAL_ENGINE: '0',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    XDG_DATA_HOME: join(home, 'xdg-data'),
    XDG_STATE_HOME: join(home, 'xdg-state'),
    XDG_CONFIG_HOME: join(home, 'xdg-config'),
    ...(dist ? { STRATA_DIST: dist } : {}),
    ...(timeskipDir ? { STRATA_TIMESKIP_DIR: timeskipDir } : {}),
  };

  const child = spawn(process.execPath, args, {
    cwd: HOST_DIR,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  let stdout = '';
  let stderr = '';
  child.stdout.on('data', d => { stdout += String(d); });
  child.stderr.on('data', d => { stderr += String(d); });

  t.after(async () => {
    if (child.exitCode !== null) return;
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
    else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
  });

  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try {
      if ((await fetch(`${base}/api/health`)).ok) break;
    } catch {
      /* not up yet */
    }
    if (child.exitCode !== null) {
      throw new Error(`host exited early (${child.exitCode}):\n${stderr}\n${stdout}`);
    }
    await sleep(100);
  }
  assert.equal(child.exitCode, null, `host failed to stay up:\n${stderr}`);
  return { base, port, child, getStderr: () => stderr };
}

test('staticFile serves normal 200, 206, 416, 404, HEAD and survives unreadable files (200 and 206)', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-static-stream-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dist = join(dir, 'dist');
  mkdirSync(dist, { recursive: true });

  const okFile = join(dist, 'hello.txt');
  writeFileSync(okFile, '0123456789abcdef', 'utf8');

  const unreadableFile = join(dist, 'secret.txt');
  writeFileSync(unreadableFile, 'cannot-read-this-file', 'utf8');
  if (process.platform !== 'win32') {
    chmodSync(unreadableFile, 0o000);
    t.after(() => { try { chmodSync(unreadableFile, 0o600); } catch { /* cleaned up */ } });
  }

  const { base, child, getStderr } = await startHost(t, { dir, dist });

  // Normal 200 GET
  const res200 = await fetch(`${base}/hello.txt`);
  assert.equal(res200.status, 200);
  assert.equal(res200.headers.get('accept-ranges'), 'bytes');
  assert.equal(res200.headers.get('content-length'), '16');
  assert.equal(await res200.text(), '0123456789abcdef');

  // Normal 206 Range GET
  const res206 = await fetch(`${base}/hello.txt`, { headers: { Range: 'bytes=4-9' } });
  assert.equal(res206.status, 206);
  assert.equal(res206.headers.get('content-range'), 'bytes 4-9/16');
  assert.equal(res206.headers.get('content-length'), '6');
  assert.equal(await res206.text(), '456789');

  // Invalid Range -> 416
  const res416 = await fetch(`${base}/hello.txt`, { headers: { Range: 'bytes=99-120' } });
  assert.equal(res416.status, 416);
  assert.equal(res416.headers.get('content-range'), 'bytes */16');

  // Missing asset -> 404
  const res404 = await fetch(`${base}/missing.txt`);
  assert.equal(res404.status, 404);

  // HEAD (full and range)
  const head200 = await fetch(`${base}/hello.txt`, { method: 'HEAD' });
  assert.equal(head200.status, 200);
  assert.equal(head200.headers.get('content-length'), '16');
  assert.equal(await head200.text(), '');

  const head206 = await fetch(`${base}/hello.txt`, { method: 'HEAD', headers: { Range: 'bytes=0-3' } });
  assert.equal(head206.status, 206);
  assert.equal(head206.headers.get('content-range'), 'bytes 0-3/16');
  assert.equal(head206.headers.get('content-length'), '4');
  assert.equal(await head206.text(), '');

  // Unreadable file (chmod 000) on POSIX non-root: both 200 and 206 paths return 403 and keep host alive
  if (process.platform !== 'win32' && process.getuid?.() !== 0) {
    const denied200 = await fetch(`${base}/secret.txt`);
    assert.equal(denied200.status, 403);
    assert.equal((await denied200.json()).error, 'Forbidden');

    const denied206 = await fetch(`${base}/secret.txt`, { headers: { Range: 'bytes=0-5' } });
    assert.equal(denied206.status, 403);
    assert.equal((await denied206.json()).error, 'Forbidden');

    assert.equal(child.exitCode, null);
    assert.doesNotMatch(getStderr(), /fatal uncaughtException/);
    assert.match(getStderr(), /\[strata\] file stream error:/);

    const health = await fetch(`${base}/api/health`);
    assert.equal(health.status, 200);
  }
});

test('GET /api/timeskip/file survives unreadable images and preserves headers for readable images', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-stream-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const timeskipDir = join(dir, 'timeskip');
  const runId = 'cafe0123456789ab';
  const baselineDir = join(timeskipDir, runId, 'baseline');
  mkdirSync(baselineDir, { recursive: true });

  const pngBytes = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
  const okPng = join(baselineDir, 'ok.png');
  const blockedPng = join(baselineDir, 'blocked.png');
  writeFileSync(okPng, pngBytes);
  writeFileSync(blockedPng, pngBytes);

  writeFileSync(join(timeskipDir, runId, 'run.json'), JSON.stringify({
    id: runId,
    checkpoints: [{ id: 'cp1', label: 'baseline', path: baselineDir }],
    selected_checkpoint: null,
    attempts: [],
  }));

  if (process.platform !== 'win32') {
    chmodSync(blockedPng, 0o000);
    t.after(() => { try { chmodSync(blockedPng, 0o600); } catch { /* cleaned up */ } });
  }

  const { base, child, getStderr } = await startHost(t, { dir, timeskipDir });

  // Normal image -> 200 with security headers
  const okRes = await fetch(`${base}/api/timeskip/file?id=${runId}&path=ok.png&version=original`);
  assert.equal(okRes.status, 200);
  assert.equal(okRes.headers.get('content-type'), 'image/png');
  assert.equal(okRes.headers.get('x-content-type-options'), 'nosniff');
  assert.match(okRes.headers.get('content-security-policy') ?? '', /sandbox/);
  assert.deepEqual(Buffer.from(await okRes.arrayBuffer()), pngBytes);

  // Unreadable image -> 403 and host stays alive
  if (process.platform !== 'win32' && process.getuid?.() !== 0) {
    const blockedRes = await fetch(`${base}/api/timeskip/file?id=${runId}&path=blocked.png&version=original`);
    assert.equal(blockedRes.status, 403);
    assert.equal((await blockedRes.json()).error, 'Forbidden');

    assert.equal(child.exitCode, null);
    assert.doesNotMatch(getStderr(), /fatal uncaughtException/);
    assert.match(getStderr(), /\[strata\] file stream error:/);

    const health = await fetch(`${base}/api/health`);
    assert.equal(health.status, 200);
  }
});

test('streamFile maps pre-open ENOENT/EPERM/EIO errors, handles mid-stream errors, and destroys streams on client abort', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-stream-faults-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dist = join(dir, 'dist');
  mkdirSync(dist, { recursive: true });

  writeFileSync(join(dist, 'pre-enoent.txt'), 'placeholder', 'utf8');
  writeFileSync(join(dist, 'pre-eperm.txt'), 'placeholder', 'utf8');
  writeFileSync(join(dist, 'pre-eio.txt'), 'placeholder', 'utf8');
  writeFileSync(join(dist, 'mid-error.txt'), Buffer.alloc(256 * 1024, 'm'));
  writeFileSync(join(dist, 'large-abort.bin'), Buffer.alloc(8 * 1024 * 1024, 'a'));

  const preloadCode = `
import fs from 'node:fs';

const origConstruct = fs.ReadStream.prototype._construct;
fs.ReadStream.prototype._construct = function (callback) {
  const p = String(this.path ?? '');
  if (p.endsWith('pre-enoent.txt')) {
    const err = Object.assign(new Error('ENOENT: injected'), { code: 'ENOENT' });
    process.nextTick(() => callback(err));
    return;
  }
  if (p.endsWith('pre-eperm.txt')) {
    const err = Object.assign(new Error('EPERM: injected'), { code: 'EPERM' });
    process.nextTick(() => callback(err));
    return;
  }
  if (p.endsWith('pre-eio.txt')) {
    const err = Object.assign(new Error('EIO: injected'), { code: 'EIO' });
    process.nextTick(() => callback(err));
    return;
  }
  if (p.endsWith('large-abort.bin')) {
    this.once('close', () => {
      process.stderr.write('[test] large-abort stream closed destroyed=' + String(this.destroyed) + '\\n');
    });
  }
  return origConstruct.call(this, callback);
};

const origRead = fs.ReadStream.prototype._read;
fs.ReadStream.prototype._read = function (n) {
  const p = String(this.path ?? '');
  if (p.endsWith('mid-error.txt')) {
    if (!this._injectedFirstChunk) {
      this._injectedFirstChunk = true;
      this.push(Buffer.from('partial-data-before-error'));
      return;
    }
    const err = Object.assign(new Error('EIO: injected mid-stream'), { code: 'EIO' });
    process.nextTick(() => this.destroy(err));
    return;
  }
  if (p.endsWith('large-abort.bin')) {
    // Pace reads slightly so the client can reliably abort mid-stream before EOF.
    setTimeout(() => {
      if (!this.destroyed) origRead.call(this, n);
    }, 25);
    return;
  }
  return origRead.call(this, n);
};
`;

  const { base, port, child, getStderr } = await startHost(t, { dir, dist, preloadCode });

  // Pre-open ENOENT -> 404
  const r404 = await fetch(`${base}/pre-enoent.txt`);
  assert.equal(r404.status, 404);
  assert.equal((await r404.json()).error, 'Not found');

  // Pre-open EPERM -> 403
  const r403 = await fetch(`${base}/pre-eperm.txt`);
  assert.equal(r403.status, 403);
  assert.equal((await r403.json()).error, 'Forbidden');

  // Pre-open EIO -> 500
  const r500 = await fetch(`${base}/pre-eio.txt`);
  assert.equal(r500.status, 500);
  assert.equal((await r500.json()).error, 'Failed to read file');

  // Mid-stream error after headers + partial bytes -> response aborted/destroyed, host stays alive
  const midResult = await new Promise((resolveReq) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/mid-error.txt' }, res => {
      let body = '';
      res.on('data', chunk => { body += String(chunk); });
      res.on('error', err => resolveReq({ status: res.statusCode, body, aborted: true, err }));
      res.on('aborted', () => resolveReq({ status: res.statusCode, body, aborted: true }));
      res.on('close', () => resolveReq({ status: res.statusCode, body, complete: res.complete }));
    });
    req.on('error', err => resolveReq({ aborted: true, err }));
  });
  assert.equal(midResult.status, 200);
  assert.ok(midResult.aborted || midResult.complete === false, `expected truncated/aborted response, got ${JSON.stringify(midResult)}`);
  assert.match(midResult.body, /partial-data-before-error/);

  // Aborted download -> read stream is destroyed on client disconnect, host stays alive
  await new Promise((resolveAbort, rejectAbort) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/large-abort.bin' }, res => {
      res.once('data', () => {
        req.destroy();
        resolveAbort();
      });
      res.on('error', () => resolveAbort());
    });
    req.on('error', err => {
      if (err.code === 'ECONNRESET' || err.code === 'ABORT_ERR') resolveAbort();
      else rejectAbort(err);
    });
  });

  // Wait briefly for server close handler to run and log stream destruction
  let sawDestroyed = false;
  for (let i = 0; i < 40; i++) {
    if (/\[test\] large-abort stream closed destroyed=true/.test(getStderr())) {
      sawDestroyed = true;
      break;
    }
    await sleep(50);
  }
  assert.ok(sawDestroyed, `expected read stream to be destroyed on client abort; stderr:\n${getStderr()}`);

  assert.equal(child.exitCode, null);
  assert.doesNotMatch(getStderr(), /fatal uncaughtException/);
  assert.doesNotMatch(getStderr(), /ERR_HTTP_HEADERS_SENT/);

  const health = await fetch(`${base}/api/health`);
  assert.equal(health.status, 200);
});
