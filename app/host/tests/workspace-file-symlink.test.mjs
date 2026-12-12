/**
 * GET /api/workspace/file and GET /api/timeskip/file resolve canonical paths with realpathSync
 * before checking root containment so symlinks pointing outside the allowed root are rejected.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function startHost(t, { user, home, workspace, timeskipDir }) {
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_WORKSPACE: workspace,
    STRATA_TIMESKIP_DIR: timeskipDir,
    USERPROFILE: user,
    HOME: user,
    STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: join(home, 'components'),
  };
  const child = spawn(process.execPath, [join(HOST_DIR, 'server', 'index.mjs')], { cwd: HOST_DIR, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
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
    await sleep(200);
  }
  return { base };
}

test('GET /api/workspace/file rejects outside symlinks, returns 404 for broken symlinks, and allows in-root symlinks', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ws-symlink-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const timeskipDir = join(dir, 'timeskip');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(join(workspace, 'nested'), { recursive: true });
  mkdirSync(timeskipDir, { recursive: true });

  const canaryText = 'OUTSIDE_CANARY_SECRET_TEXT';
  const outsideFile = join(dir, 'outside-canary.txt');
  writeFileSync(outsideFile, canaryText);
  const insideFile = join(workspace, 'nested', 'hello.txt');
  writeFileSync(insideFile, 'hello inside workspace');

  try {
    symlinkSync(outsideFile, join(workspace, 'symlink-to-canary.txt'));
    symlinkSync(join(workspace, 'does-not-exist.txt'), join(workspace, 'broken-symlink.txt'));
    symlinkSync(insideFile, join(workspace, 'symlink-to-inside.txt'));
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return;
    }
    throw err;
  }

  const { base } = await startHost(t, { user, home, workspace, timeskipDir });

  // Normal file inside workspace
  const normal = await fetch(`${base}/api/workspace/file?path=nested/hello.txt`);
  assert.equal(normal.status, 200);
  assert.equal((await normal.json()).text, 'hello inside workspace');

  // Symlink pointing outside workspace -> 400, no canary leaked
  const outsideRes = await fetch(`${base}/api/workspace/file?path=symlink-to-canary.txt`);
  assert.equal(outsideRes.status, 400);
  const outsideBody = await outsideRes.text();
  assert.match(outsideBody, /outside the workspace/);
  assert.ok(!outsideBody.includes(canaryText), 'canary content must not be leaked');

  // Lexical traversal -> 400, no canary leaked
  const traversalRes = await fetch(`${base}/api/workspace/file?path=../outside-canary.txt`);
  assert.equal(traversalRes.status, 400);
  const traversalBody = await traversalRes.text();
  assert.match(traversalBody, /outside the workspace/);
  assert.ok(!traversalBody.includes(canaryText));

  // Broken symlink -> 404
  const brokenRes = await fetch(`${base}/api/workspace/file?path=broken-symlink.txt`);
  assert.equal(brokenRes.status, 404);
  assert.match(await brokenRes.text(), /doesn't exist/);

  // Symlink pointing to a file inside the same workspace -> 200
  const insideRes = await fetch(`${base}/api/workspace/file?path=symlink-to-inside.txt`);
  assert.equal(insideRes.status, 200);
  assert.equal((await insideRes.json()).text, 'hello inside workspace');
});

test('GET /api/timeskip/file rejects outside symlinks and broken symlinks while allowing in-root symlinks', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-symlink-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const timeskipDir = join(dir, 'timeskip');
  const runId = 'deadbeef12345678';
  const baselineDir = join(timeskipDir, runId, 'baseline');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });
  mkdirSync(join(baselineDir, 'img'), { recursive: true });

  const canaryPng = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 99, 97, 110, 97, 114, 121]);
  const insidePng = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 105, 110, 115, 105, 100, 101]);
  const outsidePng = join(dir, 'outside-canary.png');
  writeFileSync(outsidePng, canaryPng);
  const insideFile = join(baselineDir, 'img', 'ok.png');
  writeFileSync(insideFile, insidePng);

  writeFileSync(join(timeskipDir, runId, 'run.json'), JSON.stringify({
    id: runId,
    checkpoints: [{ id: 'cp1', label: 'baseline', path: baselineDir }],
    selected_checkpoint: null,
    attempts: [],
  }));

  try {
    symlinkSync(outsidePng, join(baselineDir, 'symlink-to-canary.png'));
    symlinkSync(join(baselineDir, 'missing.png'), join(baselineDir, 'broken-symlink.png'));
    symlinkSync(insideFile, join(baselineDir, 'symlink-to-inside.png'));
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return;
    }
    throw err;
  }

  const { base } = await startHost(t, { user, home, workspace, timeskipDir });

  // Symlink pointing outside baseline root -> 404, no canary bytes
  const outsideRes = await fetch(`${base}/api/timeskip/file?id=${runId}&path=symlink-to-canary.png&version=original`);
  assert.equal(outsideRes.status, 404);
  const outsideBytes = Buffer.from(await outsideRes.arrayBuffer());
  assert.ok(!outsideBytes.includes(canaryPng), 'canary PNG bytes must not be leaked');

  // Broken symlink -> 404
  const brokenRes = await fetch(`${base}/api/timeskip/file?id=${runId}&path=broken-symlink.png&version=original`);
  assert.equal(brokenRes.status, 404);

  // Symlink pointing inside baseline root -> 200 with exact PNG bytes
  const insideRes = await fetch(`${base}/api/timeskip/file?id=${runId}&path=symlink-to-inside.png&version=original`);
  assert.equal(insideRes.status, 200);
  assert.equal(insideRes.headers.get('content-type'), 'image/png');
  assert.deepEqual(Buffer.from(await insideRes.arrayBuffer()), insidePng);
});
