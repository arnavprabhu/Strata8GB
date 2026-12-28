import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { blockedForms, matchBlockedFolder } from '../server/agent/blocked-folders.mjs';
import { copyProject } from '../server/timeskip-fork.mjs';

const HOST = fileURLToPath(new URL('../server/index.mjs', import.meta.url));
const REPO = fileURLToPath(new URL('../../..', import.meta.url));
const APP_HOST_ROOT = fileURLToPath(new URL('..', import.meta.url));

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function listenFree() {
  const net = await import('node:net');
  const srv = net.createServer();
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const { port } = srv.address();
  await new Promise((r) => srv.close(r));
  return port;
}

async function startHost() {
  const home = await mkdtemp(join(tmpdir(), 'strata-ts-blocked-host-'));
  await mkdir(join(home, 'data'), { recursive: true });
  const timeskipDir = join(home, 'time-skip');
  const port = await listenFree();
  const child = spawn(process.execPath, [HOST], {
    cwd: APP_HOST_ROOT,
    env: {
      ...process.env,
      STRATA_HOME: home,
      STRATA_TIMESKIP_DIR: timeskipDir,
      STRATA_PORT: String(port),
      STRATA_REAL_ENGINE: '0',
    },
    stdio: 'ignore',
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try {
      const res = await fetch(`${base}/api/health`);
      if (res.ok) return { child, base, home, timeskipDir };
    } catch { /* not up yet */ }
    await wait(100);
  }
  child.kill('SIGKILL');
  throw new Error('the host did not become healthy');
}

function findFilesNamed(root, filename) {
  const found = [];
  if (!existsSync(root)) return found;
  const stack = [root];
  while (stack.length) {
    const dir = stack.pop();
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) stack.push(full);
      else if (entry.name === filename) found.push(full);
    }
  }
  return found;
}

test('matchBlockedFolder handles exact, nested, parent, symlink, and Windows drive/case paths', () => {
  const win = blockedForms(['D:\\Private Files', 'E:\\'], {
    platform: 'win32',
    home: 'C:\\Users\\ana',
    realpath: p => p,
    short: p => (p === 'D:\\Private Files' ? 'D:\\PRIVAT~1' : null),
  });
  assert.equal(matchBlockedFolder('d:/PRIVATE FILES', win), 'D:\\Private Files');
  assert.equal(matchBlockedFolder('D:\\private files\\sub\\file.txt', win), 'D:\\Private Files');
  assert.equal(matchBlockedFolder('D:\\PRIVAT~1\\notes', win), 'D:\\Private Files');
  assert.equal(matchBlockedFolder('e:\\', win), 'E:\\');
  assert.equal(matchBlockedFolder('E:\\projects\\app', win), 'E:\\');
  assert.equal(matchBlockedFolder('D:\\Private Filesystem', win), null);
  assert.equal(matchBlockedFolder('D:\\', win, { includeContaining: false }), null);
  assert.equal(matchBlockedFolder('D:\\', win, { includeContaining: true }), 'D:\\Private Files');

  const dir = mkdtempSync(join(tmpdir(), 'strata-match-blocked-'));
  try {
    const blockedDir = join(dir, 'secret');
    const nestedDir = join(blockedDir, 'deep');
    const siblingDir = join(dir, 'secret-other');
    const linkToBlocked = join(dir, 'link-secret');
    mkdirSync(nestedDir, { recursive: true });
    mkdirSync(siblingDir, { recursive: true });
    symlinkSync(blockedDir, linkToBlocked);

    const forms = blockedForms([blockedDir]);
    assert.equal(matchBlockedFolder(blockedDir, forms), blockedDir);
    assert.equal(matchBlockedFolder(nestedDir, forms), blockedDir);
    assert.equal(matchBlockedFolder(linkToBlocked, forms), blockedDir);
    assert.equal(matchBlockedFolder(siblingDir, forms), null);
    assert.equal(matchBlockedFolder(dir, forms, { includeContaining: false }), null);
    assert.equal(matchBlockedFolder(dir, forms, { includeContaining: true }), blockedDir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('copyProject skips blocked subdirectories and symlinks to blocked folders, and refuses blocked roots', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cp-blocked-'));
  try {
    const project = join(dir, 'project');
    const blockedSub = join(project, 'blocked-sub');
    const allowedSub = join(project, 'src');
    mkdirSync(blockedSub, { recursive: true });
    mkdirSync(allowedSub, { recursive: true });
    writeFileSync(join(blockedSub, 'marker.txt'), 'secret');
    writeFileSync(join(allowedSub, 'ok.txt'), 'ok');
    symlinkSync(blockedSub, join(project, 'link-to-blocked'));

    const dest = join(dir, 'copy');
    const forms = blockedForms([blockedSub]);
    await copyProject(project, dest, { blockedFolders: forms });

    assert.ok(existsSync(join(dest, 'src', 'ok.txt')), 'allowed file should be copied');
    assert.ok(!existsSync(join(dest, 'blocked-sub')), 'blocked subdirectory must be skipped');
    assert.ok(!existsSync(join(dest, 'link-to-blocked')), 'symlink to blocked subdirectory must be skipped');
    assert.deepEqual(findFilesNamed(dest, 'marker.txt'), [], 'marker.txt must never be copied');

    await assert.rejects(
      () => copyProject(blockedSub, join(dir, 'copy-direct'), { blockedFolders: forms }),
      /Blocked:/,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('POST /api/timeskip/start (default and legacy) and /api/timeskip/apply enforce refused and blocked folders', { timeout: 60000 }, async () => {
  const { child, base, home, timeskipDir } = await startHost();
  const runDir = mkdtempSync(join(tmpdir(), 'strata-ts-policy-'));
  try {
    const blockedDir = join(runDir, 'blocked-dir');
    const blockedSub = join(blockedDir, 'nested');
    const allowedDir = join(runDir, 'allowed-dir');
    const linkToBlocked = join(runDir, 'link-to-blocked');
    mkdirSync(blockedSub, { recursive: true });
    mkdirSync(allowedDir, { recursive: true });
    writeFileSync(join(blockedDir, 'marker.txt'), 'top-secret');
    writeFileSync(join(allowedDir, 'hello.txt'), 'hello');
    symlinkSync(blockedDir, linkToBlocked);

    const refusedSystem = process.platform === 'win32' ? (process.env.SystemRoot ?? 'C:\\Windows') : '/etc';
    let linkToRefused = null;
    if (process.platform !== 'win32') {
      linkToRefused = join(runDir, 'link-to-etc');
      symlinkSync(refusedSystem, linkToRefused);
    }

    // Configure blockedDir via the real settings endpoint.
    const putRes = await fetch(`${base}/api/agent/tools`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ blockedFolders: { add: blockedDir } }),
    });
    assert.equal(putRes.status, 200, await putRes.text());

    const forbiddenTargets = [
      ['blocked folder', blockedDir],
      ['nested inside blocked folder', blockedSub],
      ['symlink to blocked folder', linkToBlocked],
      ['parent containing blocked folder', runDir],
      ['refused system folder', refusedSystem],
      ...(linkToRefused ? [['symlink to refused system folder', linkToRefused]] : []),
    ];

    // 1. Default fork flow (legacy !== true)
    for (const [label, target] of forbiddenTargets) {
      const r = await fetch(`${base}/api/timeskip/start`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ workspace: target, prompt: `verify ${label}` }),
      });
      const text = await r.text();
      assert.ok(r.status === 400 || r.status === 403, `default start should reject ${label}, got ${r.status}: ${text}`);
    }

    // 2. Legacy flow (legacy: true, useAgent: false)
    for (const [label, target] of forbiddenTargets) {
      const r = await fetch(`${base}/api/timeskip/start`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ workspace: target, prompt: `verify legacy ${label}`, legacy: true, useAgent: false }),
      });
      const text = await r.text();
      assert.ok(r.status === 400 || r.status === 403, `legacy start should reject ${label}, got ${r.status}: ${text}`);
    }

    // Confirm no marker.txt was copied into either Time-skip state directory.
    assert.deepEqual(findFilesNamed(timeskipDir, 'marker.txt'), [], 'no marker.txt under STRATA_TIMESKIP_DIR');
    assert.deepEqual(findFilesNamed(join(home, 'data', 'timeskip-fork'), 'marker.txt'), [], 'no marker.txt under timeskip-fork');

    // 3. POST /api/timeskip/apply with workspace override
    for (const [label, target] of [...forbiddenTargets, ['app ROOT', resolve(APP_HOST_ROOT)]]) {
      const r = await fetch(`${base}/api/timeskip/apply`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ id: 'a'.repeat(32), workspace: target }),
      });
      const text = await r.text();
      assert.ok(r.status === 400 || r.status === 403, `apply should reject ${label}, got ${r.status}: ${text}`);
    }

    // 4. Normal allowed workspace passes folder policy checks (reaches model-required 503 in default flow)
    const okCheck = await fetch(`${base}/api/timeskip/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ workspace: allowedDir, prompt: 'normal workspace check' }),
    });
    assert.equal(okCheck.status, 503, 'allowed workspace should pass folder policy checks and only stop because no model is loaded');
  } finally {
    child.kill('SIGKILL');
    rmSync(runDir, { recursive: true, force: true });
    await rm(home, { recursive: true, force: true });
  }
});
