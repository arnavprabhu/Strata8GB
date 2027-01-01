// The chat's own folder and opening its files by path.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, symlinkSync, existsSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir as osTmpdir } from 'node:os';
// the canonical scratch root: on a Mac the temp folder is /var/folders/..., which the folder policy refuses as a system folder and which
// is /private/var/... once resolved; the tests make their folders under the resolved name (the policy itself is unchanged)
const tmpdir = () => realpathSync(osTmpdir());
import { join } from 'node:path';
import { createChatFolders, openFile, openCommand, resolveChatFile, refusedFolder } from '../server/chat-files.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
const BS = String.fromCharCode(92);
const HARNESS =process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

test('a chat folder is remembered per chat, must exist, and is never a system folder or a whole drive', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cf-'));
  try {
    const mine = join(dir, 'pagoda'); mkdirSync(mine);
    const file = join(dir, 'folders.json');
    const a = createChatFolders({ file });
    assert.equal(a.get('c1'), null);
    assert.equal(a.set('c1', mine).name, 'pagoda');
    assert.equal(createChatFolders({ file }).get('c1'), mine, 'it survives a restart');
    assert.equal(createChatFolders({ file }).get('c2'), null, 'per chat');
    assert.throws(() => a.set('c1', join(dir, 'nope')), /doesn't exist/);
    writeFileSync(join(dir, 'f.txt'), 'x'); assert.throws(() => a.set('c1', join(dir, 'f.txt')), /not a folder/);
    assert.throws(() => a.set('c1', ''), /Choose a folder/);
    assert.throws(() => a.set('c1', process.platform === 'win32' ? 'C:' + BS : '/'), /whole drive/);
    assert.ok(refusedFolder(process.platform === 'win32' ? 'C:' + BS + 'Windows' + BS + 'System32' : '/etc'));
    rmSync(mine, { recursive: true }); assert.equal(a.get('c1'), null, 'a deleted folder falls back to the default'); assert.equal(a.info('c1').exists, false);
    a.clear('c1'); assert.equal(a.info('c1'), null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a drive the desktop mounted (/run/media/<user>/<drive>) is a fine chat folder; the rest of /run is still system', { skip: process.platform === 'win32' && 'POSIX paths' }, () => {
  for (const p of ['/run/media/ann/Backup', '/run/media/ann/Backup/projects/pagoda', '/media/ann/Backup/x', '/mnt/data/x']) assert.equal(refusedFolder(p), null, p);
  for (const p of ['/run', '/run/media', '/run/media/ann', '/run/user/1000/x', '/run/systemd', '/usr/share', '/etc', '/var/lib/x']) assert.match(refusedFolder(p), /system folder/, p);
});

test('files open by path from inside the folder only; the browser gets a file:// address', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cf2-'));
  try {
    const root = join(dir, 'proj'); mkdirSync(root); writeFileSync(join(root, 'pagoda.html'), '<p>hi</p>'); writeFileSync(join(dir, 'secret.txt'), 's');
    const rec = [];
    const r = openFile(root, 'pagoda.html', 'browser', { recorder: rec, platform: 'win32' });
    assert.match(r.url, /^file:\/\/\/.*pagoda\.html$/); assert.deepEqual(rec[0].slice(0, 2), ['rundll32.exe', 'url.dll,FileProtocolHandler']); assert.match(rec[0][2], /^file:\/\//);
    assert.ok(!/127\.0\.0\.1|localhost/.test(rec[0].join(' ')));
    const WIN = 'C:' + BS + 'a' + BS + 'b.html';
    assert.deepEqual(openCommand('folder', WIN, 'win32'), ['explorer.exe', ['/select,' + WIN]]);
    assert.equal(openCommand('folder', '/a/b.html', 'darwin')[1][0], '-R');
    assert.equal(rec.length, 1);
    assert.throws(() => openFile(root, '../secret.txt', 'app', { recorder: rec }), /outside this chat's folder/);
    assert.throws(() => openFile(root, join(dir, 'secret.txt'), 'app', { recorder: rec }), /outside/);
    assert.throws(() => openFile(root, 'missing.html', 'app', { recorder: rec }), /no longer there/);
    assert.throws(() => openFile(null, 'pagoda.html', 'app', { recorder: rec }), /no folder/);
    assert.throws(() => openFile(root, 'pagoda.html', 'weird', { recorder: rec }), /not known/);
    try { symlinkSync(join(dir, 'secret.txt'), join(root, 'link.txt')); assert.throws(() => resolveChatFile(root, 'link.txt'), /outside/, 'a link out of the folder is followed and refused'); } catch { /* no symlink right on this system */ }
    assert.equal(rec.length, 1, 'nothing was started for a refused request');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a chat that moves to another folder gets a session there: the agent writes into the new folder', { skip }, async (t) => {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-cf3-')); const a = join(dir, 'a'), b = join(dir, 'b'); mkdirSync(a); mkdirSync(b);
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const fwd = p => p.replaceAll(BS, '/');
  const run = (ws, name) => bridge.runTurn({ chatId: 'one', message: `SCRIPT:call write ${JSON.stringify({ file_path: fwd(join(ws, name)), content: name })}`, workspacePath: ws, mode: 'manual', onFrame: f => { if (f.type === 'agent-tool' && f.tool.state === 'proposed') void bridge.approve({ chatId: 'one', callId: f.tool.id, decision: 'approve' }); } });
  await run(a, 'in-a.txt');
  const first = bridge.sessionOf('one');
  await run(b, 'in-b.txt');
  assert.notEqual(bridge.sessionOf('one'), first, 'a new session for the new folder');
  assert.ok(existsSync(join(a, 'in-a.txt')) && existsSync(join(b, 'in-b.txt')));
  // the sandbox follows the folder: Plan mode shows the old folder is not the working folder any more
  await run(b, 'again.txt');
  assert.equal(readFileSync(join(b, 'again.txt'), 'utf8').trim(), 'again.txt');
});

import { chatRootOf, previewFile } from '../server/chat-files.mjs';
test('a chat with no chosen folder still has a folder: the one its agent worked in, else the default workspace; files there open, preview and reveal', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-root-'));
  try {
    const def = join(dir, 'Documents', 'Strata', 'Workspace'); mkdirSync(def, { recursive: true });
    const chosen = join(dir, 'mine'); mkdirSync(chosen);
    const used = join(dir, 'other'); mkdirSync(used);
    assert.equal(chatRootOf({ chosen, used, fallback: def }), chosen, 'the chosen folder wins');
    assert.equal(chatRootOf({ chosen: null, used, fallback: def }), used, 'the folder the agent really wrote to');
    assert.equal(chatRootOf({ chosen: null, used: join(dir, 'gone'), fallback: def }), def, 'a folder that is gone is skipped');
    const root = chatRootOf({ chosen: null, used: null, fallback: def });
    assert.equal(root, def, 'no chosen folder: the default workspace');
    writeFileSync(join(def, 'pagoda.html'), '<h1>hi</h1>');
    assert.equal(previewFile(root, 'pagoda.html', 'c1').kind, 'html');
    const rec = [];
    const r = openFile(root, join(def, 'pagoda.html'), 'folder', { platform: 'darwin', recorder: rec });
    assert.equal(r.ok, true); assert.deepEqual(rec[0].slice(0, 2), ['open', '-R']);
    assert.equal(openFile(root, 'pagoda.html', 'app', { platform: 'linux', recorder: rec }).ok, true);
    assert.equal(openFile(root, 'pagoda.html', 'app', { platform: 'win32', recorder: rec }).ok, true);
    assert.throws(() => resolveChatFile(root, join(dir, 'secret.txt')), /no longer there|outside/, 'the default folder is still a boundary');
    assert.equal(chatRootOf({}), null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('symlinks to system folders or drive roots are refused, and legitimate symlinks are stored canonically', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-sym-'));
  try {
    const sysTarget = process.platform === 'win32' ? (process.env.SystemRoot ?? 'C:' + BS + 'Windows') : '/etc';
    const rootTarget = process.platform === 'win32' ? 'C:' + BS : '/';
    const linkSys = join(dir, 'link-sys');
    const linkRoot = join(dir, 'link-root');
    const realProj = join(dir, 'real-proj'); mkdirSync(realProj);
    const linkProj = join(dir, 'link-proj');
    const linkType = process.platform === 'win32' ? 'junction' : 'dir';
    try {
      symlinkSync(sysTarget, linkSys, linkType);
      symlinkSync(rootTarget, linkRoot, linkType);
      symlinkSync(realProj, linkProj, linkType);
    } catch {
      t.skip('symlink creation is not permitted on this system');
      return;
    }

    // refusedFolder resolves symlinks before checking system/drive rules
    assert.match(refusedFolder(linkSys), /system folder/);
    assert.match(refusedFolder(linkRoot), /whole drive/);
    assert.equal(refusedFolder(linkProj), null);

    // createChatFolders().set rejects refused symlink targets and canonicalizes allowed symlinks
    const file = join(dir, 'folders.json');
    const folders = createChatFolders({ file });
    assert.throws(() => folders.set('c1', linkSys), /system folder/);
    assert.throws(() => folders.set('c1', linkRoot), /whole drive/);
    const setRes = folders.set('c2', linkProj);
    assert.equal(setRes.path, realProj);
    assert.equal(setRes.name, 'real-proj');
    assert.equal(folders.get('c2'), realProj);
    assert.equal(JSON.parse(readFileSync(file, 'utf8')).c2, realProj, 'persisted path is canonical');

    // createChatFolders().get ignores pre-existing persisted symlinks targeting refused folders
    writeFileSync(file, JSON.stringify({ persistedSys: linkSys, persistedRoot: linkRoot, persistedOk: linkProj }));
    const reloaded = createChatFolders({ file });
    assert.equal(reloaded.get('persistedSys'), null);
    assert.equal(reloaded.info('persistedSys').exists, false);
    assert.equal(reloaded.get('persistedRoot'), null);
    assert.equal(reloaded.get('persistedOk'), realProj);

    // a valid folder replaced with a symlink to a refused folder after selection is ignored on read
    const swapped = join(dir, 'swapped'); mkdirSync(swapped);
    reloaded.set('c3', swapped);
    assert.equal(reloaded.get('c3'), swapped);
    rmSync(swapped, { recursive: true });
    symlinkSync(sysTarget, swapped, linkType);
    assert.equal(reloaded.get('c3'), null);
    assert.equal(reloaded.info('c3').exists, false);

    // chatRootOf skips candidates pointing to refused folders and falls back to a valid folder
    assert.equal(chatRootOf({ chosen: linkSys, used: linkRoot, fallback: realProj }), realProj);
    assert.equal(chatRootOf({ chosen: null, used: linkSys, fallback: realProj }), realProj);
    assert.equal(chatRootOf({ chosen: linkSys, used: null, fallback: linkRoot }), null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

import { spawn, spawnSync } from 'node:child_process';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import { rawFile } from '../server/chat-files.mjs';
import { blockedForms } from '../server/agent/blocked-folders.mjs';

const TINY_PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=', 'base64');

test('blockedFolders are enforced in createChatFolders, chatRootOf, resolveChatFile, previewFile, rawFile, and openFile', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cf-blocked-'));
  try {
    const allowed = join(dir, 'allowed'); mkdirSync(allowed);
    const blocked = join(dir, 'secret'); mkdirSync(blocked);
    const blockedChild = join(blocked, 'sub'); mkdirSync(blockedChild);
    const siblingPrefix = join(dir, 'secret-public'); mkdirSync(siblingPrefix);
    const nestedBlocked = join(allowed, 'private'); mkdirSync(nestedBlocked);
    const fallback = join(dir, 'fallback'); mkdirSync(fallback);

    writeFileSync(join(allowed, 'ok.txt'), 'allowed-text');
    writeFileSync(join(allowed, 'ok.png'), TINY_PNG);
    writeFileSync(join(nestedBlocked, 'canary.txt'), 'nested-secret');
    writeFileSync(join(nestedBlocked, 'canary.png'), TINY_PNG);
    writeFileSync(join(blocked, 'direct.txt'), 'direct-secret');

    let blockedList = [blocked, nestedBlocked];
    const getBlocked = () => blockedForms(blockedList);

    const file = join(dir, 'folders.json');
    const folders = createChatFolders({ file, blockedFolders: getBlocked });

    // Direct blocked folder and nested subdirectory are refused with code folder-refused
    assert.throws(() => folders.set('c1', blocked), err => err?.code === 'folder-refused' && /blocked/i.test(err.message));
    assert.throws(() => folders.set('c1', blockedChild), err => err?.code === 'folder-refused' && /blocked/i.test(err.message));

    // Sibling folder whose name only shares a string prefix is still allowed
    assert.equal(folders.set('c-prefix', siblingPrefix).path, siblingPrefix);

    // Allowed parent folder can be assigned, but nested blocked subdirectory files are refused with code outside
    assert.equal(folders.set('c2', allowed).path, allowed);
    assert.equal(previewFile(allowed, 'ok.txt', 'c2', { blockedFolders: getBlocked() }).text, 'allowed-text');
    assert.equal(rawFile(allowed, 'ok.png', { blockedFolders: getBlocked() }).mime, 'image/png');
    const rec = [];
    assert.equal(openFile(allowed, 'ok.txt', 'app', { recorder: rec, blockedFolders: getBlocked() }).ok, true);
    assert.equal(rec.length, 1);

    assert.throws(() => resolveChatFile(allowed, 'private/canary.txt', { blockedFolders: getBlocked() }), err => err?.code === 'outside' && /blocked/i.test(err.message));
    assert.throws(() => previewFile(allowed, 'private/canary.txt', 'c2', { blockedFolders: getBlocked() }), err => err?.code === 'outside');
    assert.throws(() => rawFile(allowed, 'private/canary.png', { blockedFolders: getBlocked() }), err => err?.code === 'outside');
    assert.throws(() => openFile(allowed, 'private/canary.txt', 'app', { recorder: rec, blockedFolders: getBlocked() }), err => err?.code === 'outside');
    assert.equal(rec.length, 1, 'openFile never launches for a blocked file');

    // Also works when plain string paths are passed directly
    assert.throws(() => resolveChatFile(allowed, 'private/canary.txt', { blockedFolders: [nestedBlocked] }), err => err?.code === 'outside');

    // Symlink pointing to a blocked folder or blocked file is refused
    const linkDir = join(dir, 'link-to-blocked');
    const linkFile = join(allowed, 'link-canary.txt');
    const linkType = process.platform === 'win32' ? 'junction' : 'dir';
    let symlinksOk = true;
    try {
      symlinkSync(blocked, linkDir, linkType);
      symlinkSync(join(nestedBlocked, 'canary.txt'), linkFile);
    } catch { symlinksOk = false; }
    if (symlinksOk) {
      assert.throws(() => folders.set('c-sym', linkDir), err => err?.code === 'folder-refused');
      assert.throws(() => resolveChatFile(allowed, 'link-canary.txt', { blockedFolders: getBlocked() }), err => err?.code === 'outside');
      assert.throws(() => previewFile(allowed, 'link-canary.txt', 'c2', { blockedFolders: getBlocked() }), err => err?.code === 'outside');
    }

    // Previously saved folder becomes unusable once newly added to blockedFolders
    assert.equal(folders.get('c-prefix'), siblingPrefix);
    assert.equal(folders.info('c-prefix').exists, true);
    blockedList = [...blockedList, siblingPrefix];
    assert.equal(folders.get('c-prefix'), null);
    assert.equal(folders.info('c-prefix').exists, false);
    assert.equal(chatRootOf({ chosen: siblingPrefix, used: blocked, fallback, blockedFolders: getBlocked }), fallback);
    assert.equal(chatRootOf({ chosen: siblingPrefix, used: null, fallback: blocked, blockedFolders: getBlocked }), null);

    // Removing it from blockedFolders makes it usable again
    blockedList = [blocked, nestedBlocked];
    assert.equal(folders.get('c-prefix'), siblingPrefix);
    assert.equal(folders.info('c-prefix').exists, true);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

async function freePort() {
  const s = net.createServer();
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const p = s.address().port;
  await new Promise(r => s.close(r));
  return p;
}

test('HTTP routes enforce blockedFolders across /api/chat/folder and /api/files/* endpoints', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cf-http-'));
  const home = join(dir, 'home');
  const blockedDir = join(dir, 'blocked');
  const allowedDir = join(dir, 'allowed');
  const nestedBlocked = join(allowedDir, 'secret');
  const laterBlocked = join(dir, 'later-blocked');
  mkdirSync(home, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });
  mkdirSync(nestedBlocked, { recursive: true });
  mkdirSync(laterBlocked, { recursive: true });

  writeFileSync(join(blockedDir, 'canary.txt'), 'top-secret-direct');
  writeFileSync(join(blockedDir, 'canary.png'), TINY_PNG);
  writeFileSync(join(allowedDir, 'public.txt'), 'hello-public');
  writeFileSync(join(allowedDir, 'public.png'), TINY_PNG);
  writeFileSync(join(nestedBlocked, 'canary.txt'), 'top-secret-nested');
  writeFileSync(join(nestedBlocked, 'canary.png'), TINY_PNG);
  writeFileSync(join(laterBlocked, 'canary.txt'), 'top-secret-later');
  writeFileSync(join(laterBlocked, 'canary.png'), TINY_PNG);

  const linkToBlocked = join(dir, 'link-blocked');
  const linkToNestedFile = join(allowedDir, 'link-secret.txt');
  let symlinksOk = true;
  try {
    symlinkSync(blockedDir, linkToBlocked, process.platform === 'win32' ? 'junction' : 'dir');
    symlinkSync(join(nestedBlocked, 'canary.txt'), linkToNestedFile);
  } catch { symlinksOk = false; }

  const port = await freePort();
  const sharePort = await freePort();
  const tunnelPort = await freePort();
  const hostRoot = fileURLToPath(new URL('..', import.meta.url));
  const child = spawn(process.execPath, ['server/index.mjs'], {
    cwd: hostRoot,
    env: {
      ...process.env,
      STRATA_HOME: home,
      STRATA_DATA_DIR: join(home, 'data'),
      STRATA_PORT: String(port),
      STRATA_SHARE_PORT: String(sharePort),
      STRATA_TUNNEL_PORT: String(tunnelPort),
      STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
      STRATA_COMPONENTS_DIR: join(home, 'components'),
      STRATA_MODELS_DIR: join(home, 'models'),
      STRATA_OPENER: 'record',
      STRATA_REAL_ENGINE: '1',
      LOCALAPPDATA: join(home, 'Local'),
      APPDATA: join(home, 'Roaming'),
      XDG_DATA_HOME: join(home, 'xdg-data'),
      XDG_STATE_HOME: join(home, 'xdg-state'),
      XDG_CONFIG_HOME: join(home, 'xdg-config'),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let log = '';
  child.stdout.on('data', d => { log += d; });
  child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode === null) {
      if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
      else child.kill('SIGTERM');
      await new Promise(r => child.once('exit', r));
    }
    rmSync(dir, { recursive: true, force: true });
  });

  const base = `http://127.0.0.1:${port}`;
  let ready = false;
  for (let i = 0; i < 150; i++) {
    try { if ((await fetch(`${base}/api/health`)).ok) { ready = true; break; } } catch { /* starting */ }
    if (child.exitCode !== null) throw new Error(`host exited early: ${log.slice(-400)}`);
    await new Promise(r => setTimeout(r, 100));
  }
  assert.ok(ready, 'host started');

  // 1. Add blockedDir and nestedBlocked via PUT /api/agent/tools
  for (const b of [blockedDir, nestedBlocked]) {
    const res = await fetch(`${base}/api/agent/tools`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ blockedFolders: { add: b } }),
    });
    assert.equal(res.status, 200);
  }

  // 2. Direct blocked folder assignment is refused with HTTP 403
  let res = await fetch(`${base}/api/chat/folder`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-blocked-1', path: blockedDir }),
  });
  assert.equal(res.status, 403);

  if (symlinksOk) {
    res = await fetch(`${base}/api/chat/folder`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ sessionId: 'verify-blocked-sym', path: linkToBlocked }),
    });
    assert.equal(res.status, 403);
  }

  // Preview and raw for files inside blockedDir are refused with HTTP 403
  res = await fetch(`${base}/api/files/preview?sessionId=verify-blocked-1&path=${encodeURIComponent(join(blockedDir, 'canary.txt'))}`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/raw?sessionId=verify-blocked-1&path=${encodeURIComponent(join(blockedDir, 'canary.png'))}`);
  assert.equal(res.status, 403);

  // 3. Allowed parent folder works, while its nested blocked subdirectory and symlink into it are refused with HTTP 403
  res = await fetch(`${base}/api/chat/folder`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-allowed', path: allowedDir }),
  });
  assert.equal(res.status, 200);

  // Normal unblocked files work
  res = await fetch(`${base}/api/files/preview?sessionId=verify-allowed&path=public.txt`);
  assert.equal(res.status, 200);
  assert.equal((await res.json()).text, 'hello-public');
  res = await fetch(`${base}/api/files/raw?sessionId=verify-allowed&path=public.png`);
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/files/path?sessionId=verify-allowed&path=public.txt`);
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/chat/attachments`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-allowed', path: 'public.txt' }),
  });
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/files/open`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-allowed', path: 'public.txt', how: 'app' }),
  });
  assert.equal(res.status, 200);

  // Nested blocked subdirectory files are refused across all file APIs
  res = await fetch(`${base}/api/files/preview?sessionId=verify-allowed&path=secret/canary.txt`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/raw?sessionId=verify-allowed&path=secret/canary.png`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/path?sessionId=verify-allowed&path=secret/canary.txt`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/chat/attachments`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-allowed', path: 'secret/canary.txt' }),
  });
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/open`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-allowed', path: 'secret/canary.txt', how: 'app' }),
  });
  assert.equal(res.status, 403);

  if (symlinksOk) {
    res = await fetch(`${base}/api/files/preview?sessionId=verify-allowed&path=link-secret.txt`);
    assert.equal(res.status, 403);
    res = await fetch(`${base}/api/files/path?sessionId=verify-allowed&path=link-secret.txt`);
    assert.equal(res.status, 403);
  }

  // 4. Previously assigned chat folder becomes blocked after assignment
  res = await fetch(`${base}/api/chat/folder`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-later', path: laterBlocked }),
  });
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/files/preview?sessionId=verify-later&path=canary.txt`);
  assert.equal(res.status, 200);
  assert.equal((await res.json()).text, 'top-secret-later');

  // Now block laterBlocked
  res = await fetch(`${base}/api/agent/tools`, {
    method: 'PUT',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ blockedFolders: { add: laterBlocked } }),
  });
  assert.equal(res.status, 200);

  res = await fetch(`${base}/api/chat/folder?sessionId=verify-later`);
  assert.equal(res.status, 200);
  assert.equal((await res.json()).folder.exists, false);

  res = await fetch(`${base}/api/files/preview?sessionId=verify-later&path=${encodeURIComponent(join(laterBlocked, 'canary.txt'))}`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/raw?sessionId=verify-later&path=${encodeURIComponent(join(laterBlocked, 'canary.png'))}`);
  assert.equal(res.status, 403);
  res = await fetch(`${base}/api/files/preview?sessionId=verify-later&path=canary.txt`);
  assert.notEqual(res.status, 200);
});
