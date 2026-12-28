// The chat's own folder and opening its files by path.
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, mkdtempSync, mkdirSync, rmSync, writeFileSync, symlinkSync, existsSync, readFileSync, realpathSync } from 'node:fs';
import { tmpdir as osTmpdir } from 'node:os';
// the canonical scratch root: on a Mac the temp folder is /var/folders/..., which the folder policy refuses as a system folder and which
// is /private/var/... once resolved; the tests make their folders under the resolved name (the policy itself is unchanged)
const tmpdir = () => realpathSync(osTmpdir());
import { join } from 'node:path';
import { createChatFolders, openFile, openCommand, resolveChatFile, refusedFolder, SAFE_OPEN_EXTENSIONS } from '../server/chat-files.mjs';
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

test('openFile downgrades executables, scripts, active files, and +x files to folder reveal across platforms while allowing safe files and plain directories', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-safe-open-'));
  try {
    const root = join(dir, 'proj');
    mkdirSync(root);

    const unsafeNames = [
      'demo.bat', 'DEMO.BAT', 'demo.cmd', 'demo.ps1', 'demo.exe', 'DEMO.EXE',
      'demo.vbs', 'demo.js', 'demo.mjs', 'demo.cjs', 'demo.wsf', 'demo.hta',
      'demo.lnk', 'demo.msi', 'demo.scr', 'demo.command', 'demo.tool', 'demo.pkg',
      'demo.sh', 'demo.desktop', 'demo.jar', 'demo.html', 'demo.htm', 'demo.svg',
      'noext',
    ];
    for (const name of unsafeNames) {
      writeFileSync(join(root, name), 'payload', { mode: 0o644 });
      for (const platform of ['win32', 'darwin', 'linux']) {
        const rec = [];
        const r = openFile(root, name, 'app', { platform, recorder: rec });
        assert.equal(r.ok, true);
        assert.equal(r.how, 'folder', `${name} on ${platform} should downgrade how='app' to 'folder'`);
        assert.equal(rec.length, 1);
        if (platform === 'win32') {
          assert.equal(rec[0][0], 'explorer.exe');
          assert.ok(rec[0][1].startsWith('/select,'), `${name} on win32 uses explorer /select`);
        } else if (platform === 'darwin') {
          assert.deepEqual(rec[0].slice(0, 2), ['open', '-R'], `${name} on darwin uses open -R`);
        } else {
          assert.deepEqual(rec[0], ['xdg-open', root], `${name} on linux opens parent folder`);
        }
      }
    }

    // how='browser' allows .html/.htm (non-executable) and downgrades unsafe/other types to 'folder'
    for (const platform of ['win32', 'darwin', 'linux']) {
      const htmlRec = [];
      const htmlRes = openFile(root, 'demo.html', 'browser', { platform, recorder: htmlRec });
      assert.equal(htmlRes.how, 'browser', `demo.html on ${platform} stays browser`);
      assert.match(htmlRec[0].at(-1), /^file:\/\//);

      for (const bad of ['demo.bat', 'demo.exe', 'demo.sh', 'demo.svg', 'demo.js']) {
        const rec = [];
        const r = openFile(root, bad, 'browser', { platform, recorder: rec });
        assert.equal(r.how, 'folder', `${bad} on ${platform} downgrades how='browser' to 'folder'`);
      }
    }

    // Safe non-executable extensions open with how='app' (case-insensitive)
    const safeNames = ['report.pdf', 'REPORT.PDF', 'pic.png', 'PIC.PNG', 'notes.txt', 'readme.md', 'data.csv', 'cfg.json', 'clip.mp4', 'deck.pptx'];
    for (const name of safeNames) {
      assert.ok(SAFE_OPEN_EXTENSIONS.has(name.slice(name.lastIndexOf('.')).toLowerCase()));
      writeFileSync(join(root, name), 'safe', { mode: 0o644 });
      for (const platform of ['win32', 'darwin', 'linux']) {
        const rec = [];
        const r = openFile(root, name, 'app', { platform, recorder: rec });
        assert.equal(r.ok, true);
        assert.equal(r.how, 'app', `${name} on ${platform} should open in app`);
        assert.equal(rec.length, 1);
      }
    }

    // Plain directories remain openable with how='app' and how='folder', while .app bundles downgrade to 'folder'
    const sub = join(root, 'deliverables');
    mkdirSync(sub);
    for (const platform of ['win32', 'darwin', 'linux']) {
      const rec = [];
      assert.equal(openFile(root, 'deliverables', 'app', { platform, recorder: rec }).how, 'app');
      assert.equal(openFile(root, 'deliverables', 'folder', { platform, recorder: rec }).how, 'folder');
    }
    const appBundle = join(root, 'Evil.app');
    mkdirSync(appBundle);
    for (const platform of ['win32', 'darwin', 'linux']) {
      const rec = [];
      const r = openFile(root, 'Evil.app', 'app', { platform, recorder: rec });
      assert.equal(r.how, 'folder', `Evil.app bundle directory on ${platform} must downgrade to folder`);
    }

    // POSIX execute bits (+x) downgrade even allowlisted extensions and extensionless binaries on linux/darwin
    if (process.platform !== 'win32') {
      const execTxt = join(root, 'sneaky.txt');
      const execHtml = join(root, 'sneaky.html');
      const execBin = join(root, 'compiled_bin');
      writeFileSync(execTxt, '#!/bin/sh\necho pwn\n');
      writeFileSync(execHtml, '<h1>hi</h1>');
      writeFileSync(execBin, '#!/bin/sh\necho pwn\n');
      chmodSync(execTxt, 0o755);
      chmodSync(execHtml, 0o755);
      chmodSync(execBin, 0o755);

      for (const platform of ['linux', 'darwin']) {
        const rec1 = [];
        assert.equal(openFile(root, 'sneaky.txt', 'app', { platform, recorder: rec1 }).how, 'folder');
        const rec2 = [];
        assert.equal(openFile(root, 'sneaky.html', 'browser', { platform, recorder: rec2 }).how, 'folder');
        const rec3 = [];
        assert.equal(openFile(root, 'compiled_bin', 'app', { platform, recorder: rec3 }).how, 'folder');
      }
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
