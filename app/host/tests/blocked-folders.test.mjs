/**
 * #5737: blocked folders (Settings -> Tools). Every tool call that names a file or folder inside one is refused by the approval gate, in
 * every mode, before anything runs; the reply says which folder; the person adds and removes folders in Settings.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { blockedForms, checkFolder, shortName } from '../server/agent/blocked-folders.mjs';
import { BLOCKED_REASON, apply, blockedDecision, blockedFolderIn, inject as gateInject, pathForm } from '../server/agent/plugins/strata-gate.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { TurnProjector } from '../server/agent/events.mjs';

const win = folders => blockedForms(folders, { platform: 'win32', home: 'C:\\Users\\ana', realpath: p => p, short: p => (p === 'D:\\Private Files' ? 'D:\\PRIVAT~1' : null) });
const call = (name, args) => ({ name, arguments: args });

test('what the person enters: a drive, a folder on one, a share; anything else is refused in words', () => {
  assert.deepEqual(checkFolder('d:', 'win32'), { folder: 'D:\\' });
  assert.deepEqual(checkFolder(' "d:/Private Files/" ', 'win32'), { folder: 'D:\\Private Files' });
  assert.deepEqual(checkFolder('\\\\nas\\share\\x', 'win32'), { folder: '\\\\nas\\share\\x' });
  for (const bad of ['', 'Private', '..\\x', 'C', 'C:x']) assert.ok(checkFolder(bad, 'win32').error, bad);
  assert.deepEqual(checkFolder('/home/ana/secret/', 'linux'), { folder: '/home/ana/secret' });
  assert.ok(checkFolder('secret', 'linux').error);
});

test('the spellings that reach the same folder', () => {
  const [p] = win(['D:\\Private Files']);
  assert.deepEqual(p.shown, 'D:\\Private Files');
  for (const f of ['d:/private files', 'd:/privat~1', '/mnt/d/private files', '/d/private files']) assert.ok(p.forms.includes(f), f);
  const [h] = win(['C:\\Users\\ana\\Secret']);
  for (const f of ['c:/users/ana/secret', '~/secret', '%userprofile%/secret', '$env:userprofile/secret', '$home/secret']) assert.ok(h.forms.includes(f), f);
  const [d] = win(['E:\\']);
  assert.deepEqual(d.forms.sort(), ['/mnt/e', 'e:']);
  assert.equal(pathForm('C:\\Work\\..\\Private\\.\\a.txt'), 'c:/private/a.txt');
});

test('a call that names a blocked folder in any argument is found; near misses are not', () => {
  const b = win(['D:\\Private Files', 'C:\\Users\\ana\\Secret', 'E:\\']);
  const hit = [
    call('read', { file_path: 'D:\\Private Files\\notes.txt' }),
    call('read', { file_path: 'd:/private files' }),
    call('pwsh', { command: 'Get-Content "D:\\PRIVAT~1\\a.txt"' }),
    call('bash', { command: 'cat /mnt/d/Private\\ Files/a.txt; cat "/mnt/d/private files/b"' }),
    call('pwsh', { command: 'dir $env:USERPROFILE\\Secret' }),
    call('bash', { command: 'ls ~/Secret' }),
    call('write', { path: 'C:\\Work\\..\\Users\\ana\\Secret\\x.md', content: 'x' }),
    call('mcp__custom-x__tool', { nested: { deep: ['E:\\movies'] } }),
    call('pwsh', { command: 'Set-Location E:' }),
  ];
  for (const c of hit) assert.ok(blockedFolderIn(c, b), JSON.stringify(c.arguments));
  const miss = [
    call('read', { file_path: 'D:\\Private Filesystem\\a' }),
    call('read', { file_path: 'D:\\Public\\a' }),
    call('pwsh', { command: 'Write-Output "he said: hello"' }),
    call('read', { file_path: 'C:\\Users\\ana\\Secrets.txt' }),
    call('pwsh', { command: 'Get-Date' }),
  ];
  for (const c of miss) assert.equal(blockedFolderIn(c, b), null, JSON.stringify(c.arguments));
  assert.equal(blockedFolderIn(hit[0], []), null, 'nothing blocked: nothing found');
});

test('the gate refuses it in every mode, helpers and run_code included, before the mode decides', async () => {
  const blocked = win(['D:\\Private Files']);
  for (const preset of ['strata-manual', 'strata-plan', 'strata-bypass']) {
    let handler = null;
    apply({ on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; }, inject: () => {}, sessions: { get: () => null },
            permissionPresets: { current: () => preset }, approval: { overrideOf: () => null } }, { blocked });
    let ran = false;
    const next = async () => { ran = true; return { kind: 'allow' }; };
    const session = { header: {}, append: () => {} };
    for (const name of ['read', 'run_code']) {
      const d = await handler({ name, arguments: { file_path: 'D:\\Private Files\\a.txt', code: 'open("D:/Private Files/a")' }, agent: { session } }, next);
      assert.equal(d.kind, 'deny', `${preset} ${name}`);
      assert.equal(d.reason, `${BLOCKED_REASON} (D:\\Private Files)`);
    }
    assert.equal(ran, false, `${preset}: nothing further decided or ran`);
    const ok = await handler({ name: 'read', arguments: { file_path: 'D:\\Public\\a.txt' }, agent: { session } }, next);
    assert.notEqual(ok.kind, 'deny', `${preset}: other folders as before`);
  }
});

test('Settings: add, refuse a non-path, keep no doubles, remove; the gate gets the spellings', () => {
  let saved = {};
  const tools = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: mkdtempSync(join(tmpdir(), 'strata-blocked-')), platform: 'win32' });
  assert.deepEqual(tools.view().blockedFolders, [], 'none by default');
  assert.deepEqual(tools.update({ blockedFolders: { add: 'd:/Private Files' } }).blockedFolders, ['D:\\Private Files']);
  assert.deepEqual(tools.update({ blockedFolders: { add: 'D:\\private files\\' } }).blockedFolders, ['D:\\Private Files'], 'the same folder once');
  assert.throws(() => tools.update({ blockedFolders: { add: 'Private' } }), /full path/);
  const forms = tools.profileView().blockedFolders;
  assert.equal(forms[0].shown, 'D:\\Private Files'); assert.ok(forms[0].forms.includes('d:/private files'));
  const gate = JSON.parse(buildProfile({ local: [], connections: [], tools: { ...tools.profileView(), off: new Set() } }).patch.split('\n').slice(1).join('\n'));
  assert.ok(JSON.stringify(gate).includes('"blocked":[{"shown":"D:\\\\Private Files"'), 'the gate is told');
  assert.deepEqual(tools.update({ blockedFolders: { remove: 'D:\\Private Files' } }).blockedFolders, []);
});

test('the reply says which folder was blocked, once, in the person\'s language', () => {
  const p = new TurnProjector({ startedAt: 0 });
  const ev = (type, data, seq) => ({ type: 'event', event: { type, seq, time: 1000, data } });
  p.consume(ev('tool/call', { callId: 'c1', name: 'read', arguments: JSON.stringify({ file_path: 'D:\\Private Files\\a' }) }, 1));
  const out = p.consume(ev('tool/result', { message: { toolCallId: 'c1', isError: true, content: [{ type: 'text', text: `Error: ${BLOCKED_REASON} (D:\\Private Files)` }] } }, 2));
  const line = out.filter(f => f.type === 'delta');
  assert.equal(line.length, 1);
  assert.deepEqual({ key: line[0].key, values: line[0].values, text: line[0].text },
    { key: 'Blocked: {0} is in your blocked folders (Settings → Tools).', values: ['D:\\Private Files'], text: '\n\nBlocked: D:\\Private Files is in your blocked folders (Settings → Tools).' });
});

test('relative paths, relative shell commands, and blocked session cwd are refused across all modes', async () => {
  assert.ok(gateInject.includes('workingDirectory'), 'strata-gate injects workingDirectory');
  const wsDir = mkdtempSync(join(tmpdir(), 'strata-rel-blocked-'));
  const privateDir = resolve(wsDir, 'private');
  const publicDir = resolve(wsDir, 'public');
  const subDir = resolve(wsDir, 'sub');
  mkdirSync(privateDir);
  mkdirSync(publicDir);
  mkdirSync(subDir);
  writeFileSync(join(privateDir, 'canary.txt'), 'secret');
  writeFileSync(join(publicDir, 'ok.txt'), 'ok');
  const blocked = blockedForms([privateDir]);

  // Direct blockedFolderIn checks with cwd
  for (const [exec, cwd] of [
    [call('read', { file_path: 'private/canary.txt' }), wsDir],
    [call('read', { file_path: './private/canary.txt' }), wsDir],
    [call('read', { file_path: '../private/canary.txt' }), subDir],
    [call('bash', { command: 'cat ./private/canary.txt' }), wsDir],
    [call('bash', { command: 'cat -n "private/canary.txt"; echo done' }), wsDir],
    [call('bash', { command: 'head --lines=5 ../private/canary.txt' }), subDir],
    [call('bash', { command: 'ls' }), privateDir],
    [call('glob', { pattern: '*' }), privateDir],
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, cwd), privateDir, `${JSON.stringify(exec.arguments)} @ ${cwd}`);
  }

  // Non-blocked relative paths and plain text / flags must not false-positive
  for (const [exec, cwd] of [
    [call('read', { file_path: 'public/ok.txt' }), wsDir],
    [call('read', { file_path: './public/ok.txt' }), wsDir],
    [call('read', { file_path: 'private-docs/readme.md' }), wsDir],
    [call('bash', { command: 'cat -n ./public/ok.txt' }), wsDir],
    [call('bash', { command: 'echo "this is a private note"' }), wsDir],
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, cwd), null, `should allow ${JSON.stringify(exec.arguments)}`);
  }

  // Full gate hook check across Plan, Manual, and Bypass modes (including reproduction script cases)
  const signal = new AbortController().signal;
  for (const preset of ['strata-plan', 'strata-manual', 'strata-bypass']) {
    let handler = null;
    apply({
      on: (name, fn) => { if (name === 'tools/pre-execute') handler = fn; },
      inject: () => {},
      sessions: { get: () => null },
      permissionPresets: { current: () => preset },
      approval: { overrideOf: () => null },
      workingDirectory: { get: () => wsDir },
    }, { blocked });
    const session = { header: { cwd: wsDir }, append: () => {} };
    let ran = false;
    const next = async () => { ran = true; return { kind: 'allow' }; };

    for (const args of [
      { name: 'read', arguments: { file_path: 'private/canary.txt' } },
      { name: 'read', arguments: { file_path: './private/canary.txt' } },
      { name: 'bash', arguments: { command: 'cat ./private/canary.txt' } },
    ]) {
      const decision = await handler({ ...args, agent: { session }, signal }, next);
      assert.equal(decision.kind, 'deny', `${preset} ${JSON.stringify(args)}`);
    }
    assert.equal(ran, false, `${preset}: blocked relative call must not reach next()`);

    // Sibling subdirectory traversal (../private/canary.txt) via session.header.cwd fallback when workingDirectory throws
    let fallbackHandler = null;
    apply({
      on: (name, fn) => { if (name === 'tools/pre-execute') fallbackHandler = fn; },
      inject: () => {},
      sessions: { get: () => null },
      permissionPresets: { current: () => preset },
      approval: { overrideOf: () => null },
      workingDirectory: { get: () => { throw new Error('unavailable'); } },
    }, { blocked });
    const subSession = { header: { cwd: subDir }, append: () => {} };
    const traversal = await fallbackHandler({ name: 'read', arguments: { file_path: '../private/canary.txt' }, agent: { session: subSession }, signal }, next);
    assert.equal(traversal.kind, 'deny', `${preset}: ../private/canary.txt via header.cwd fallback`);

    // Session cwd inside a blocked folder denies calls even with no path argument
    const insideSession = { header: { cwd: privateDir }, append: () => {} };
    const inBlockedCwd = await fallbackHandler({ name: 'bash', arguments: { command: 'ls' }, agent: { session: insideSession }, signal }, next);
    assert.equal(inBlockedCwd.kind, 'deny', `${preset}: cwd inside blocked folder`);

    // Non-blocked relative path is not denied by blocked-folder check
    const allowed = await handler({ name: 'read', arguments: { file_path: 'public/ok.txt' }, agent: { session }, signal }, next);
    assert.notEqual(allowed.kind, 'deny', `${preset}: non-blocked relative path stays allowed`);
  }

  // Symlink pointing to a blocked folder is caught via realpathSync.native
  const linkDir = join(wsDir, 'alias');
  try {
    symlinkSync(privateDir, linkDir, 'dir');
    assert.equal(blockedFolderIn(call('read', { file_path: 'alias/canary.txt' }), blocked, wsDir), privateDir);
    assert.equal(blockedFolderIn(call('bash', { command: 'ls' }), blocked, linkDir), privateDir);
  } catch {
    // Symlink creation may require elevated privileges on some Windows setups.
  }

  // Windows-style relative paths and blocked cwd work across platforms
  const winBlocked = win(['D:\\Private Files']);
  assert.equal(blockedFolderIn(call('read', { file_path: '..\\Private Files\\notes.txt' }), winBlocked, 'D:\\Work'), 'D:\\Private Files');
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-Content "..\\Private Files\\a.txt"' }), winBlocked, 'D:\\Work'), 'D:\\Private Files');
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-ChildItem' }), winBlocked, 'D:\\Private Files'), 'D:\\Private Files');
  assert.equal(blockedFolderIn(call('read', { file_path: 'Public\\notes.txt' }), winBlocked, 'D:\\Work'), null);
});

test('win32 checkFolder rejects quotes and illegal Windows path characters while keeping valid folder characters', () => {
  for (const bad of [
    'C:\\folder" & echo STRATA_CMDI_MARKER & rem ',
    '"C:\\folder" & echo STRATA_CMDI_MARKER & rem "',
    'D:\\Private<1>',
    'D:\\Private>1',
    'D:\\Private|pipe',
    'D:\\Private?name',
    'D:\\Private*glob',
    'D:\\Private\tname',
    'D:\\Private\x1fname',
    '\\\\nas\\share\\"bad',
  ]) {
    assert.ok(checkFolder(bad, 'win32').error, `should reject: ${JSON.stringify(bad)}`);
  }
  assert.deepEqual(checkFolder('D:\\R&D (2026)\\100% Private', 'win32'), { folder: 'D:\\R&D (2026)\\100% Private' });
  assert.deepEqual(checkFolder(' "D:\\R&D (2026)\\100% Private\\" ', 'win32'), { folder: 'D:\\R&D (2026)\\100% Private' });
});

test('shortName passes the folder out-of-band via env with shell: false and never uses cmd.exe interpolation', () => {
  const calls = [];
  const fakeSpawn = (file, args, opts) => {
    calls.push({ file, args, opts });
    return { status: 0, stdout: 'D:\\RD2026~1\\100PRI~1\r\n' };
  };
  const folder = 'D:\\R&D (2026)\\100% Private';
  const resolved = shortName(folder, { spawn: fakeSpawn });
  assert.equal(resolved, 'D:\\RD2026~1\\100PRI~1');
  assert.equal(calls.length, 1);
  assert.equal(calls[0].file, 'powershell.exe');
  assert.equal(calls[0].opts.shell, false);
  assert.equal(calls[0].opts.windowsHide, true);
  assert.equal(calls[0].opts.env.STRATA_SHORT_PATH, folder);
  for (const arg of calls[0].args) {
    assert.ok(!arg.includes(folder), `folder must not be interpolated into argv: ${arg}`);
  }
  assert.equal(shortName(folder, { spawn: () => ({ status: 1, stdout: '' }) }), null);
  assert.equal(shortName('\\\\nas\\share\\x', { spawn: () => ({ status: 0, stdout: '\\\\nas\\share\\x\r\n' }) }), null);
  assert.equal(shortName(folder, { spawn: () => { throw new Error('ENOENT'); } }), null);

  const [entry] = blockedForms([folder], { platform: 'win32', home: 'C:\\Users\\ana', realpath: p => p, short: p => shortName(p, { spawn: fakeSpawn }) });
  assert.ok(entry.forms.includes('d:/r&d (2026)/100% private'));
  assert.ok(entry.forms.includes('d:/rd2026~1/100pri~1'));
});

test('Settings rejects command-injection payloads and drops invalid saved entries during normalization', () => {
  const inertInput = 'C:\\folder" & echo STRATA_CMDI_MARKER & rem ';
  let saved = { blockedFolders: [inertInput, 'D:\\R&D (2026)\\100% Private'] };
  const tools = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: mkdtempSync(join(tmpdir(), 'strata-blocked-cmdi-')), platform: 'win32' });
  assert.deepEqual(tools.view().blockedFolders, ['D:\\R&D (2026)\\100% Private']);
  assert.throws(() => tools.update({ blockedFolders: { add: inertInput } }), /full path/);
  const forms = tools.profileView().blockedFolders;
  assert.equal(forms.length, 1);
  assert.equal(forms[0].shown, 'D:\\R&D (2026)\\100% Private');
});

test('obfuscated shell commands (globs, POSIX backslashes, inline quotes) are denied across Plan, Manual, and Bypass modes', async () => {
  const wsDir = mkdtempSync(join(tmpdir(), 'strata-obf-blocked-'));
  const blockedDir = resolve(wsDir, 'secret');
  const siblingDir = resolve(wsDir, 'secret-public');
  const publicDir = resolve(wsDir, 'public');
  const subDir = resolve(wsDir, 'sub');
  mkdirSync(blockedDir);
  mkdirSync(siblingDir);
  mkdirSync(publicDir);
  mkdirSync(subDir);
  writeFileSync(join(blockedDir, 'canary.txt'), 'top-secret');
  writeFileSync(join(siblingDir, 'ok.txt'), 'sibling-ok');
  writeFileSync(join(publicDir, 'ok.txt'), 'public-ok');
  const blocked = blockedForms([blockedDir]);

  // Absolute obfuscated paths (with and without cwd)
  const globCmd = `cat ${blockedDir.replace(/secret$/, 'sec*et')}/canary.txt`;
  const qmarkCmd = `cat ${blockedDir.replace(/secret$/, 'sec?et')}/canary.txt`;
  const classCmd = `cat ${blockedDir.replace(/secret$/, 'sec[r]et')}/canary.txt`;
  const rangeCmd = `cat ${blockedDir.replace(/secret$/, 'sec[a-z]et')}/canary.txt`;
  const negClassCmd = `cat ${blockedDir.replace(/secret$/, 'sec[!x]et')}/canary.txt`;
  const parentGlobCmd = `cat ${wsDir.replace(/[^/]+$/, '*')}/secret/canary.txt`;
  const prefixGlobCmd = `cat ${wsDir}/sec*`;
  const doubleStarNamedCmd = `cat ${tmpdir()}/**/secret/canary.txt`;
  const backslashCmd = `cat ${blockedDir.replace(/secret$/, 'sec\\ret')}/canary.txt`;
  const multiBackslashCmd = `cat ${blockedDir.replace(/secret$/, 's\\ec\\re\\t')}/canary.txt`;
  const inlineSingleQuoteCmd = `cat ${blockedDir.replace(/secret$/, "sec'r'et")}/canary.txt`;
  const inlineDoubleQuoteCmd = `cat ${blockedDir.replace(/secret$/, 'sec""ret')}/canary.txt`;
  const adjacentDoubleQuoteCmd = `cat "${blockedDir.replace(/secret$/, 'sec""ret')}/canary.txt"`;
  const mixedFlagQuoteCmd = `head --lines=5 --file=${blockedDir.replace(/secret$/, "sec'r'et")}/canary.txt`;

  const mustDenyAbs = [
    globCmd, qmarkCmd, classCmd, rangeCmd, negClassCmd,
    parentGlobCmd, prefixGlobCmd, doubleStarNamedCmd,
    backslashCmd, multiBackslashCmd, inlineSingleQuoteCmd, inlineDoubleQuoteCmd,
    adjacentDoubleQuoteCmd, mixedFlagQuoteCmd,
  ];
  for (const cmd of mustDenyAbs) {
    const exec = call('bash', { command: cmd });
    assert.equal(blockedFolderIn(exec, blocked, wsDir), blockedDir, `with cwd must deny: ${cmd}`);
    assert.equal(blockedFolderIn(exec, blocked, null), blockedDir, `without cwd must deny: ${cmd}`);
  }

  // Relative obfuscated paths resolved from cwd
  for (const [exec, cwd] of [
    [call('bash', { command: 'cat ./sec*et/canary.txt' }), wsDir],
    [call('bash', { command: 'cat ../sec?et/canary.txt' }), subDir],
    [call('bash', { command: 'cat ./sec[r]et/canary.txt' }), wsDir],
    [call('bash', { command: 'cat ./sec\\ret/canary.txt' }), wsDir],
    [call('bash', { command: "cat ./sec'r'et/canary.txt" }), wsDir],
    [call('bash', { command: 'cat ./sec""ret/canary.txt' }), wsDir],
    [call('glob', { pattern: 'sec*et/*' }), wsDir],
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, cwd), blockedDir, `relative must deny: ${JSON.stringify(exec.arguments)} @ ${cwd}`);
  }

  // Symlink + glob combination
  const linkDir = join(wsDir, 'alias');
  try {
    symlinkSync(blockedDir, linkDir, 'dir');
    assert.equal(blockedFolderIn(call('bash', { command: 'cat alias/can*' }), blocked, wsDir), blockedDir);
  } catch {
    // Symlink creation may require elevated privileges on some Windows setups.
  }

  // Benign commands and non-blocked globs (including sibling secret-public) must remain allowed
  for (const [exec, cwd] of [
    [call('bash', { command: `cat ${siblingDir}/ok.txt` }), wsDir],
    [call('bash', { command: `cat ${siblingDir}/*` }), wsDir],
    [call('bash', { command: `cat ${wsDir}/secret-*/ok.txt` }), wsDir],
    [call('bash', { command: `cat ${wsDir}/sec*-public/ok.txt` }), wsDir],
    [call('bash', { command: `cat ${publicDir}/*.txt` }), wsDir],
    [call('bash', { command: `cat ${publicDir}/**/ok.txt` }), wsDir],
    [call('bash', { command: 'cat ./public/*.txt' }), wsDir],
    [call('bash', { command: 'ls ./secret-public/*' }), wsDir],
    [call('glob', { pattern: 'public/*.txt' }), wsDir],
    [call('glob', { pattern: '*.txt' }), wsDir],
    [call('bash', { command: 'cat ./public/ok.txt', description: 'Read * files' }), wsDir],
    [call('glob', { pattern: '**/*.ts' }), publicDir],
    [call('grep', { pattern: 'TODO', glob: '**/*.js' }), publicDir],
    [call('bash', { command: "rg TODO -g '**/*.ts'" }), publicDir],
    [call('glob', { pattern: '**/*.ts' }), null],
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, cwd), null, `must allow: ${JSON.stringify(exec.arguments)} @ ${cwd}`);
  }

  // Windows paths (pwsh / isWinPath(cwd)): backslashes stay path separators, globs still caught
  const winBlocked = win(['D:\\Private Files', 'C:\\Users\\ana\\Secret']);
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-Content D:\\Private*\\a.txt' }), winBlocked, 'D:\\Work'), 'D:\\Private Files');
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-Content ..\\Private?Files\\a.txt' }), winBlocked, 'D:\\Work'), 'D:\\Private Files');
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-Content D:\\Public\\*.txt' }), winBlocked, 'D:\\Work'), null);
  assert.equal(blockedFolderIn(call('pwsh', { command: 'Get-Content D:\\Private Filesystem\\*.txt' }), winBlocked, 'D:\\Work'), null);

  // Full tools/pre-execute hook verification across Plan, Manual, and Bypass modes
  const session = { header: { cwd: wsDir }, append: () => {} };
  for (const preset of ['strata-plan', 'strata-manual', 'strata-bypass']) {
    let hook = null;
    apply({
      on: (name, fn) => { if (name === 'tools/pre-execute') hook = fn; },
      inject: () => {},
      sessions: { get: () => null },
      permissionPresets: { current: () => preset },
      approval: { overrideOf: () => null },
      workingDirectory: { get: () => wsDir },
    }, { blocked });
    let ran = false;
    const nextAllow = async () => { ran = true; return { kind: 'allow' }; };
    for (const cmd of [globCmd, qmarkCmd, classCmd, backslashCmd, inlineSingleQuoteCmd, inlineDoubleQuoteCmd]) {
      const res = await hook({ name: 'bash', arguments: { command: cmd }, agent: { session } }, nextAllow);
      assert.equal(res.kind, 'deny', `${preset} must deny: ${cmd}`);
    }
    assert.equal(ran, false, `${preset}: blocked obfuscated commands must never reach next()`);

    const ok = await hook({ name: 'bash', arguments: { command: `cat ${publicDir}/*.txt` }, agent: { session } }, nextAllow);
    assert.notEqual(ok.kind, 'deny', `${preset}: non-blocked glob must not be denied`);
  }
});

test('filters and globs that only could reach a blocked folder below the cwd stay allowed (cwd above the folder)', () => {
  const wsDir = mkdtempSync(join(tmpdir(), 'strata-filter-blocked-'));
  const blockedDir = resolve(wsDir, 'secret');
  mkdirSync(blockedDir);
  mkdirSync(resolve(wsDir, 'src'));
  writeFileSync(join(blockedDir, 'canary.txt'), 'top-secret');
  const blocked = blockedForms([blockedDir]);
  // The cwd is above the blocked folder: a filter or a "**"/"*" only could expand into it. Plain grep/ls of the cwd is allowed too.
  for (const exec of [
    call('glob', { pattern: '**/*.ts' }),
    call('glob', { pattern: '*/' }),
    call('glob', { pattern: '**/canary.txt' }),
    call('grep', { pattern: 'TODO', glob: '**/*.js' }),
    call('grep', { pattern: 'se*', path: '.' }),
    call('bash', { command: "rg TODO -g '**/*.ts'" }),
    call('bash', { command: "rg TODO -g 's*' --iglob 'sec*' --glob=s*" }),
    call('bash', { command: "grep -r TODO --include='s*' ." }),
    call('bash', { command: "find . -name 's*' -type f" }),
    call('bash', { command: "cd src && rg TODO -g 'sec*'" }),
    call('bash', { command: 'ls */' }),
    call('bash', { command: 'ls -d *' }),
    call('bash', { command: "git ls-files '*.ts'" }),
    call('bash', { command: 'grep -r TODO .' }),
    call('write', { path: 'notes.md', content: '*' }),
    call('write', { path: 'notes.md', content: 's*' }),
    call('edit', { path: 'notes.md', oldText: 'x', newText: 's*' }),
    call('edit', { path: 'notes.md', edits: [{ oldText: 'x', newText: 'sec*et' }] }),
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, wsDir), null, `must allow: ${JSON.stringify(exec.arguments)}`);
  }
  // A glob whose literal part names the blocked folder itself is still refused.
  for (const exec of [
    call('glob', { pattern: 'sec*et/*' }),
    call('glob', { pattern: `${wsDir}/sec*/**` }),
    call('bash', { command: 'ls s*/' }),
    call('bash', { command: `cat ${wsDir}/sec?et/canary.txt` }),
    call('bash', { command: `cat ${wsDir.replace(/[^/]+$/, '*')}/secret/canary.txt` }),
    call('bash', { command: "cat sec'r'et/canary.txt" }),
    call('bash', { command: 'cat sec\\ret/canary.txt' }),
    // Filter options are only filters for their own command, matched case-sensitively, and only their value is exempt.
    call('bash', { command: `ls -g ${wsDir}/sec*et` }),
    call('bash', { command: `ls -G ${wsDir}/sec*et` }),
    call('bash', { command: 'ls -g sec*et' }),
    call('bash', { command: 'ls --include sec*et' }),
    call('bash', { command: "rg TODO -g '*.ts' sec*et" }),
    call('bash', { command: "rg TODO --glob='*.ts' sec*et/" }),
    call('bash', { command: "rg TODO -G '*.ts' sec*et" }),
    call('bash', { command: "grep -r TODO --include='*.ts' sec*et" }),
    call('bash', { command: "grep -r TODO --INCLUDE sec*et" }),
    call('bash', { command: "find . -path 'sec*et/*'" }),
    call('bash', { command: "rg TODO -g '*.ts'; ls -g sec*et" }),
    call('write', { path: 'sec*et/x.md', content: '*' }),
  ]) {
    assert.equal(blockedFolderIn(exec, blocked, wsDir), blockedDir, `must deny: ${JSON.stringify(exec.arguments)}`);
  }
});

test('percent-encoded file:// URIs, localhost file URIs, symlinks, Windows drive URIs, and malformed % escapes are handled safely', async () => {
  const wsDir = mkdtempSync(join(tmpdir(), 'strata-fileuri-blocked-'));
  try {
    const blockedDir = resolve(wsDir, 'blocked_canary');
    const publicDir = resolve(wsDir, 'public');
    mkdirSync(blockedDir);
    mkdirSync(publicDir);
    const canaryFile = join(blockedDir, 'note.txt');
    const publicFile = join(publicDir, 'ok.txt');
    writeFileSync(canaryFile, 'top-secret');
    writeFileSync(publicFile, 'ok');

    const realWorkspace = realpathSync(wsDir);
    const realBlockedDir = realpathSync(blockedDir);
    const realCanaryFile = realpathSync(canaryFile);
    const realPublicFile = realpathSync(publicFile);
    const blocked = blockedForms([realBlockedDir]);

    const plainFileUri = pathToFileURL(realCanaryFile).href;
    const encodedLowerUri = plainFileUri.replace('blocked_canary', 'blocked_c%61nary');
    const encodedUpperUri = plainFileUri.replace('blocked_canary', 'blocked_c%41nary');
    const encodedMixedHexUri = plainFileUri.replace('blocked_canary', 'blocked_c%61n%61r%79').replace('%79', '%79');
    const localhostUri = encodedLowerUri.replace(/^file:\/\//, 'file://localhost');
    const queryHashUri = `${encodedLowerUri}?x=1#top`;
    const folderQueryHashUri = `${pathToFileURL(realBlockedDir).href.replace('blocked_canary', 'blocked_c%61nary')}?x=1#top`;
    const malformedAfterBlockedUri = `${pathToFileURL(realBlockedDir).href.replace('blocked_canary', 'blocked_c%61nary')}/%ZZ/note%6.txt`;
    const publicFileUri = pathToFileURL(realPublicFile).href;

    for (const uri of [
      plainFileUri,
      encodedLowerUri,
      encodedUpperUri,
      encodedMixedHexUri,
      localhostUri,
      queryHashUri,
      folderQueryHashUri,
      malformedAfterBlockedUri,
    ]) {
      const decision = blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: uri }), blocked, realWorkspace);
      assert.equal(decision?.kind, 'deny', `must deny file URI: ${uri}`);
      const cmdDecision = blockedDecision(call('bash', { command: `curl "${uri}"` }), blocked, realWorkspace);
      assert.equal(cmdDecision?.kind, 'deny', `must deny shell token file URI: ${uri}`);
    }

    // Malformed percent-encoding in non-blocked paths must not throw and must not false-positive
    assert.equal(blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: `${publicFileUri}%ZZ%6` }), blocked, realWorkspace), null);
    assert.equal(blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: publicFileUri }), blocked, realWorkspace), null);
    assert.equal(blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: 'https://example.com/blocked_c%61nary/note.txt' }), blocked, realWorkspace), null);

    // Symlink pointing to blocked folder accessed via percent-encoded file:// URI
    const linkDir = join(realWorkspace, 'alias');
    try {
      symlinkSync(realBlockedDir, linkDir, 'dir');
      const symlinkUri = pathToFileURL(join(linkDir, 'note.txt')).href.replace('alias', 'ali%61s');
      const symlinkDecision = blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: symlinkUri }), blocked, realWorkspace);
      assert.equal(symlinkDecision?.kind, 'deny', `must deny symlinked file URI: ${symlinkUri}`);
    } catch {
      // Symlink creation may require elevated privileges on some Windows setups.
    }

    // Windows drive file:// URIs (including percent-encoded colon and spaces)
    const winBlocked = win(['D:\\Private Files', 'C:\\Users\\ana\\Secret']);
    for (const uri of [
      'file:///C:/Users/ana/Secret/a.txt',
      'file:///c%3A/Users/ana/Sec%72et/a.txt?x=1#top',
      'file:///D:/Private%20Files/notes.txt',
      'file://localhost/D:/Private%20Files/notes.txt',
      'file:///d%3a/Priv%61te%20Files/%ZZ/note%6.txt',
    ]) {
      const decision = blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: uri }), winBlocked);
      assert.equal(decision?.kind, 'deny', `must deny Windows file URI: ${uri}`);
    }
    assert.equal(blockedDecision(call('mcp__strata-visual-browser__browser_open', { url: 'file:///D:/Public/notes.txt' }), winBlocked), null);

    // Full tools/pre-execute hook verification across all modes
    const session = { header: { cwd: realWorkspace }, append: () => {} };
    for (const preset of ['strata-plan', 'strata-manual', 'strata-bypass']) {
      let preExecuteHook = null;
      apply({
        on: (name, fn) => { if (name === 'tools/pre-execute') preExecuteHook = fn; },
        inject: () => {},
        sessions: { get: () => null },
        permissionPresets: { current: () => preset },
        approval: { overrideOf: () => null },
        workingDirectory: { get: () => realWorkspace },
      }, { blocked });
      let ran = false;
      const next = async () => { ran = true; return { kind: 'allow' }; };
      const gateResult = await preExecuteHook(
        { name: 'mcp__strata-visual-browser__browser_open', arguments: { url: encodedLowerUri }, agent: { session } },
        next,
      );
      assert.equal(gateResult?.kind, 'deny', `${preset}: encoded file:// URI must be denied`);
      assert.equal(ran, false, `${preset}: denied call must not reach next()`);
    }
  } finally {
    rmSync(wsDir, { recursive: true, force: true });
  }
});

test('non-existent files, nested directories, commands, file:// URIs, and globs under symlinked blocked folders are denied across all modes', async () => {
  const wsDir = mkdtempSync(join(tmpdir(), 'strata-symlink-ancestor-'));
  try {
    const blockedDir = resolve(wsDir, 'blocked_target');
    const publicDir = resolve(wsDir, 'public');
    mkdirSync(blockedDir);
    mkdirSync(publicDir);
    const existingBlockedFile = join(blockedDir, 'existing.txt');
    writeFileSync(existingBlockedFile, 'secret');

    const realWorkspace = realpathSync(wsDir);
    const realBlockedDir = realpathSync(blockedDir);
    const blocked = blockedForms([realBlockedDir]);

    const escapeLink = join(realWorkspace, 'escape');
    const publicLink = join(realWorkspace, 'public-alias');
    try {
      symlinkSync(realBlockedDir, escapeLink, 'dir');
      symlinkSync(realpathSync(publicDir), publicLink, 'dir');
    } catch {
      // Symlink creation may require elevated privileges on some Windows setups.
      return;
    }

    const newFileUri = pathToFileURL(join(escapeLink, 'new-file.txt')).href;
    const nestedFileUri = pathToFileURL(join(escapeLink, 'newsub', 'deep', 'new-file.txt')).href;
    const publicNewFileUri = pathToFileURL(join(publicLink, 'new-file.txt')).href;

    const blockedCalls = [
      { name: 'write', arguments: { path: 'escape/new-file.txt', content: 'marker' } },
      { name: 'write', arguments: { path: 'escape/newsub/new-file.txt', content: 'marker' } },
      { name: 'write', arguments: { path: 'escape/existing.txt/child.txt', content: 'marker' } },
      { name: 'bash', arguments: { command: 'touch escape/new-file.txt' } },
      { name: 'bash', arguments: { command: 'mkdir -p escape/newsub && touch escape/newsub/new-file.txt' } },
      { name: 'mcp__strata-visual-browser__browser_open', arguments: { url: newFileUri } },
      { name: 'mcp__strata-visual-browser__browser_open', arguments: { url: nestedFileUri } },
      { name: 'glob', arguments: { pattern: 'escape/newsub/*.txt' } },
    ];

    // Direct blockedFolderIn checks with cwd
    for (const exec of blockedCalls) {
      assert.equal(blockedFolderIn(exec, blocked, realWorkspace), realBlockedDir, `with cwd must deny: ${JSON.stringify(exec)}`);
    }

    // Absolute arguments and globs when cwd is absent (null)
    for (const exec of [
      call('write', { path: join(escapeLink, 'new-file.txt'), content: 'marker' }),
      call('write', { path: join(escapeLink, 'newsub', 'new-file.txt'), content: 'marker' }),
      call('bash', { command: `touch "${join(escapeLink, 'new-file.txt')}"` }),
      call('mcp__strata-visual-browser__browser_open', { url: newFileUri }),
      call('glob', { pattern: `${escapeLink}/newsub/*.txt` }),
    ]) {
      assert.equal(blockedFolderIn(exec, blocked, null), realBlockedDir, `without cwd must deny: ${JSON.stringify(exec)}`);
    }

    // Non-blocked new files and nested non-existent paths (direct and via non-blocked symlink) stay allowed
    for (const exec of [
      call('write', { path: 'public/new-file.txt', content: 'ok' }),
      call('write', { path: 'public/newsub/new-file.txt', content: 'ok' }),
      call('write', { path: 'public-alias/new-file.txt', content: 'ok' }),
      call('bash', { command: 'touch public-alias/new-file.txt' }),
      call('mcp__strata-visual-browser__browser_open', { url: publicNewFileUri }),
      call('glob', { pattern: 'public-alias/newsub/*.txt' }),
    ]) {
      assert.equal(blockedFolderIn(exec, blocked, realWorkspace), null, `must allow non-blocked: ${JSON.stringify(exec)}`);
    }

    // Symlink loop (ELOOP) must not throw or hang
    const loopLink = join(realWorkspace, 'loop');
    try {
      symlinkSync(loopLink, loopLink, 'dir');
      assert.equal(blockedFolderIn(call('write', { path: 'loop/new-file.txt', content: 'x' }), blocked, realWorkspace), null);
    } catch {
      // Ignore if platform rejects self-referential symlink creation.
    }

    // Full tools/pre-execute hook verification across strata-plan, strata-manual, and strata-bypass modes
    const session = { header: { cwd: realWorkspace }, append: () => {} };
    for (const preset of ['strata-plan', 'strata-manual', 'strata-bypass']) {
      let preExecuteHook = null;
      apply({
        on: (name, fn) => { if (name === 'tools/pre-execute') preExecuteHook = fn; },
        inject: () => {},
        sessions: { get: () => null },
        permissionPresets: { current: () => preset },
        approval: { overrideOf: () => null },
        workingDirectory: { get: () => realWorkspace },
      }, { blocked });
      let ran = false;
      const next = async () => { ran = true; return { kind: 'allow' }; };
      for (const exec of blockedCalls) {
        const res = await preExecuteHook({ ...exec, agent: { session } }, next);
        assert.equal(res?.kind, 'deny', `${preset}: must deny ${JSON.stringify(exec)}`);
      }
      assert.equal(ran, false, `${preset}: denied calls must never reach next()`);

      const allowed = await preExecuteHook(
        { name: 'write', arguments: { path: 'public/new-file.txt', content: 'ok' }, agent: { session } },
        next,
      );
      assert.notEqual(allowed?.kind, 'deny', `${preset}: non-blocked new file must stay allowed`);
    }
  } finally {
    rmSync(wsDir, { recursive: true, force: true });
  }
});
