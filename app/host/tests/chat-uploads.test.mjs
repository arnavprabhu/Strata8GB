import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, mkdirSync, rmSync, readFileSync, realpathSync, existsSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { createUploads, parseMultipart } from '../server/chat-uploads.mjs';
import { createAttachments } from '../server/chat-files.mjs';
import { imageParts } from '../server/agent/agent-bridge.mjs';

const PNG = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), Buffer.alloc(40, 1)]);
const multipart = (parts, boundary = 'XBOUND') => ({
  contentType: 'multipart/form-data; boundary=' + boundary,
  body: Buffer.concat([...parts.flatMap(p => [Buffer.from('--' + boundary + '\r\nContent-Disposition: form-data; name="file"; filename="' + p.name + '"\r\nContent-Type: ' + p.type + '\r\n\r\n'), p.bytes, Buffer.from('\r\n')]), Buffer.from('--' + boundary + '--\r\n')]),
});

test('pictures and files arrive as multipart, a data address or raw bytes; pictures get an id, files land in the chat folder', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-'));
  try {
    const proj = join(dir, 'proj'); mkdirSync(proj);
    const att = createAttachments();
    const up = createUploads({ dir: join(dir, 'uploads'), folderOf: () => proj, attachments: att });
    const m = multipart([{ name: 'a.png', type: 'image/png', bytes: PNG }, { name: 'notes.md', type: 'text/markdown', bytes: Buffer.from('# hi\r\nthere') }]);
    assert.equal(parseMultipart(m.body, m.contentType).length, 2);
    const out = await up.accept('c1', m);
    assert.equal(out[0].kind, 'image'); assert.match(out[0].url, /^\/api\/chat\/upload\/[0-9a-f-]{36}$/);
    assert.equal(out[1].kind, 'file'); assert.ok(existsSync(join(proj, '.strata', 'attachments', 'notes.md'))); assert.deepEqual(att.list('c1'), [out[1].path]);
    assert.equal(readFileSync(out[1].path, 'utf8'), '# hi\r\nthere', 'the bytes are kept exactly');
    const j = await up.accept('c1', { body: Buffer.from(JSON.stringify({ name: 'p.png', dataUrl: 'data:image/png;base64,' + PNG.toString('base64') })), contentType: 'application/json' });
    assert.equal(j[0].kind, 'image');
    const raw = await up.accept('c1', { body: PNG, contentType: 'image/png', name: 'x.png' });
    assert.equal((await up.image(raw[0].id)).type, 'image/png');
    assert.equal((await up.dataUrls('c1', [raw[0].id]))[0].url.slice(0, 22), 'data:image/png;base64,');
    await assert.rejects(() => up.dataUrls('other-chat', [raw[0].id]), /no longer available/, 'a picture belongs to its chat');
    await assert.rejects(() => up.dataUrls('c1', ['1', '2', '3', '4', '5']), /up to 4/);
    // the first bytes decide: a renamed non-picture is a file, a picture type the model cannot read is refused
    assert.equal((await up.accept('c1', { body: Buffer.from('plain'), contentType: 'text/plain', name: 'renamed.png' }))[0].kind, 'file');
    await assert.rejects(() => up.accept('c1', { body: Buffer.from('plain'), contentType: 'image/png', name: 'fake.png' }), /cannot read/);
    await assert.rejects(() => up.accept('c1', { body: Buffer.from('GIF89a....'), contentType: 'image/gif', name: 'a.gif' }), /PNG, JPEG or WebP/);
    const bigPng = Buffer.concat([PNG, Buffer.alloc(7 * 1024 * 1024)]);
    await assert.rejects(() => up.accept('c1', { body: bigPng, contentType: 'image/png', name: 'big.png' }), /bigger than 6 MB/);
    await assert.rejects(() => up.accept('c1', { body: Buffer.alloc(13 * 1024 * 1024), contentType: 'application/pdf', name: 'huge.pdf' }), /bigger than 12 MB/);
    const evil = await up.accept('c1', { body: Buffer.from('x'), contentType: 'text/plain', name: '..' + String.fromCharCode(92) + '..' + String.fromCharCode(92) + 'evil.txt' });
    assert.ok(evil[0].path.startsWith(join(proj, '.strata', 'attachments')), 'a file name cannot climb out of the attachments folder');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('pictures become the Harness image parts; anything else is dropped', () => {
  const parts = imageParts([{ url: 'data:image/png;base64,AAAA', name: 'a.png' }, { url: 'data:image/gif;base64,AAAA' }, { url: 'nope' }, null]);
  assert.deepEqual(parts, [{ type: 'image', mediaType: 'image/png', data: 'AAAA', name: 'a.png' }]);
  assert.deepEqual(imageParts(undefined), []);
});

test('uploads.image and uploads.dataUrls reject traversal IDs, absolute paths, non-string IDs, escaped metadata files, symlinks, and missing chatId', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-sec-'));
  try {
    const proj = join(dir, 'proj');
    const uploadsDir = join(dir, 'uploads');
    mkdirSync(proj);
    const secretFile = join(dir, 'secret.txt');
    writeFileSync(secretFile, 'top-secret');
    // Plant a metadata JSON outside uploadsDir to prove traversal IDs cannot reach it
    const outsideMeta = join(dir, 'outside.json');
    writeFileSync(outsideMeta, JSON.stringify({ id: 'outside', chatId: 'c1', name: 'secret.png', type: 'image/png', size: 10, file: secretFile, kind: 'image' }));

    const att = createAttachments();
    const up = createUploads({ dir: uploadsDir, folderOf: () => proj, attachments: att });

    // Legitimate upload works both in-memory and when reloaded from disk
    const saved = (await up.accept('c1', { body: PNG, contentType: 'image/png', name: 'ok.png' }))[0];
    const upReloaded = createUploads({ dir: uploadsDir, folderOf: () => proj, attachments: att });
    assert.equal((await upReloaded.image(saved.id))?.type, 'image/png');
    assert.equal((await upReloaded.dataUrls('c1', [saved.id]))[0].url, 'data:image/png;base64,' + PNG.toString('base64'));
    // Missing or empty chatId caller argument must fail closed
    await assert.rejects(() => upReloaded.dataUrls('', [saved.id]), /A picture is no longer available\. Attach it again\./);
    await assert.rejects(() => upReloaded.dataUrls(undefined, [saved.id]), /A picture is no longer available\. Attach it again\./);

    // 1. Relative traversal IDs, absolute paths, malformed IDs, and non-string IDs
    const badIds = [
      '../outside',
      '../../etc/passwd',
      join(dir, 'outside'),
      '/etc/passwd',
      'not-a-uuid',
      '',
      123,
      null,
      undefined,
      { toString: () => saved.id },
      [saved.id],
    ];
    for (const badId of badIds) {
      assert.equal(await upReloaded.image(badId), null, `image() must reject ${JSON.stringify(badId)}`);
      await assert.rejects(
        () => upReloaded.dataUrls('c1', [badId]),
        /A picture is no longer available\. Attach it again\./,
        `dataUrls() must reject ${JSON.stringify(badId)}`
      );
    }

    // 2. Metadata file pointing m.file outside uploadsDir (without and with matching <uuid>.png)
    const escapedId = randomUUID();
    writeFileSync(join(uploadsDir, escapedId + '.json'), JSON.stringify({
      id: escapedId, chatId: 'c1', name: 'secret.png', type: 'image/png', size: 10, file: secretFile, kind: 'image',
    }));
    assert.equal(await upReloaded.image(escapedId), null);
    await assert.rejects(() => upReloaded.dataUrls('c1', [escapedId]), /A picture is no longer available\. Attach it again\./);

    const escapedWithTwinId = randomUUID();
    writeFileSync(join(uploadsDir, escapedWithTwinId + '.png'), PNG);
    writeFileSync(join(uploadsDir, escapedWithTwinId + '.json'), JSON.stringify({
      id: escapedWithTwinId, chatId: 'c1', name: 'secret.png', type: 'image/png', size: 10, file: secretFile, kind: 'image',
    }));
    assert.equal(await upReloaded.image(escapedWithTwinId), null);
    await assert.rejects(() => upReloaded.dataUrls('c1', [escapedWithTwinId]), /A picture is no longer available\. Attach it again\./);

    // 3. Symlinked image file inside uploadsDir pointing outside
    const symlinkImgId = randomUUID();
    const symlinkImgPath = join(uploadsDir, symlinkImgId + '.png');
    try {
      symlinkSync(secretFile, symlinkImgPath);
      writeFileSync(join(uploadsDir, symlinkImgId + '.json'), JSON.stringify({
        id: symlinkImgId, chatId: 'c1', name: 'link.png', type: 'image/png', size: 10, file: symlinkImgPath, kind: 'image',
      }));
      assert.equal(await upReloaded.image(symlinkImgId), null);
      await assert.rejects(() => upReloaded.dataUrls('c1', [symlinkImgId]), /A picture is no longer available\. Attach it again\./);
    } catch (err) {
      if (err?.code !== 'EPERM') throw err;
    }

    // 4. Metadata entry missing chatId (or empty chatId) must be rejected by dataUrls
    const noChatId = randomUUID();
    const noChatFile = join(uploadsDir, noChatId + '.png');
    writeFileSync(noChatFile, PNG);
    writeFileSync(join(uploadsDir, noChatId + '.json'), JSON.stringify({
      id: noChatId, name: 'legacy.png', type: 'image/png', size: PNG.length, file: noChatFile, kind: 'image',
    }));
    await assert.rejects(() => upReloaded.dataUrls('c1', [noChatId]), /A picture is no longer available\. Attach it again\./);
    await assert.rejects(() => upReloaded.dataUrls('', [noChatId]), /A picture is no longer available\. Attach it again\./);

    const emptyChatId = randomUUID();
    const emptyChatFile = join(uploadsDir, emptyChatId + '.png');
    writeFileSync(emptyChatFile, PNG);
    writeFileSync(join(uploadsDir, emptyChatId + '.json'), JSON.stringify({
      id: emptyChatId, chatId: '', name: 'legacy2.png', type: 'image/png', size: PNG.length, file: emptyChatFile, kind: 'image',
    }));
    await assert.rejects(() => upReloaded.dataUrls('c1', [emptyChatId]), /A picture is no longer available\. Attach it again\./);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('non-image uploads refuse symlinked or non-directory .strata and .strata/attachments with code outside', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-symlink-dir-'));
  try {
    const outside = join(dir, 'outside');
    mkdirSync(outside);
    const uploadsDir = join(dir, 'uploads');

    // 1. Symlinked .strata directory pointing outside
    const proj1 = join(dir, 'proj-strata-link');
    mkdirSync(proj1);
    let canSymlink = true;
    try {
      symlinkSync(outside, join(proj1, '.strata'));
    } catch (err) {
      if (err?.code === 'EPERM') canSymlink = false;
      else throw err;
    }
    if (canSymlink) {
      const up1 = createUploads({ dir: uploadsDir, folderOf: () => proj1, attachments: createAttachments() });
      await assert.rejects(
        () => up1.accept('c1', { body: Buffer.from('canary-1'), contentType: 'text/plain', name: 'canary.txt' }),
        err => err?.code === 'outside',
        'symlinked .strata must be rejected with code outside'
      );
      assert.equal(existsSync(join(outside, 'attachments', 'canary.txt')), false);

      // 2. Real .strata with symlinked .strata/attachments pointing outside
      const proj2 = join(dir, 'proj-att-link');
      mkdirSync(join(proj2, '.strata'), { recursive: true });
      symlinkSync(outside, join(proj2, '.strata', 'attachments'));
      const up2 = createUploads({ dir: uploadsDir, folderOf: () => proj2, attachments: createAttachments() });
      await assert.rejects(
        () => up2.accept('c2', { body: Buffer.from('canary-2'), contentType: 'text/plain', name: 'canary-dir.txt' }),
        err => err?.code === 'outside',
        'symlinked .strata/attachments must be rejected with code outside'
      );
      assert.equal(existsSync(join(outside, 'canary-dir.txt')), false);

      // 3. Symlinked workspace root itself (e.g. /var -> /private/var on macOS) still works
      const realProj = join(dir, 'proj-real');
      const linkProj = join(dir, 'proj-root-link');
      mkdirSync(realProj);
      symlinkSync(realProj, linkProj);
      const up3 = createUploads({ dir: uploadsDir, folderOf: () => linkProj, attachments: createAttachments() });
      const ok = await up3.accept('c3', { body: Buffer.from('legit'), contentType: 'text/plain', name: 'legit.txt' });
      assert.equal(ok[0].kind, 'file');
      assert.equal(readFileSync(join(realProj, '.strata', 'attachments', 'legit.txt'), 'utf8'), 'legit');
    }

    // 4. Non-directory .strata and non-directory .strata/attachments
    const projFile1 = join(dir, 'proj-strata-file');
    mkdirSync(projFile1);
    writeFileSync(join(projFile1, '.strata'), 'not-a-dir');
    const up4 = createUploads({ dir: uploadsDir, folderOf: () => projFile1, attachments: createAttachments() });
    await assert.rejects(
      () => up4.accept('c4', { body: Buffer.from('x'), contentType: 'text/plain', name: 'a.txt' }),
      err => err?.code === 'outside'
    );

    const projFile2 = join(dir, 'proj-att-file');
    mkdirSync(join(projFile2, '.strata'), { recursive: true });
    writeFileSync(join(projFile2, '.strata', 'attachments'), 'not-a-dir');
    const up5 = createUploads({ dir: uploadsDir, folderOf: () => projFile2, attachments: createAttachments() });
    await assert.rejects(
      () => up5.accept('c5', { body: Buffer.from('x'), contentType: 'text/plain', name: 'a.txt' }),
      err => err?.code === 'outside'
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('non-image uploads skip dangling file symlinks and preserve safeName sanitization on collisions', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-collision-'));
  try {
    const proj = join(dir, 'proj');
    const outside = join(dir, 'outside-file');
    const attDir = join(proj, '.strata', 'attachments');
    mkdirSync(attDir, { recursive: true });
    mkdirSync(outside, { recursive: true });
    const up = createUploads({ dir: join(dir, 'uploads'), folderOf: () => proj, attachments: createAttachments() });

    // 1. Dangling file symlink inside .strata/attachments is treated as occupied and never followed
    const escapedTarget = join(outside, 'escaped-file.txt');
    let canSymlink = true;
    try {
      symlinkSync(escapedTarget, join(attDir, 'canary-file.txt'));
    } catch (err) {
      if (err?.code === 'EPERM') canSymlink = false;
      else throw err;
    }
    if (canSymlink) {
      const saved = (await up.accept('c1', { body: Buffer.from('inert-canary-file-marker'), contentType: 'text/plain', name: 'canary-file.txt' }))[0];
      assert.equal(existsSync(escapedTarget), false, 'dangling symlink target outside workspace must not be created');
      assert.equal(saved.name, 'canary-file-2.txt');
      assert.equal(readFileSync(join(attDir, 'canary-file-2.txt'), 'utf8'), 'inert-canary-file-marker');
    }

    // 2. Collision fallback preserves safeName sanitization: leading dots, control chars, length limit
    const firstDot = (await up.accept('c1', { body: Buffer.from('1'), contentType: 'text/plain', name: '...secret\x00\x07.txt' }))[0];
    const secondDot = (await up.accept('c1', { body: Buffer.from('2'), contentType: 'text/plain', name: '...secret\x00\x07.txt' }))[0];
    assert.equal(firstDot.name, 'secret__.txt');
    assert.equal(secondDot.name, 'secret__-2.txt');
    assert.ok(!secondDot.name.startsWith('.'), 'collision name must not reintroduce leading dots');
    assert.ok(!/[\x00-\x1f]/.test(secondDot.name), 'collision name must not contain control characters');

    const longName = 'a'.repeat(150) + '.txt';
    const firstLong = (await up.accept('c1', { body: Buffer.from('1'), contentType: 'text/plain', name: longName }))[0];
    const secondLong = (await up.accept('c1', { body: Buffer.from('2'), contentType: 'text/plain', name: longName }))[0];
    assert.ok(firstLong.name.length <= 120);
    assert.ok(secondLong.name.length <= 120, 'collision name must stay within 120-character limit');
    assert.notEqual(firstLong.name, secondLong.name);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('POST /api/chat/upload returns HTTP 403 for symlinked attachments dir and never writes outside on dangling file symlink', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-http-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const wsDir = join(dir, 'ws-dir');
  const outsideDir = join(dir, 'outside-dir');
  const wsFile = join(dir, 'ws-file');
  const outsideFileDir = join(dir, 'outside-file');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(join(wsDir, '.strata'), { recursive: true });
  mkdirSync(outsideDir, { recursive: true });
  mkdirSync(join(wsFile, '.strata', 'attachments'), { recursive: true });
  mkdirSync(outsideFileDir, { recursive: true });

  const escapedTarget = join(outsideFileDir, 'escaped-file.txt');
  try {
    symlinkSync(outsideDir, join(wsDir, '.strata', 'attachments'), 'dir');
    symlinkSync(escapedTarget, join(wsFile, '.strata', 'attachments', 'canary-file.txt'), 'file');
  } catch (err) {
    if (err?.code === 'EPERM') { t.skip('symlinks require elevated privileges on this platform'); return; }
    throw err;
  }

  const hostDir = resolve(import.meta.dirname, '..');
  const port = await new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_WORKSPACE: wsFile,
    USERPROFILE: user,
    HOME: user,
    STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: join(home, 'components'),
  };
  const child = spawn(process.execPath, [join(hostDir, 'server', 'index.mjs')], { cwd: hostDir, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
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
    await new Promise(r => setTimeout(r, 200));
  }

  // 1. Directory symlink -> HTTP 403 and no outside write
  let res = await fetch(`${base}/api/chat/folder`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-dir', path: wsDir }),
  });
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/chat/upload?sessionId=verify-dir&name=canary-dir.txt`, {
    method: 'POST',
    headers: { 'content-type': 'text/plain' },
    body: 'inert-canary-dir-marker',
  });
  assert.equal(res.status, 403);
  assert.equal(existsSync(join(outsideDir, 'canary-dir.txt')), false);

  // 2. Dangling file symlink -> no outside write; fallback stays inside canonical workspace
  res = await fetch(`${base}/api/chat/folder`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ sessionId: 'verify-file', path: wsFile }),
  });
  assert.equal(res.status, 200);
  res = await fetch(`${base}/api/chat/upload?sessionId=verify-file&name=canary-file.txt`, {
    method: 'POST',
    headers: { 'content-type': 'text/plain' },
    body: 'inert-canary-file-marker',
  });
  assert.equal(res.status, 200);
  const payload = await res.json();
  assert.equal(existsSync(escapedTarget), false);
  assert.equal(payload.files[0].name, 'canary-file-2.txt');
  const realSaved = realpathSync(payload.files[0].path);
  const realWs = realpathSync(wsFile);
  assert.ok(realSaved.startsWith(realWs));
  assert.equal(readFileSync(realSaved, 'utf8'), 'inert-canary-file-marker');

  // 3. Image upload + GET /api/chat/upload/:id (200) and missing UUID (404)
  res = await fetch(`${base}/api/chat/upload?sessionId=verify-file&name=pic.png`, {
    method: 'POST',
    headers: { 'content-type': 'image/png' },
    body: PNG,
  });
  assert.equal(res.status, 200);
  const imgPayload = await res.json();
  assert.equal(imgPayload.files[0].kind, 'image');
  const getImg = await fetch(`${base}${imgPayload.files[0].url}`);
  assert.equal(getImg.status, 200);
  assert.equal(getImg.headers.get('content-type'), 'image/png');
  assert.deepEqual(Buffer.from(await getImg.arrayBuffer()), PNG);
  const missingImg = await fetch(`${base}/api/chat/upload/${randomUUID()}`);
  assert.equal(missingImg.status, 404);
});

test('uploads.sweep removes stale files asynchronously, preserves fresh ones, and tolerates ENOENT races', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-sweep-'));
  try {
    const proj = join(dir, 'proj');
    const uploadsDir = join(dir, 'uploads');
    mkdirSync(proj, { recursive: true });
    const up = createUploads({ dir: uploadsDir, folderOf: () => proj, attachments: createAttachments() });

    const oldDate = new Date(Date.now() - 48 * 3600_000);
    for (let i = 0; i < 12; i++) {
      const p = join(uploadsDir, `stale-${i}.bin`);
      writeFileSync(p, `stale-${i}`);
      utimesSync(p, oldDate, oldDate);
    }
    const freshPath = join(uploadsDir, 'fresh.bin');
    writeFileSync(freshPath, 'fresh');

    // Concurrent sweeps exercise ENOENT races cleanly without rejecting
    const [a, b] = await Promise.all([up.sweep(24 * 3600_000), up.sweep(24 * 3600_000)]);
    assert.equal(a + b, 12);
    assert.equal(existsSync(freshPath), true);
    for (let i = 0; i < 12; i++) {
      assert.equal(existsSync(join(uploadsDir, `stale-${i}.bin`)), false);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('concurrent identical-name uploads use O_EXCL retries without overwriting each other', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-race-'));
  try {
    const proj = join(dir, 'proj');
    mkdirSync(proj, { recursive: true });
    const up = createUploads({ dir: join(dir, 'uploads'), folderOf: () => proj, attachments: createAttachments() });

    const results = await Promise.all(
      Array.from({ length: 6 }, (_, i) =>
        up.accept('c1', { body: Buffer.from(`payload-${i}`), contentType: 'text/plain', name: 'same.txt' })
      )
    );
    const names = results.map(r => r[0].name);
    assert.equal(new Set(names).size, 6, 'all concurrent uploads must receive distinct names');
    const contents = new Set(results.map(r => readFileSync(r[0].path, 'utf8')));
    assert.equal(contents.size, 6, 'no concurrent upload payload may be overwritten');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('async uploads, 4-image dataUrls reads, and 200-file sweeps keep event-loop timers responsive', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-async-io-'));
  try {
    const proj = join(dir, 'proj');
    const uploadsDir = join(dir, 'uploads');
    mkdirSync(proj, { recursive: true });
    const up = createUploads({ dir: uploadsDir, folderOf: () => proj, attachments: createAttachments() });

    const runWithTimerProbe = async (fn) => {
      let ticks = 0;
      let maxLagMs = 0;
      let last = performance.now();
      const intervalMs = 2;
      const timer = setInterval(() => {
        const now = performance.now();
        ticks += 1;
        maxLagMs = Math.max(maxLagMs, now - last - intervalMs);
        last = now;
      }, intervalMs);
      try {
        const t0 = performance.now();
        const result = await fn();
        const elapsedMs = performance.now() - t0;
        return { result, ticks, maxLagMs, elapsedMs };
      } finally {
        clearInterval(timer);
      }
    };

    // 1. 12 MiB file upload
    const payload12M = Buffer.alloc(12 * 1024 * 1024, 0x61);
    const bigUpload = await runWithTimerProbe(() =>
      up.accept('c1', { body: payload12M, contentType: 'application/octet-stream', name: 'large.bin' })
    );
    assert.equal(bigUpload.result[0].size, payload12M.length);
    assert.ok(bigUpload.ticks > 0 || bigUpload.elapsedMs < 10, `expected event-loop timer to fire during 12 MiB upload (ticks=${bigUpload.ticks}, elapsed=${bigUpload.elapsedMs.toFixed(1)}ms)`);

    // 2. Four 4 MiB PNG uploads followed by parallel 4-image dataUrls read
    const png4M = Buffer.concat([PNG.subarray(0, 8), Buffer.alloc(4 * 1024 * 1024 - 8, 0x42)]);
    const ids = [];
    for (let i = 0; i < 4; i++) {
      const saved = await up.accept('c1', { body: png4M, contentType: 'image/png', name: `img-${i}.png` });
      ids.push(saved[0].id);
    }
    const fourRead = await runWithTimerProbe(() => up.dataUrls('c1', ids));
    assert.equal(fourRead.result.length, 4);
    assert.ok(fourRead.result.every(item => item.url.startsWith('data:image/png;base64,')));
    assert.ok(fourRead.ticks > 0 || fourRead.elapsedMs < 10, `expected event-loop timer to fire during 4-image dataUrls (ticks=${fourRead.ticks}, elapsed=${fourRead.elapsedMs.toFixed(1)}ms)`);

    // 3. 200-file sweep
    const sweepDir = join(dir, 'sweep');
    const sweepUp = createUploads({ dir: sweepDir, folderOf: () => proj, attachments: createAttachments() });
    const oldDate = new Date(Date.now() - 48 * 3600_000);
    for (let i = 0; i < 200; i++) {
      const p = join(sweepDir, `old-${i}.bin`);
      writeFileSync(p, 'x');
      utimesSync(p, oldDate, oldDate);
    }
    const sweepProbe = await runWithTimerProbe(() => sweepUp.sweep(24 * 3600_000));
    assert.equal(sweepProbe.result, 200);
    assert.ok(sweepProbe.ticks > 0 || sweepProbe.elapsedMs < 10, `expected event-loop timer to fire during 200-file sweep (ticks=${sweepProbe.ticks}, elapsed=${sweepProbe.elapsedMs.toFixed(1)}ms)`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
