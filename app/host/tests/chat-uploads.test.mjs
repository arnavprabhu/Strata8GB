import test from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, mkdirSync, rmSync, readFileSync, existsSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createUploads, parseMultipart } from '../server/chat-uploads.mjs';
import { createAttachments } from '../server/chat-files.mjs';
import { imageParts } from '../server/agent/agent-bridge.mjs';

const PNG = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), Buffer.alloc(40, 1)]);
const multipart = (parts, boundary = 'XBOUND') => ({
  contentType: 'multipart/form-data; boundary=' + boundary,
  body: Buffer.concat([...parts.flatMap(p => [Buffer.from('--' + boundary + '\r\nContent-Disposition: form-data; name="file"; filename="' + p.name + '"\r\nContent-Type: ' + p.type + '\r\n\r\n'), p.bytes, Buffer.from('\r\n')]), Buffer.from('--' + boundary + '--\r\n')]),
});

test('pictures and files arrive as multipart, a data address or raw bytes; pictures get an id, files land in the chat folder', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-up-'));
  try {
    const proj = join(dir, 'proj'); mkdirSync(proj);
    const att = createAttachments();
    const up = createUploads({ dir: join(dir, 'uploads'), folderOf: () => proj, attachments: att });
    const m = multipart([{ name: 'a.png', type: 'image/png', bytes: PNG }, { name: 'notes.md', type: 'text/markdown', bytes: Buffer.from('# hi\r\nthere') }]);
    assert.equal(parseMultipart(m.body, m.contentType).length, 2);
    const out = up.accept('c1', m);
    assert.equal(out[0].kind, 'image'); assert.match(out[0].url, /^\/api\/chat\/upload\/[0-9a-f-]{36}$/);
    assert.equal(out[1].kind, 'file'); assert.ok(existsSync(join(proj, '.strata', 'attachments', 'notes.md'))); assert.deepEqual(att.list('c1'), [out[1].path]);
    assert.equal(readFileSync(out[1].path, 'utf8'), '# hi\r\nthere', 'the bytes are kept exactly');
    const j = up.accept('c1', { body: Buffer.from(JSON.stringify({ name: 'p.png', dataUrl: 'data:image/png;base64,' + PNG.toString('base64') })), contentType: 'application/json' });
    assert.equal(j[0].kind, 'image');
    const raw = up.accept('c1', { body: PNG, contentType: 'image/png', name: 'x.png' });
    assert.equal(up.image(raw[0].id).type, 'image/png');
    assert.equal(up.dataUrls('c1', [raw[0].id])[0].url.slice(0, 22), 'data:image/png;base64,');
    assert.throws(() => up.dataUrls('other-chat', [raw[0].id]), /no longer available/, 'a picture belongs to its chat');
    assert.throws(() => up.dataUrls('c1', ['1', '2', '3', '4', '5']), /up to 4/);
    // the first bytes decide: a renamed non-picture is a file, a picture type the model cannot read is refused
    assert.equal(up.accept('c1', { body: Buffer.from('plain'), contentType: 'text/plain', name: 'renamed.png' })[0].kind, 'file');
    assert.throws(() => up.accept('c1', { body: Buffer.from('plain'), contentType: 'image/png', name: 'fake.png' }), /cannot read/);
    assert.throws(() => up.accept('c1', { body: Buffer.from('GIF89a....'), contentType: 'image/gif', name: 'a.gif' }), /PNG, JPEG or WebP/);
    const bigPng = Buffer.concat([PNG, Buffer.alloc(7 * 1024 * 1024)]);
    assert.throws(() => up.accept('c1', { body: bigPng, contentType: 'image/png', name: 'big.png' }), /bigger than 6 MB/);
    assert.throws(() => up.accept('c1', { body: Buffer.alloc(13 * 1024 * 1024), contentType: 'application/pdf', name: 'huge.pdf' }), /bigger than 12 MB/);
    const evil = up.accept('c1', { body: Buffer.from('x'), contentType: 'text/plain', name: '..' + String.fromCharCode(92) + '..' + String.fromCharCode(92) + 'evil.txt' });
    assert.ok(evil[0].path.startsWith(join(proj, '.strata', 'attachments')), 'a file name cannot climb out of the attachments folder');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('pictures become the Harness image parts; anything else is dropped', () => {
  const parts = imageParts([{ url: 'data:image/png;base64,AAAA', name: 'a.png' }, { url: 'data:image/gif;base64,AAAA' }, { url: 'nope' }, null]);
  assert.deepEqual(parts, [{ type: 'image', mediaType: 'image/png', data: 'AAAA', name: 'a.png' }]);
  assert.deepEqual(imageParts(undefined), []);
});

test('uploads.image and uploads.dataUrls reject traversal IDs, absolute paths, non-string IDs, escaped metadata files, symlinks, and missing chatId', () => {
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
    const saved = up.accept('c1', { body: PNG, contentType: 'image/png', name: 'ok.png' })[0];
    const upReloaded = createUploads({ dir: uploadsDir, folderOf: () => proj, attachments: att });
    assert.equal(upReloaded.image(saved.id)?.type, 'image/png');
    assert.equal(upReloaded.dataUrls('c1', [saved.id])[0].url, 'data:image/png;base64,' + PNG.toString('base64'));
    // Missing or empty chatId caller argument must fail closed
    assert.throws(() => upReloaded.dataUrls('', [saved.id]), /A picture is no longer available\. Attach it again\./);
    assert.throws(() => upReloaded.dataUrls(undefined, [saved.id]), /A picture is no longer available\. Attach it again\./);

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
      assert.equal(upReloaded.image(badId), null, `image() must reject ${JSON.stringify(badId)}`);
      assert.throws(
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
    assert.equal(upReloaded.image(escapedId), null);
    assert.throws(() => upReloaded.dataUrls('c1', [escapedId]), /A picture is no longer available\. Attach it again\./);

    const escapedWithTwinId = randomUUID();
    writeFileSync(join(uploadsDir, escapedWithTwinId + '.png'), PNG);
    writeFileSync(join(uploadsDir, escapedWithTwinId + '.json'), JSON.stringify({
      id: escapedWithTwinId, chatId: 'c1', name: 'secret.png', type: 'image/png', size: 10, file: secretFile, kind: 'image',
    }));
    assert.equal(upReloaded.image(escapedWithTwinId), null);
    assert.throws(() => upReloaded.dataUrls('c1', [escapedWithTwinId]), /A picture is no longer available\. Attach it again\./);

    // 3. Symlinked image file inside uploadsDir pointing outside
    const symlinkImgId = randomUUID();
    const symlinkImgPath = join(uploadsDir, symlinkImgId + '.png');
    try {
      symlinkSync(secretFile, symlinkImgPath);
      writeFileSync(join(uploadsDir, symlinkImgId + '.json'), JSON.stringify({
        id: symlinkImgId, chatId: 'c1', name: 'link.png', type: 'image/png', size: 10, file: symlinkImgPath, kind: 'image',
      }));
      assert.equal(upReloaded.image(symlinkImgId), null);
      assert.throws(() => upReloaded.dataUrls('c1', [symlinkImgId]), /A picture is no longer available\. Attach it again\./);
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
    assert.throws(() => upReloaded.dataUrls('c1', [noChatId]), /A picture is no longer available\. Attach it again\./);
    assert.throws(() => upReloaded.dataUrls('', [noChatId]), /A picture is no longer available\. Attach it again\./);

    const emptyChatId = randomUUID();
    const emptyChatFile = join(uploadsDir, emptyChatId + '.png');
    writeFileSync(emptyChatFile, PNG);
    writeFileSync(join(uploadsDir, emptyChatId + '.json'), JSON.stringify({
      id: emptyChatId, chatId: '', name: 'legacy2.png', type: 'image/png', size: PNG.length, file: emptyChatFile, kind: 'image',
    }));
    assert.throws(() => upReloaded.dataUrls('c1', [emptyChatId]), /A picture is no longer available\. Attach it again\./);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
