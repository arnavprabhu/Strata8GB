import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));

async function freePort() {
  const s = net.createServer();
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const p = s.address().port;
  await new Promise(r => s.close(r));
  return p;
}

async function startHost(extraEnv = {}) {
  const home = await mkdtemp(join(tmpdir(), 'strata-host-engine-upload-'));
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_REAL_ENGINE: '0',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    LOCALAPPDATA: join(home, 'Local'),
    APPDATA: join(home, 'Roaming'),
    XDG_DATA_HOME: join(home, 'xdg-data'),
    XDG_STATE_HOME: join(home, 'xdg-state'),
    XDG_CONFIG_HOME: join(home, 'xdg-config'),
    ...extraEnv,
  };
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env });
  const exit = new Promise(r => host.once('exit', (code, signal) => r({ code, signal })));
  let up = false;
  for (let i = 0; i < 150 && !up; i++) {
    try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); }
  }
  assert.ok(up, 'host started');
  return {
    host,
    home,
    port,
    incomingDir: join(home, 'data', 'incoming-engine'),
    exit,
    done: async () => {
      host.kill('SIGKILL');
      await exit;
      await rm(home, { recursive: true, force: true }).catch(() => {});
    },
  };
}

function sendRaw(port, head, body = null) {
  return new Promise((resolve, reject) => {
    const socket = net.connect(port, '127.0.0.1');
    let data = '';
    const finish = () => { socket.destroy(); resolve(data); };
    const timer = setTimeout(finish, 4000);
    socket.on('connect', () => {
      socket.write(head);
      if (body) socket.write(body);
    });
    socket.on('data', chunk => {
      data += chunk.toString('utf8');
      if (/\r\n\r\n/.test(data) && /content-length: *\d+/i.test(data)) {
        const bodyPart = data.split('\r\n\r\n')[1] ?? '';
        const len = Number(/content-length: *(\d+)/i.exec(data)[1]);
        if (Buffer.byteLength(bodyPart) >= len) { clearTimeout(timer); finish(); }
      }
    });
    socket.on('close', () => { clearTimeout(timer); resolve(data); });
    socket.on('error', err => { clearTimeout(timer); data ? resolve(data) : reject(err); });
  });
}

const httpStatus = raw => Number(/^HTTP\/1\.[01] (\d{3})/.exec(raw)?.[1] ?? 0);

async function waitFor(predicate, timeoutMs = 4000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return true;
    await delay(25);
  }
  return predicate();
}

test('POST /api/engine/from-file rejects oversized Content-Length with 413 without creating a file', async t => {
  const h = await startHost();
  t.after(h.done);

  const headers = [
    'POST /api/engine/from-file HTTP/1.1',
    `Host: 127.0.0.1:${h.port}`,
    'x-file-name: probe.tar.gz',
    'Content-Length: 1099511627776', // 1 TiB
    'Connection: close',
    '',
    '',
  ].join('\r\n');

  const response = await sendRaw(h.port, headers, Buffer.alloc(65536, 0));
  assert.equal(httpStatus(response), 413, `expected 413, got: ${response.slice(0, 200)}`);
  assert.equal(existsSync(h.incomingDir), false, 'incoming-engine directory should not be created for rejected Content-Length');

  const health = await fetch(`http://127.0.0.1:${h.port}/api/health`);
  assert.equal(health.status, 200, 'host remains healthy after 413 rejection');
});

test('POST /api/engine/from-file rejects chunked upload exceeding byte limit with 413 and deletes partial file', async t => {
  const h = await startHost({ STRATA_MAX_ENGINE_UPLOAD_BYTES: '4096' });
  t.after(h.done);

  const result = await new Promise((resolve, reject) => {
    const req = http.request({
      host: '127.0.0.1',
      port: h.port,
      path: '/api/engine/from-file',
      method: 'POST',
      headers: {
        'x-file-name': 'oversized-chunked.tar.gz',
        'transfer-encoding': 'chunked',
      },
    }, res => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', chunk => { body += chunk; });
      res.on('end', () => resolve({ status: res.statusCode, body }));
    });
    req.on('error', err => {
      // Server may close the socket after writing 413 while client is still writing.
      if (err.code === 'EPIPE' || err.code === 'ECONNRESET') return;
      reject(err);
    });
    // Send two 3 KiB chunks (6 KiB > 4096 bytes)
    req.write(Buffer.alloc(3072, 0x41));
    req.write(Buffer.alloc(3072, 0x42));
    req.end();
  });

  assert.equal(result.status, 413, `expected 413, got ${result.status}: ${result.body}`);
  const cleaned = await waitFor(() => !existsSync(h.incomingDir) || readdirSync(h.incomingDir).length === 0);
  assert.ok(cleaned, `expected partial file to be removed, found: ${existsSync(h.incomingDir) ? readdirSync(h.incomingDir).join(', ') : ''}`);
});

test('POST /api/engine/from-file cleans up partial file on client abort and isolates concurrent uploads with the same x-file-name', async t => {
  const h = await startHost({ STRATA_MAX_ENGINE_UPLOAD_BYTES: '65536' });
  t.after(h.done);

  const openSlowUpload = (payload) => new Promise((resolve, reject) => {
    const socket = net.connect(h.port, '127.0.0.1');
    socket.on('error', () => {});
    socket.on('connect', () => {
      const head = [
        'POST /api/engine/from-file HTTP/1.1',
        `Host: 127.0.0.1:${h.port}`,
        'x-file-name: same.tar.gz',
        'Content-Length: 4096',
        'Connection: close',
        '',
        '',
      ].join('\r\n');
      socket.write(head);
      socket.write(payload);
      resolve(socket);
    });
  });

  const payloadA = Buffer.alloc(1024, 0x61); // 'a'
  const payloadB = Buffer.alloc(1024, 0x62); // 'b'
  const s1 = await openSlowUpload(payloadA);
  const s2 = await openSlowUpload(payloadB);
  t.after(() => { s1.destroy(); s2.destroy(); });

  const bothWritten = await waitFor(() => {
    if (!existsSync(h.incomingDir)) return false;
    const files = readdirSync(h.incomingDir);
    if (files.length !== 2) return false;
    return files.every(f => readFileSync(join(h.incomingDir, f)).length === 1024);
  });
  assert.ok(bothWritten, 'expected two concurrent uploads with the same x-file-name to create two separate files');

  const files = readdirSync(h.incomingDir).sort();
  assert.equal(files.length, 2);
  assert.notEqual(files[0], files[1]);
  for (const f of files) {
    assert.match(f, /^[0-9a-f-]{36}-same\.tar\.gz$/i, `expected UUID-prefixed unique filename, got ${f}`);
  }
  const contents = files.map(f => readFileSync(join(h.incomingDir, f))[0]).sort();
  assert.deepEqual(contents, [0x61, 0x62], 'concurrent uploads must not overwrite each other');

  // Abort both uploads mid-stream and confirm both partial files are cleaned up.
  s1.destroy();
  s2.destroy();
  const cleaned = await waitFor(() => readdirSync(h.incomingDir).length === 0);
  assert.ok(cleaned, `expected aborted partial files to be cleaned up, remaining: ${readdirSync(h.incomingDir).join(', ')}`);
});

test('POST /api/engine/from-file still rejects unsupported extensions with 400 and allows uploads within the byte cap', async t => {
  const h = await startHost({ STRATA_MAX_ENGINE_UPLOAD_BYTES: '4096' });
  t.after(h.done);

  const badExt = await fetch(`http://127.0.0.1:${h.port}/api/engine/from-file`, {
    method: 'POST',
    headers: { 'x-file-name': 'not-an-engine.bin' },
    body: Buffer.alloc(64, 0x41),
  });
  assert.equal(badExt.status, 400);
  assert.equal(existsSync(h.incomingDir), false, 'unsupported extension should not create incoming-engine');

  const withinCap = await fetch(`http://127.0.0.1:${h.port}/api/engine/from-file`, {
    method: 'POST',
    headers: { 'x-file-name': 'valid.tar.gz' },
    body: Buffer.alloc(1024, 0x42),
  });
  assert.notEqual(withinCap.status, 413, 'upload within byte limit must not be rejected with 413');
  assert.notEqual(withinCap.status, 400, 'valid extension within byte limit must not be rejected with 400');
});
