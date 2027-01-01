// Agent LLM proxy enforces a strict request body byte cap and an explicit allowlist of methods and normalized /v1/ routes.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { createLlmProxy, DEFAULT_MAX_BODY_BYTES } from '../server/agent/llm-shape.mjs';
import { requestUrl } from '../server/util.mjs';

function sendRaw(port, { method = 'GET', path, headers = {}, body = null, chunked = false }) {
  return new Promise((resolve, reject) => {
    const reqHeaders = { ...headers };
    if (body !== null && !chunked && reqHeaders['content-length'] === undefined) {
      reqHeaders['content-length'] = String(Buffer.byteLength(body));
    }
    if (chunked) {
      delete reqHeaders['content-length'];
      reqHeaders['transfer-encoding'] = 'chunked';
    }
    let settled = false;
    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      if (err) reject(err);
      else resolve(value);
    };
    const req = http.request({ host: '127.0.0.1', port, path, method, headers: reqHeaders }, res => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => finish(null, { status: res.statusCode, headers: res.headers, text: Buffer.concat(chunks).toString('utf8') }));
      res.on('error', err => finish(err));
    });
    req.on('error', err => {
      // If the server already sent 413 and closed the connection while the client was still writing, wait briefly for 'response'.
      if (!settled) setTimeout(() => finish(err), 50);
    });
    if (body !== null) {
      if (chunked) {
        const buf = Buffer.isBuffer(body) ? body : Buffer.from(body);
        const step = Math.max(1, Math.floor(buf.length / 4));
        for (let i = 0; i < buf.length; i += step) {
          req.write(buf.subarray(i, i + step));
        }
        req.end();
      } else {
        req.end(body);
      }
    } else {
      req.end();
    }
  });
}

async function startFixture(t, { maxBodyBytes, baseOverride = null, samplingNow = () => null } = {}) {
  const seen = [];
  const upstream = http.createServer((req, res) => {
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      seen.push({ method: req.method, url: req.url, length: Buffer.byteLength(raw), body: raw });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, method: req.method, url: req.url }));
    });
  });
  await new Promise(r => upstream.listen(0, '127.0.0.1', r));
  const upstreamBase = `http://127.0.0.1:${upstream.address().port}/v1`;
  const routes = new Map([
    ['strata-local~s0', baseOverride ?? upstreamBase],
    ['api-custom~s0', baseOverride ?? upstreamBase],
  ]);
  const proxy = createLlmProxy({
    targetOf: key => routes.get(key) ?? null,
    samplingNow,
    ...(maxBodyBytes !== undefined ? { maxBodyBytes } : {}),
  });
  const front = http.createServer((req, res) => {
    const m = /^\/api\/internal\/agent-llm\/([^/]+)(\/.*)$/.exec(req.url);
    if (!m) {
      res.writeHead(404);
      res.end();
      return;
    }
    proxy(req, res, m[1], m[2]);
  });
  await new Promise(r => front.listen(0, '127.0.0.1', r));
  t.after(() => {
    front.close();
    upstream.close();
  });
  return { port: front.address().port, seen };
}

test('oversized request body returns 413 via content-length and chunked streaming without reaching upstream', async (t) => {
  const limit = 1024;
  const { port, seen } = await startFixture(t, { maxBodyBytes: limit });

  // 1. Oversized body with Content-Length header
  const big = Buffer.alloc(limit + 256, 0x61);
  const resLen = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: big,
  });
  assert.equal(resLen.status, 413);
  assert.match(resLen.text, /too large/i);
  assert.equal(seen.length, 0, 'oversized Content-Length request must not reach upstream');

  // 2. Oversized body sent via chunked transfer-encoding (no Content-Length header)
  const resChunked = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: big,
    chunked: true,
  });
  assert.equal(resChunked.status, 413);
  assert.match(resChunked.text, /too large/i);
  assert.equal(seen.length, 0, 'oversized chunked request must not reach upstream');

  // 3. Body within limit succeeds
  const small = JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'hi' }] });
  const resOk = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: small,
  });
  assert.equal(resOk.status, 200);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].url, '/v1/chat/completions');
});

test('default body limit is 32 MiB and rejects payloads exceeding it before contacting upstream', async (t) => {
  assert.equal(DEFAULT_MAX_BODY_BYTES, 32 * 1024 * 1024);
  const { port, seen } = await startFixture(t);

  // Send a request declaring Content-Length > DEFAULT_MAX_BODY_BYTES (early header rejection without allocating 33 MiB)
  const res = await new Promise((resolve, reject) => {
    const req = http.request({
      host: '127.0.0.1',
      port,
      path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'content-length': String(DEFAULT_MAX_BODY_BYTES + 1),
      },
    }, reply => {
      const chunks = [];
      reply.on('data', c => chunks.push(c));
      reply.on('end', () => resolve({ status: reply.statusCode, text: Buffer.concat(chunks).toString('utf8') }));
    });
    req.on('error', reject);
    req.flushHeaders();
  });
  assert.equal(res.status, 413);
  assert.match(res.text, /too large/i);
  assert.equal(seen.length, 0);
});

test('disallowed methods, non-/v1 paths, and encoded traversal paths are rejected without reaching upstream', async (t) => {
  const { port, seen } = await startFixture(t);

  // Disallowed methods
  const delAdmin = await sendRaw(port, {
    method: 'DELETE',
    path: '/api/internal/agent-llm/strata-local~s0/v1/admin/arbitrary-endpoint',
  });
  assert.equal(delAdmin.status, 405);

  const putChat = await sendRaw(port, {
    method: 'PUT',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    body: '{}',
  });
  assert.equal(putChat.status, 405);

  const getChat = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
  });
  assert.equal(getChat.status, 405);
  assert.equal(getChat.headers.allow, 'POST');

  const postModels = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/models',
    body: '{}',
  });
  assert.equal(postModels.status, 405);
  assert.equal(postModels.headers.allow, 'GET');

  // Encoded traversal, dot segments, backslashes, and null bytes
  for (const badPath of [
    '/api/internal/agent-llm/strata-local~s0/v1/..%2fhealth',
    '/api/internal/agent-llm/strata-local~s0/v1/%2e%2e/health',
    '/api/internal/agent-llm/strata-local~s0/v1/..%5chealth',
    '/api/internal/agent-llm/strata-local~s0/v1/chat/completions/../models',
    '/api/internal/agent-llm/strata-local~s0/v1/models%00',
    '/api/internal/agent-llm/strata-local~s0/v1//models',
  ]) {
    const res = await sendRaw(port, { method: 'GET', path: badPath });
    assert.equal(res.status, 400, `expected 400 for ${badPath}, got ${res.status}`);
  }

  // Non-/v1 and arbitrary /v1 paths
  for (const [method, badPath] of [
    ['GET', '/api/internal/agent-llm/api-custom~s0/settings'],
    ['POST', '/api/internal/agent-llm/strata-local~s0/v1/admin/arbitrary-endpoint'],
    ['GET', '/api/internal/agent-llm/strata-local~s0/health'],
  ]) {
    const res = await sendRaw(port, { method, path: badPath });
    assert.equal(res.status, 403, `expected 403 for ${method} ${badPath}, got ${res.status}`);
  }

  assert.equal(seen.length, 0, 'none of the rejected requests may reach upstream');
});

test('malformed upstream base URL returns 400 instead of throwing an uncaught exception', async (t) => {
  const { port, seen } = await startFixture(t, { baseOverride: 'http://[::1' });
  const res = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/strata-local~s0/v1/models',
  });
  assert.equal(res.status, 400);
  assert.match(res.text, /malformed/i);
  assert.equal(seen.length, 0);
});

test('allowed LLM endpoints forward properly including trailing slashes and query parameters', async (t) => {
  const { port, seen } = await startFixture(t, { samplingNow: () => ({ temperature: 0.2 }) });

  const chat = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', messages: [] }),
  });
  assert.equal(chat.status, 200);
  assert.equal(JSON.parse(seen[0].body).temperature, 0.2, 'chat/completions still applies response shaping');

  const chatTrailing = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions/',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', messages: [] }),
  });
  assert.equal(chatTrailing.status, 200);
  assert.equal(JSON.parse(seen[1].body).temperature, 0.2, 'trailing-slash chat/completions still applies response shaping');

  const completions = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/completions',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', prompt: 'hi' }),
  });
  assert.equal(completions.status, 200);
  assert.equal(seen[2].url, '/v1/completions');

  const responses = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/responses',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', input: 'hi' }),
  });
  assert.equal(responses.status, 200);
  assert.equal(seen[3].url, '/v1/responses');

  const models = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/strata-local~s0/v1/models?limit=5',
  });
  assert.equal(models.status, 200);
  assert.equal(seen[4].method, 'GET');
  assert.equal(seen[4].url, '/v1/models?limit=5');
});

test('host index.mjs llmRoute dispatch enforces limits and allowlist end-to-end', async (t) => {
  const seen = [];
  const upstream = http.createServer((req, res) => {
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      seen.push({ method: req.method, url: req.url, bytes: Buffer.concat(chunks).length });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"ok":true}');
    });
  });
  await new Promise(r => upstream.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${upstream.address().port}/v1`;
  const proxy = createLlmProxy({
    targetOf: key => (key === 'strata-local~s0' || key === 'api-custom~s0' ? base : null),
    samplingNow: () => null,
    maxBodyBytes: 2048,
  });
  // Mirrors app/host/server/index.mjs:1174-1176 & 2493-2494
  const front = http.createServer((req, res) => {
    const url = requestUrl(req);
    if (!url) { res.writeHead(400); res.end(); return; }
    const m = /^\/api\/internal\/agent-llm\/([A-Za-z0-9_.~-]+)(\/.*)$/.exec(url.pathname);
    if (!m) { res.writeHead(404); res.end(); return; }
    proxy(req, res, m[1], m[2] + (url.search ?? ''));
  });
  await new Promise(r => front.listen(0, '127.0.0.1', r));
  t.after(() => { front.close(); upstream.close(); });
  const port = front.address().port;

  const over = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: Buffer.alloc(4096, 0x78),
  });
  assert.equal(over.status, 413);

  const del = await sendRaw(port, {
    method: 'DELETE',
    path: '/api/internal/agent-llm/strata-local~s0/v1/admin/arbitrary-endpoint',
  });
  assert.equal(del.status, 405);

  const trav = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/strata-local~s0/v1/..%2fhealth',
  });
  assert.equal(trav.status, 400);

  const settings = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/api-custom~s0/settings',
  });
  assert.equal(settings.status, 403);

  assert.equal(seen.length, 0, 'all blocked requests must not reach upstream');

  const okChat = await sendRaw(port, {
    method: 'POST',
    path: '/api/internal/agent-llm/strata-local~s0/v1/chat/completions',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'm', messages: [{ role: 'user', content: 'ok' }] }),
  });
  assert.equal(okChat.status, 200);

  const okModels = await sendRaw(port, {
    method: 'GET',
    path: '/api/internal/agent-llm/strata-local~s0/v1/models',
  });
  assert.equal(okModels.status, 200);
  assert.equal(seen.length, 2);
});
