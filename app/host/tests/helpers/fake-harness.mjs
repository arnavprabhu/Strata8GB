/**
 * A stand-in for the DeepSeek Harness's `dsh web` gateway, for tests that need the agent bridge end to end without the real Harness or a model.
 * It speaks the two carriers the bridge uses (HTTP unary RPC and the `/api/remote.mux` WebSocket) on loopback and plays scripted sessions.
 *
 * `SCRIPT:bg` answers, ends its turn, and then, the way the Harness's job plugin does when a background command finishes, wakes the idle agent
 * with a completion notice and a turn of its own (no request id of the person's). That reply is streamed and committed at once, before anyone
 * could follow it; the turn ends a moment later, so a page can still take it over while it runs.
 * `FAKE_HARNESS_WAKE_MS` sets the pause before the wake (default 300).
 * Modelled on DeepSeek Harness (dsh) commit fcc0ad462172522aaf5c93a7b2e01f6b9f0b0159.
 */
import { createServer } from 'node:http';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

const token = randomUUID().replace(/-/g, '');
const wakeMs = Number(process.env.FAKE_HARNESS_WAKE_MS ?? 300);
const sessions = new Map();   // sessionId -> { id, events, followers:Set, permission, turn, ... }
const hostEventStreams = new Set();
const pendingApprovals = new Map(); // eventId -> { resolve }
const sleep = ms => new Promise(r => setTimeout(r, ms));

function emitHostEvent(value) {
  for (const send of hostEventStreams) send(value);
}

function makeSession(id, { rejectMode = false } = {}) {
  const s = {
    id, events: [], followers: new Set(), permission: 'strata-manual', turn: 0,
    cancelled: false, activeTurn: false, goal: null, rejectMode,
    model: null, provider: null, reasoningEffort: null,
    contextTokens: 2000, contextWindow: 32768,
  };
  sessions.set(id, s);
  return s;
}

function session(id) { return sessions.get(id); }
function append(s, type, data) {
  const event = { seq: s.events.length + 1, type, data, time: Date.now() };
  s.events.push(event);
  for (const f of s.followers) f({ type: 'event', event });
  return event;
}
function stream(s, frame) {
  for (const f of s.followers) f({ type: 'assistant-stream', frame });
}
function snapshot(s) {
  return {
    type: 'snapshot', cursor: s.events.length, hasMore: false, header: {}, projections: {},
    records: s.events.map(event => ({ type: 'event', event })),
    assistantStream: { revision: 1 },
  };
}

/** One model reply: the stream frames, then the committed message. */
async function reply(s, text, pauseMs = 0, { reasoning = '' } = {}) {
  const attemptId = `att-${randomUUID()}`;
  stream(s, { type: 'start', attemptId, turn: s.turn, step: 1 });
  let chunkIndex = 0;
  if (reasoning) {
    for (const w of reasoning.split(/(?<= )/)) {
      if (s.cancelled) break;
      stream(s, { type: 'chunk', attemptId, index: chunkIndex++, chunk: { type: 'reasoning-delta', index: 0, text: w } });
      if (pauseMs) await sleep(pauseMs);
    }
  }
  const words = text.split(/(?<= )/);
  let sent = '';
  for (const w of words) {
    if (s.cancelled) break;
    sent += w;
    stream(s, { type: 'chunk', attemptId, index: chunkIndex++, chunk: { type: 'text-delta', index: 0, text: w } });
    if (pauseMs) await sleep(pauseMs);   // `SCRIPT:slow`: a reply that takes a while, so a second page can take the turn over while it runs
  }
  stream(s, { type: 'end', attemptId });
  if (!s.cancelled) {
    append(s, 'assistant/message', { turn: s.turn, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: sent }] } });
    s.contextTokens += 6000;
  }
}

async function turn(s, message, body, { endReason } = {}) {
  s.turn++;
  s.cancelled = false;
  s.activeTurn = true;
  append(s, 'turn/start', { turn: s.turn });
  append(s, 'user/message', message);
  append(s, 'step/start', { turn: s.turn, step: 1 });
  let reason = endReason ?? { kind: 'completed' };
  try {
    const customReason = await body();
    if (customReason) reason = customReason;
  } finally {
    s.activeTurn = false;
  }
  if (s.cancelled) reason = { kind: 'cancelled' };
  append(s, 'step/end', { turn: s.turn, step: 1 });
  append(s, 'turn/end', { turn: s.turn, reason });
}

async function play(s, requestId, text) {
  const bg = /^SCRIPT:bg2?\b/.test(text), jobs = /^SCRIPT:bg2\b/.test(text) ? 2 : 1;   // `SCRIPT:bg2`: two background jobs, each finishing with its own turn
  const slow = /^SCRIPT:slow\b/.test(text);   // `SCRIPT:slow`: eight words, one every FAKE_HARNESS_SLOW_MS (default 200)
  const tool = /^SCRIPT:tool\b/.test(text);
  const thinking = /^SCRIPT:thinking\b/.test(text);
  const err = /^SCRIPT:error\b/.test(text);
  const approval = /^SCRIPT:approval\b/.test(text);
  const subagent = /^SCRIPT:subagent\b/.test(text);
  const hang = /^SCRIPT:hang\b/.test(text);
  const large = /^SCRIPT:large\b/.test(text);
  const msg = { source: { kind: 'user', rpcId: requestId }, content: [{ type: 'text', text }] };

  if (approval) {
    await turn(s, msg, async () => {
      const mode = s.permission ?? 'strata-manual';
      const callId = `call-${randomUUID().slice(0, 8)}`;
      append(s, 'tool/call', { turn: s.turn, step: 1, callId, name: 'write', arguments: JSON.stringify({ file_path: 'note.txt', content: 'hello' }) });
      if (mode === 'strata-bypass') {
        append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, isError: false, content: [{ type: 'text', text: 'Created note.txt' }] } });
        await reply(s, 'Wrote note.txt directly in bypass mode. ');
        return;
      }
      const eventId = `apr-${randomUUID().slice(0, 8)}`;
      if (mode === 'strata-plan') {
        append(s, 'approval/asked', { id: eventId, callId, reason: 'escalate sandbox to workspace-write: write note.txt' });
        append(s, 'approval/decided', { id: eventId, outcome: 'rejected' });
        append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, isError: true, content: [{ type: 'text', text: 'Error: the user rejected escalating' }] } });
        await reply(s, 'Cannot write files in plan mode. ');
        return;
      }
      let settled = false;
      const decision = new Promise(resolve => pendingApprovals.set(eventId, {
        resolve: value => { if (!settled) { settled = true; resolve(value); } },
      }));
      append(s, 'approval/asked', { id: eventId, callId, reason: 'Create or replace the file note.txt' });
      emitHostEvent({ type: 'waterfall', event: 'approval/request', eventId, agentId: s.id, request: { callId, toolName: 'write', reason: 'Create or replace the file note.txt' } });
      const outcome = await Promise.race([
        decision,
        (async () => {
          for (let i = 0; i < 400 && !settled && !s.cancelled; i++) await sleep(50);
          return 'rejected';
        })(),
      ]);
      pendingApprovals.delete(eventId);
      if (s.cancelled) {
        emitHostEvent({ type: 'cancel', eventId });
        return;
      }
      append(s, 'approval/decided', { id: eventId, outcome });
      if (outcome === 'allowed-once') {
        append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, isError: false, content: [{ type: 'text', text: 'Created note.txt' }] } });
        await reply(s, 'Approved and wrote note.txt. ');
      } else {
        append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, isError: true, content: [{ type: 'text', text: 'Error: the user rejected tool "write"' }] } });
        await reply(s, 'Tool write was denied. ');
      }
    });
    return;
  }
  if (subagent) {
    await turn(s, msg, async () => {
      const childId = randomUUID();
      const child = makeSession(childId);
      const callId = `call-${randomUUID().slice(0, 8)}`;
      append(s, 'tool/call', { turn: s.turn, step: 1, callId, name: 'subagent', arguments: JSON.stringify({ prompt: 'Inspect test suite', description: 'Inspect test suite' }) });
      append(s, 'subagent/catalog', { childId, label: 'Helper 1', mode: 'continuable', task: 'Inspect test suite' });
      append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, content: [{ type: 'text', text: `started subagent ${childId}` }] } });
      await sleep(60);
      await turn(child, { source: { kind: 'subagent' }, content: [{ type: 'text', text: 'Inspect test suite' }] }, async () => {
        const attemptId = `att-${randomUUID()}`;
        stream(child, { type: 'start', attemptId, turn: child.turn, step: 1 });
        stream(child, { type: 'chunk', attemptId, index: 0, chunk: { type: 'text-delta', index: 0, text: 'Checking tests. ' } });
        await sleep(40);
        stream(child, { type: 'chunk', attemptId, index: 1, chunk: { type: 'usage', usage: { inputTokens: 120, outputTokens: 30 } } });
        stream(child, { type: 'end', attemptId });
        append(child, 'assistant/message', { turn: child.turn, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: 'All checks passed.' }] } });
      });
      append(s, 'agent/inbox/spliced', { text: `Background subagent ${childId} completed: All checks passed.` });
      await reply(s, 'Helper 1 reported all checks passed. ');
    });
    return;
  }
  if (hang) {
    await turn(s, msg, async () => {
      for (let i = 0; i < 600 && !s.cancelled; i++) await sleep(50);
    });
    return;
  }
  if (large) {
    await turn(s, msg, async () => {
      s.contextTokens += 18000;
      await reply(s, 'Processed large context payload. ');
    });
    return;
  }
  if (tool) {
    await turn(s, msg, async () => {
      const callId = `call-${randomUUID().slice(0, 8)}`;
      append(s, 'tool/call', { turn: s.turn, step: 1, callId, name: 'read_file', arguments: JSON.stringify({ path: 'README.md' }) });
      await sleep(20);
      append(s, 'tool/result', { turn: s.turn, step: 1, message: { role: 'tool', toolCallId: callId, content: [{ type: 'text', text: 'Strata README contents' }] } });
      await reply(s, 'Read README.md successfully. ');
    });
    return;
  }
  if (thinking) {
    await turn(s, msg, () => reply(s, 'Here is the reasoned answer. ', 0, { reasoning: 'Analyzing the workspace state. ' }));
    return;
  }
  if (err) {
    await turn(s, msg, async () => ({ kind: 'error', message: 'Simulated gateway turn error' }));
    return;
  }

  await turn(s, msg, () => slow ? reply(s, 'alpha bravo charlie delta echo foxtrot golf hotel ', Number(process.env.FAKE_HARNESS_SLOW_MS ?? 200)) : reply(s, bg ? 'Started the job in the background. ' : `Echo: ${text}`));
  if (!bg) return;
  for (let job = 1; job <= jobs; job++) {
    await sleep(wakeMs);
    const notice = { source: { kind: 'tool-jobs', form: 'notice', summary: `job ${job} completed` }, content: [{ type: 'text', text: `Job ${job} completed with exit code 0. Output: ${job === 1 ? 42 : 43}` }] };
    await turn(s, notice, async () => { await reply(s, job === 1 ? 'The background job finished and printed 42. ' : 'The second job finished and printed 43. '); await sleep(800); });
  }
}

function rpc(method, args) {
  const r = args.request ?? {};
  switch (method) {
    case 'session/create': {
      const sessionId = randomUUID();
      const rejectMode = !!(r.cwd && existsSync(join(r.cwd, '.fake-reject-mode')));
      makeSession(sessionId, { rejectMode });
      return { sessionId };
    }
    case 'session/selectModel': {
      const s = session(r.sessionId);
      if (!s) throw Object.assign(new Error('no such session'), { code: 'session/not-found' });
      s.model = r.model ?? null;
      s.provider = r.provider ?? null;
      s.reasoningEffort = r.reasoningEffort ?? null;
      return {};
    }
    case 'session/cancel': {
      const s = session(r.sessionId);
      if (s) s.cancelled = true;
      return { cancelled: !!s?.activeTurn };
    }
    case 'session/projections': return { values: { permissions: { currentValue: session(r.sessionId)?.permission ?? null } } };
    case 'commands/execute': {
      const line = String(args.line ?? '');
      const s = session(args.agentId);
      const m = /^\/permission\s+(\S+)/.exec(line);
      if (m && s && !s.rejectMode) s.permission = m[1];
      if (/^\/strata-context\b/.test(line)) {
        const tokens = s?.contextTokens ?? 2000;
        const window = s?.contextWindow ?? 32768;
        return { result: { kind: 'success', text: JSON.stringify({ tokens, window }) } };
      }
      if (/^\/compact\b/.test(line)) {
        if (!s) throw Object.assign(new Error('no such session'), { code: 'session/not-found' });
        if (s.activeTurn) return { result: { kind: 'error', text: 'Session is not idle' } };
        if (s.contextTokens <= 4000) return { result: { kind: 'success', text: 'Nothing to compact.' } };
        s.contextTokens = Math.max(2000, Math.round(s.contextTokens * 0.35));
        return { result: { kind: 'success', text: 'Compacted conversation history.' } };
      }
      return { result: { kind: 'success', text: /strata-gate/.test(line) ? 'strata-gate active' : '' } };
    }
    case 'goals/create': {
      const s = session(args.agentId);
      if (!s) throw Object.assign(new Error('no such session'), { code: 'session/not-found' });
      s.goal = {
        id: `goal-${randomUUID().slice(0, 8)}`,
        revision: 1,
        objective: String(r.objective ?? ''),
        phase: 'active',
        roundsStarted: 1,
        maxGoalRounds: r.maxGoalRounds ?? null,
      };
      void turn(s, { source: { kind: 'goal' }, content: [{ type: 'text', text: s.goal.objective }] }, () => reply(s, `Working on goal: ${s.goal.objective} `));
      return s.goal;
    }
    case 'goals/get': {
      const s = session(args.agentId);
      return s?.goal ?? null;
    }
    case 'goals/pause': {
      const s = session(args.agentId);
      if (!s?.goal) throw Object.assign(new Error('no goal'), { code: 'goal/not-found' });
      s.goal.phase = 'paused';
      s.goal.revision++;
      return s.goal;
    }
    case 'goals/resume': {
      const s = session(args.agentId);
      if (!s?.goal) throw Object.assign(new Error('no goal'), { code: 'goal/not-found' });
      s.goal.phase = 'active';
      s.goal.revision++;
      s.goal.roundsStarted++;
      void turn(s, { source: { kind: 'goal' }, content: [{ type: 'text', text: s.goal.objective }] }, () => reply(s, `Resumed goal: ${s.goal.objective} `));
      return s.goal;
    }
    case 'goals/edit': {
      const s = session(args.agentId);
      if (!s?.goal) throw Object.assign(new Error('no goal'), { code: 'goal/not-found' });
      s.goal.objective = String(r.objective ?? s.goal.objective);
      s.goal.revision++;
      return s.goal;
    }
    case 'goals/complete': {
      const s = session(args.agentId);
      if (!s?.goal) throw Object.assign(new Error('no goal'), { code: 'goal/not-found' });
      s.goal.phase = 'complete';
      s.goal.revision++;
      return s.goal;
    }
    case 'goals/clear': {
      const s = session(args.agentId);
      if (s) s.goal = null;
      return {};
    }
    case 'session/prompt': {
      const s = session(r.sessionId);
      if (!s) throw Object.assign(new Error('no such session'), { code: 'session/not-found' });
      void play(s, r.requestId, (r.content ?? []).map(p => p.text ?? '').join(''));
      return {};
    }
    case '$events/result': {
      const entry = pendingApprovals.get(args.eventId);
      if (entry) {
        pendingApprovals.delete(args.eventId);
        entry.resolve(args.outcome?.value ?? 'rejected');
      }
      return { ok: true };
    }
    case 'subagents/prompt': {
      const child = session(r.childSessionId);
      if (!child) throw Object.assign(new Error('no such subagent'), { code: 'session/not-found' });
      const text = (r.content ?? []).map(p => p.text ?? '').join('');
      void turn(child, { source: { kind: 'user', rpcId: r.requestId }, content: [{ type: 'text', text }] }, () => reply(child, `Helper received: ${text} `));
      return { accepted: true };
    }
    case 'subagents/interruptByParent': {
      const child = session(args.childSessionId ?? r.childSessionId);
      if (child) child.cancelled = true;
      return { interrupted: !!child };
    }
    default: return null;   // other optional endpoints
  }
}

// -- a minimal RFC 6455 server: text frames, close and ping, which is all the bridge sends ---------------------------------------

function sendText(socket, text) {
  const data = Buffer.from(text);
  const head = data.length < 126 ? Buffer.from([0x81, data.length])
    : data.length < 65536 ? Buffer.from([0x81, 126, data.length >> 8, data.length & 255])
    : Buffer.concat([Buffer.from([0x81, 127]), (() => { const b = Buffer.alloc(8); b.writeBigUInt64BE(BigInt(data.length)); return b; })()]);
  if (!socket.destroyed) socket.write(Buffer.concat([head, data]));
}
function frames(socket, onText) {
  let buf = Buffer.alloc(0);
  socket.on('data', chunk => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const op = buf[0] & 15; let len = buf[1] & 127; let at = 2;
      if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); at = 4; }
      else if (len === 127) { if (buf.length < 10) return; len = Number(buf.readBigUInt64BE(2)); at = 10; }
      const masked = (buf[1] & 128) !== 0;
      if (buf.length < at + (masked ? 4 : 0) + len) return;
      const mask = masked ? buf.subarray(at, at + 4) : null; at += masked ? 4 : 0;
      const payload = Buffer.from(buf.subarray(at, at + len));
      if (mask) for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      buf = buf.subarray(at + len);
      if (op === 1) onText(payload.toString());
      else if (op === 8) { socket.end(Buffer.from([0x88, 0])); return; }
      else if (op === 9) socket.write(Buffer.concat([Buffer.from([0x8a, payload.length]), payload]));
    }
  });
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (req.method === 'GET' && url.pathname === '/') {
    if (url.searchParams.get('token') !== token) { res.writeHead(403).end(); return; }
    res.writeHead(302, { 'set-cookie': 'dsh-auth-fake=1; Path=/', location: '/' }).end();
    return;
  }
  if (req.method === 'POST' && url.pathname.startsWith('/api/')) {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      const method = url.pathname.slice(5);
      let result;
      try { result = { ok: true, value: rpc(method, JSON.parse(body).payload?.args ?? {}) }; }
      catch (e) { result = { ok: false, error: { code: e.code ?? 'fake/error', message: e.message } }; }
      res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ result }));
    });
    return;
  }
  res.writeHead(404).end();
});

server.on('upgrade', (req, socket) => {
  if (!String(req.headers.cookie ?? '').includes('dsh-auth-fake=1')) { socket.destroy(); return; }
  const accept = createHash('sha1').update(`${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest('base64');
  socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
  const open = new Map();   // streamId -> stop
  socket.on('close', () => { for (const stop of open.values()) stop(); open.clear(); });
  socket.on('error', () => {});
  frames(socket, text => {
    let m; try { m = JSON.parse(text); } catch { return; }
    if (m.type === 'cancel') { open.get(m.streamId)?.(); open.delete(m.streamId); return; }
    if (m.type !== 'open') return;
    const send = value => sendText(socket, JSON.stringify({ type: 'item', streamId: m.streamId, value }));
    if (m.endpoint === '$events') {
      hostEventStreams.add(send);
      send({ type: 'ready', clientId: 'fake-client-1' });
      open.set(m.streamId, () => hostEventStreams.delete(send));
      return;
    }
    if (m.endpoint !== 'session/follow') { open.set(m.streamId, () => {}); return; }
    const addr = m.payload?.args?.request?.address ?? {};
    const targetId = addr.kind === 'subagent' ? addr.childSessionId : addr.sessionId;
    const s = session(targetId);
    if (!s) { sendText(socket, JSON.stringify({ type: 'error', streamId: m.streamId, error: { code: 'session/not-found', message: 'no such session' } })); return; }
    send(snapshot(s));
    s.followers.add(send);
    open.set(m.streamId, () => s.followers.delete(send));
  });
});

server.listen(0, '127.0.0.1', () => { process.stdout.write(`http://127.0.0.1:${server.address().port}/?token=${token}\n`); });
