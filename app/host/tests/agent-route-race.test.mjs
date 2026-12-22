// SOAK-APP 11-17 12:39: after a model reload three chats started a turn at once on a route the running Harness did not know; two of them got "Starting..." and
// "Reading your message..." and then no frame for 20 minutes while the Harness did the work. These tests drive the real bridge with a fake gateway (no Harness) and pin
// the safety net: (a) only items that belong to a turn show that it is alive, (b) a turn that never becomes live ends with a plain message, (c) a restart of the Harness
// waits for a chat that already holds the running one, (d) a stream opened on a closed gateway tells its owner.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { GatewayClient } from '../server/agent/gateway-client.mjs';
import { HarnessProcess } from '../server/agent/harness-runtime.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const instance = id => ({ id, label: 'S', baseUrl: 'http://127.0.0.1:9', modelId: `m-${id}`, context: 32768, slots: 2 });
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

/** A bridge over fake runtimes: every start of the "Harness" is recorded, every stop too; a gateway that answers what the start of a turn asks. */
function rig(t, { instances, hold = null, holdPrompt = null, ...options } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-race-'));
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  const current = { list: instances ?? [instance('i1')] };
  const starts = [], stops = [], sessions = new Map(), follows = [];
  let made = 0;
  const startRuntimeImpl = async profile => {
    const number = ++made;
    starts.push({ number, routes: profile.routes.map(r => r.modelId) });
    const permissions = new Map();
    const gw = {
      closed: false,
      close() { gw.closed = true; },
      async rpc(method, args = {}) {
        if (method === 'session/create') { const id = `sess-${number}-${sessions.size + 1}`; sessions.set(id, number); return { sessionId: id }; }
        if (method === 'session/selectModel') { if (hold) await hold(args); return {}; }
        if (method === 'session/prompt' && holdPrompt) await holdPrompt(args);
        if (method === 'session/projections') return { values: { permissions: { currentValue: permissions.get(args.request?.sessionId) ?? null } } };
        if (method === 'commands/execute') {
          const m = /^\/permission (\S+)/.exec(args.line ?? '');
          if (m) { permissions.set(args.agentId, m[1]); return { result: { kind: 'success' } }; }
          return { result: { kind: 'error', text: 'unknown command' } };
        }
        return {};
      },
      openStream(endpoint, args, handlers) {
        const entry = { endpoint, args, handlers, closed: false, gw: number };
        if (endpoint === 'session/follow') { follows.push(entry); queueMicrotask(() => handlers.onItem?.({ type: 'snapshot', cursor: 0, records: [] })); }
        return { close: () => { entry.closed = true; } };
      },
    };
    return { hp: { running: true, pid: 1000 + number, stop: async () => { stops.push(number); } }, gw, profile, clientId: 'c', events: { close() {} } };
  };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => current.list, connections: () => [], env: process.env, startRuntimeImpl, ...options });
  t.after(async () => { await bridge.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const turn = (chatId, extra = {}) => {
    const frames = [];
    const done = bridge.runTurn({ chatId, message: 'hello', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), requestId: `req-${chatId}`, ...extra }).catch(e => ({ thrown: e }));
    return { frames, done, ended: () => frames.some(f => f.type === 'done' || f.type === 'error'), error: () => frames.find(f => f.type === 'error') };
  };
  /** An event of the session's own stream, as the Harness sends it (follow items go to the turn that follows the session). */
  const push = (sessionIndex, item) => follows[sessionIndex]?.handlers.onItem?.(item);
  return { bridge, current, starts, stops, follows, turn, push, ws };
}
const untilEnded = async (turn, ms) => { const t0 = Date.now(); while (!turn.ended() && Date.now() - t0 < ms) await sleep(50); return turn.ended(); };

test('(b) a turn whose own message never shows up in the session events ends with a plain message, also while the engine works for other chats', async t => {
  // the engine's progress changes all the time (it serves other chats), so neither the stall limit nor the engine grace may be what ends it
  let ticks = 0;
  const r = rig(t, { liveMs: 700, stallMs: 4000, stallToolMs: 4000, engineGraceMs: 600_000, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(1000);
  assert.equal(r.follows.length, 1, 'the turn follows its session');
  // events of the session that are not this turn's (an older turn, a replay) arrive while it waits
  for (let i = 1; i <= 5; i++) r.push(0, { type: 'event', event: { seq: i, type: 'step/start', data: {} } });
  assert.equal(await untilEnded(x, 4000), true, 'the turn ended instead of waiting for ever');
  const e = x.error();
  assert.ok(e, JSON.stringify(x.frames.map(f => f.type)));
  assert.match(e.message, /The assistant stopped answering for .*so I ended this turn\. Anything it already finished is kept\. Send your message again to go on\./);
});

test('(a) events that are not this turn\'s do not keep it alive: after the engine grace the stall limit ends it', async t => {
  let ticks = 0;
  const r = rig(t, { liveMs: 3_600_000, stallMs: 1200, stallToolMs: 1200, engineGraceMs: 500, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(300);
  let seq = 0;
  const noise = setInterval(() => r.push(0, { type: 'event', event: { seq: ++seq, type: 'step/start', data: {} } }), 100);
  t.after(() => clearInterval(noise));
  assert.equal(await untilEnded(x, 6000), true, 'dropped events kept the turn alive');
  clearInterval(noise);
  assert.match(x.error()?.message ?? '', /The assistant stopped answering/);
});

test('a turn that does become live (its own user message arrives) is not ended by the fuse', async t => {
  let ticks = 0;
  const r = rig(t, { liveMs: 600, stallMs: 4000, stallToolMs: 4000, engineGraceMs: 600_000, engineProgress: () => ++ticks });
  const x = r.turn('chat-x');
  await sleep(300);
  r.push(0, { type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: 'req-chat-x' } } } });
  await sleep(1500);
  assert.equal(x.ended(), false, 'a live turn waits for the model');
  await r.bridge.stop('chat-x').catch(() => {});
});

test('(c) a restart of the Harness waits for a chat that already holds the running one, and goes on when that chat\'s turn has ended', async t => {
  const gate = deferred();
  let held = 0;
  const r = rig(t, { liveMs: 600, stallMs: 4000, stallToolMs: 4000, hold: async () => { if (++held === 1) await gate.promise; } });
  const x = r.turn('chat-x');                         // gets the first Harness, then waits in selectModel: it holds it without being a turn yet
  await sleep(300);
  assert.equal(r.starts.length, 1);
  r.current.list = [instance('i2')];                  // the model was reloaded: the route set changed
  const y = r.turn('chat-y');                         // needs a Harness that knows the new route
  await sleep(500);
  assert.deepEqual(r.stops, [], 'the Harness is not stopped under a chat that is starting on it');
  assert.equal(r.starts.length, 1);
  gate.resolve();                                      // x goes on, never becomes live, and ends by the fuse: then the restart may happen
  assert.equal(await untilEnded(x, 4000), true);
  await sleep(500);
  assert.deepEqual(r.stops, [1], 'the first Harness is stopped once nobody works on it');
  assert.equal(r.starts.length, 2, 'the second Harness knows the new route');
  assert.deepEqual(r.starts[1].routes, ['m-i2']);
  assert.equal(await untilEnded(y, 4000), true, 'the other chat\'s turn ran on the new Harness and ended too');
});

test('(d) a stream opened on a closed gateway tells its owner at once, and one closed before it opened does too', async () => {
  const gw = new GatewayClient({ baseUrl: 'http://127.0.0.1:9', token: 'x' });
  const first = [];
  const early = gw.openStream('session/follow', { request: {} }, { onError: e => first.push(e.code), onItem: () => first.push('item') });
  gw.close();                                          // closed while the stream was waiting for its socket
  await sleep(50);
  assert.deepEqual(first, ['gateway/closed'], 'a stream that never opened tells its owner when the client is closed');
  assert.equal(gw.closed, true);
  const second = [];
  gw.openStream('session/follow', { request: {} }, { onError: e => second.push(e.code), onItem: () => second.push('item') });
  await sleep(50);
  assert.deepEqual(second, ['gateway/closed'], 'a stream opened on a closed client tells its owner');
  early.close();
});

const event = (seq, type, data = {}) => ({ type: 'event', event: { seq, type, time: Date.now(), data } });
function live(r, chatId, index) {
  r.push(index, event(1, 'user/message', { source: { rpcId: `req-${chatId}` } }));
  r.push(index, event(2, 'turn/start'));
}

test('Stop frees the chat while model selection is still unanswered', async t => {
  const selecting = deferred();
  const r = rig(t, { hold: () => { selecting.resolve(); return new Promise(() => {}); } });
  const x = r.turn('start-stuck');
  await selecting.promise;
  assert.equal((await r.bridge.stop('start-stuck')).ended, 'cancelled-before-start');
  assert.equal((await x.done).cancelled, true);
  assert.equal(x.frames.at(-1).type, 'done');
  assert.equal((await r.bridge.stop('start-stuck')).reason, 'no active turn');
});

test('a prompt with no receipt cannot leave the chat marked busy', async t => {
  const r = rig(t, { holdPrompt: () => new Promise(() => {}), controlRpcMs: 150 });
  const x = r.turn('prompt-stuck');
  assert.ok(await untilEnded(x, 2000));
  assert.match(x.error()?.message, /did not take this message/);
  await x.done;
  assert.equal(r.bridge.sessionOf('prompt-stuck'), null);
  assert.equal((await r.bridge.stop('prompt-stuck')).reason, 'no active turn');
});

test('Stop without turn/end closes the stream and retires the affected session', async t => {
  const r = rig(t);
  const x = r.turn('cancel-stuck');
  await sleep(100);
  live(r, 'cancel-stuck', 0);
  const result = await r.bridge.stop('cancel-stuck', { waitMs: 100 });
  assert.equal(result.ended, 'unconfirmed');
  assert.match(x.error()?.message, /did not confirm/);
  await x.done;
  assert.equal(r.bridge.sessionOf('cancel-stuck'), null);
});

test('helper EOF and an unconfirmed helper Stop both release the waiting parent', async t => {
  const r = rig(t, { helperStopMs: 150, stallMs: 5000 });
  for (const end of ['eof', 'stop']) {
    const parent = r.follows.length, child = parent + 1;
    const x = r.turn(end);
    await sleep(100);
    live(r, end, parent);
    r.push(parent, event(3, 'subagent/catalog', { childId: end + '-helper', label: 'Helper' }));
    r.push(parent, event(4, 'turn/end', { reason: { kind: 'completed' } }));
    await sleep(10);
    const caughtUp = [];
    const page = new AbortController();
    assert.ok(r.bridge.attach({ chatId: end, signal: page.signal, onFrame: frame => caughtUp.push(frame) }));
    assert.equal(caughtUp.find(f => f.type === 'agent')?.agent.status, 'queued');
    page.abort();
    if (end === 'eof') r.follows[child].handlers.onEnd();
    else await r.bridge.stopHelper({ chatId: end, helperId: end + '-helper' });
    assert.ok(await untilEnded(x, 2500));
    await x.done;
    assert.equal(x.frames.filter(f => f.type === 'agent').at(-1)?.agent.status, 'failed');
    assert.equal(x.frames.at(-1).type, 'done');
  }
});

test('an ordinary turn recovers committed text when every live chunk was lost', async t => {
  const r = rig(t);
  const x = r.turn('committed');
  await sleep(100);
  r.push(0, event(1, 'assistant/message', { message: { content: [{ type: 'text', text: 'Old' }] } }));
  r.push(0, event(2, 'user/message', { source: { rpcId: 'req-committed' } }));
  const answer = event(3, 'assistant/message', { message: { content: [{ type: 'text', text: 'Recovered answer.' }] } });
  r.push(0, answer);
  r.push(0, answer);  // A reconnect can replay the same durable event.
  r.push(0, event(4, 'turn/end', { reason: { kind: 'completed' } }));
  assert.ok(await untilEnded(x, 2000));
  await x.done;
  assert.deepEqual(x.frames.filter(f => f.type === 'delta').map(f => f.text), ['Recovered answer.']);
});

function makeFakeHarness(dir, script) {
  const harnessDir = join(dir, 'fake-harness');
  mkdirSync(join(harnessDir, 'lib'), { recursive: true });
  mkdirSync(join(harnessDir, 'node_modules'), { recursive: true });
  const bin = join(harnessDir, 'lib', 'bin.js');
  writeFileSync(bin, script, 'utf8');
  writeFileSync(join(harnessDir, 'package.json'), JSON.stringify({ name: 'fake-harness', version: '0.0.1', type: 'module' }), 'utf8');
  return { dir: harnessDir, bin, version: '0.0.1' };
}

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try { process.kill(pid, 0); return true; } catch (e) { return e?.code === 'EPERM'; }
}

test('HarnessProcess.start aborts promptly, stops the child, and skips harness.pid', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-hp-abort-'));
  t.after(() => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const harness = makeFakeHarness(dir, 'setInterval(() => {}, 60000);\n');
  const patchFile = join(dir, 'patch.yml');
  writeFileSync(patchFile, '', 'utf8');
  const pidFile = join(dir, 'harness.pid');

  // Pre-aborted signal rejects without spawning any child.
  const preAborted = new AbortController();
  preAborted.abort(new Error('already closed'));
  const hpPre = new HarnessProcess({ harness, home: join(dir, 'home-pre'), patchFile, cwd: join(dir, 'run-pre'), pidFile });
  await assert.rejects(() => hpPre.start({ timeoutMs: 5000, signal: preAborted.signal }), /already closed/);
  assert.equal(hpPre.pid, null);
  assert.equal(existsSync(pidFile), false);

  // Aborting while waiting for the loopback URL kills the child and skips writing harness.pid.
  const ac = new AbortController();
  const hp = new HarnessProcess({ harness, home: join(dir, 'home'), patchFile, cwd: join(dir, 'run'), pidFile });
  const starting = hp.start({ timeoutMs: 10_000, signal: ac.signal });
  for (let i = 0; i < 100 && !hp.pid; i++) await sleep(10);
  const childPid = hp.pid;
  assert.ok(childPid, 'child process spawned');
  ac.abort(new Error('bridge closed'));
  await assert.rejects(() => starting, /bridge closed/);
  assert.equal(hp.running, false);
  assert.equal(isPidAlive(childPid), false, 'child process was stopped');
  assert.equal(existsSync(pidFile), false, 'harness.pid was not written');
});

test('bridge.close during startRuntimeImpl stops the runtime, rejects waiting callers, and is idempotent', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-close-race-'));
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  t.after(() => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });

  const started = deferred();
  const releaseStart = deferred();
  let startCalls = 0;
  let stopCalls = 0;
  let gwClosed = false;
  let eventsClosed = false;
  let observedSignal = null;

  const bridge = createAgentBridge({
    dataDir: dir,
    localInstances: () => [instance('i1')],
    connections: () => [],
    env: process.env,
    startRuntimeImpl: async (profile, { signal } = {}) => {
      startCalls += 1;
      observedSignal = signal;
      started.resolve();
      // Deliberately resolve *after* close() to exercise the post-await closeEpoch guard.
      await releaseStart.promise;
      return {
        hp: { running: true, pid: 4242, stop: async () => { stopCalls += 1; } },
        gw: { close() { gwClosed = true; }, async rpc() { return {}; }, openStream() { return { close() {} }; } },
        profile,
        clientId: 'c',
        events: { close() { eventsClosed = true; } },
      };
    },
  });

  const frames1 = [], frames2 = [];
  const turn1 = bridge.runTurn({ chatId: 'c1', message: 'hello', workspacePath: ws, mode: 'bypass', onFrame: f => frames1.push(f), requestId: 'r1' }).catch(e => ({ thrown: e }));
  await started.promise;
  // Second caller waits on `starting` in ensureRuntime.
  const turn2 = bridge.runTurn({ chatId: 'c2', message: 'hello', workspacePath: ws, mode: 'bypass', onFrame: f => frames2.push(f), requestId: 'r2' }).catch(e => ({ thrown: e }));
  await sleep(30);

  // Repeated concurrent close() calls must abort startup, await teardown, and not throw.
  let close1Done = false;
  const close1 = bridge.close().then(() => { close1Done = true; });
  const close2 = bridge.close();
  await sleep(30);
  assert.equal(observedSignal?.aborted, true, 'startingAbort signal was aborted');
  assert.equal(close1Done, false, 'close() waits for in-flight startup to settle');

  releaseStart.resolve();
  await Promise.all([close1, close2]);
  const [res1, res2] = await Promise.all([turn1, turn2]);

  assert.equal(startCalls, 1, 'waiting caller did not loop to spawn a second runtime');
  assert.equal(stopCalls, 1, 'runtime returned after close() was stopped');
  assert.equal(gwClosed, true);
  assert.equal(eventsClosed, true);
  assert.equal(bridge._debug().rt, null, 'rt was never published');
  assert.equal(res1?.thrown?.code, 'agent-closed', 'initiating caller rejected with agent-closed');
  assert.equal(res2?.thrown?.code, 'agent-closed', 'waiting caller rejected with agent-closed');
});

test('bridge.close stops a real HarnessProcess during hp.start and during gw.connect with no stale harness.pid', async t => {
  for (const phase of ['hp.start', 'gw.connect']) {
    const dir = mkdtempSync(join(tmpdir(), `strata-real-close-${phase.replace('.', '-')}-`));
    const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
    t.after(() => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });

    const marker = join(dir, 'child.pid');
    const script = phase === 'hp.start'
      ? `import { writeFileSync } from 'node:fs';\nwriteFileSync(${JSON.stringify(marker)}, String(process.pid));\nsetInterval(() => {}, 60000);\n`
      : `import { writeFileSync } from 'node:fs';\nimport { createServer } from 'node:http';\nwriteFileSync(${JSON.stringify(marker)}, String(process.pid));\nconst s = createServer(() => {});\ns.listen(0, '127.0.0.1', () => { const { port } = s.address(); console.log('http://127.0.0.1:' + port + '/?token=tok123'); });\n`;
    const harness = makeFakeHarness(dir, script);
    const bridge = createAgentBridge({
      dataDir: dir,
      localInstances: () => [instance('i1')],
      connections: () => [],
      env: { ...process.env, STRATA_HARNESS_DIR: harness.dir },
      startTimeoutMs: 10_000,
      controlRpcMs: 10_000,
    });
    const frames = [];
    const turn = bridge.runTurn({ chatId: 'real', message: 'hello', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), requestId: 'req-real' }).catch(e => ({ thrown: e }));

    const pidFile = join(dir, 'agent', 'harness.pid');
    for (let i = 0; i < 200; i++) {
      if (phase === 'hp.start' && existsSync(marker)) break;
      if (phase === 'gw.connect' && existsSync(pidFile)) break;
      await sleep(20);
    }
    assert.equal(existsSync(marker), true, `${phase}: child process started`);
    if (phase === 'gw.connect') assert.equal(existsSync(pidFile), true, 'gw.connect: harness.pid written before connect');
    const childPid = Number(await import('node:fs').then(fs => fs.readFileSync(marker, 'utf8')));

    await bridge.close();
    await turn;

    assert.equal(isPidAlive(childPid), false, `${phase}: child process stopped before close() resolved`);
    assert.equal(existsSync(pidFile), false, `${phase}: no stale harness.pid left behind`);
    assert.equal(bridge._debug().rt, null, `${phase}: rt not published`);
  }
});

test('resumeAfterUpdate can start a fresh runtime after close() cancelled an earlier startup', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-resume-after-close-'));
  const ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  t.after(() => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });

  const firstStarted = deferred();
  let startCount = 0;
  let stopCount = 0;
  const follows = [];
  const bridge = createAgentBridge({
    dataDir: dir,
    localInstances: () => [instance('i1')],
    connections: () => [],
    env: process.env,
    startRuntimeImpl: async (profile, { signal } = {}) => {
      const n = ++startCount;
      if (n === 1) {
        firstStarted.resolve();
        await new Promise((_, reject) => {
          if (signal?.aborted) return reject(signal.reason);
          signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
        });
      }
      const gw = {
        close() {},
        async rpc(method) {
          if (method === 'session/create') return { sessionId: `sess-${n}` };
          if (method === 'session/projections') return { values: { permissions: { currentValue: 'strata-bypass' } } };
          if (method === 'commands/execute') return { result: { kind: 'success' } };
          return {};
        },
        openStream(endpoint, args, handlers) {
          const entry = { endpoint, args, handlers };
          if (endpoint === 'session/follow') { follows.push(entry); queueMicrotask(() => handlers.onItem?.({ type: 'snapshot', cursor: 0, records: [] })); }
          return { close() {} };
        },
      };
      return { hp: { running: true, pid: 5000 + n, stop: async () => { stopCount += 1; } }, gw, profile, clientId: 'c', events: { close() {} } };
    },
  });
  t.after(async () => { await bridge.close(); });

  const firstTurn = bridge.runTurn({ chatId: 'c1', message: 'first', workspacePath: ws, mode: 'bypass', onFrame: () => {}, requestId: 'r1' }).catch(e => ({ thrown: e }));
  await firstStarted.promise;
  await bridge.close();
  await firstTurn;
  assert.equal(bridge._debug().rt, null);

  await bridge.prepareForUpdate();
  const resumed = await bridge.resumeAfterUpdate();
  assert.equal(resumed.resumed, true);

  const frames = [];
  const secondTurn = bridge.runTurn({ chatId: 'c2', message: 'second', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), requestId: 'r2' });
  for (let i = 0; i < 100 && follows.length === 0; i++) await sleep(10);
  assert.equal(startCount, 2, 'fresh runtime started after resumeAfterUpdate');
  assert.ok(bridge._debug().rt, 'rt published for resumed runtime');
  follows[0].handlers.onItem({ type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: 'r2' } } } });
  follows[0].handlers.onItem({ type: 'event', event: { seq: 2, type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'Working again.' }] } } } });
  follows[0].handlers.onItem({ type: 'event', event: { seq: 3, type: 'turn/end', data: { reason: { kind: 'completed' } } } });
  await secondTurn;
  assert.deepEqual(frames.filter(f => f.type === 'delta').map(f => f.text), ['Working again.']);
  await bridge.close();
  assert.equal(stopCount, 1);
});
