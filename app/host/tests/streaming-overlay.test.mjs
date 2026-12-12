/** Regression tests for isolating streaming text in an overlay store and batching layout reads. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

function makeClientStub() {
  return `
    export class ApiError extends Error { constructor(status, message) { super(message); this.status = status; } }
    export const api = {
      get: async (path) => (typeof globalThis.__testApiGet === 'function' ? globalThis.__testApiGet(path) : ({})),
      post: async () => ({ stopped: false }),
      del: async () => ({}),
      put: async () => ({}),
    };
    export const onEvent = () => () => {};
    export async function streamPost(path, body, onFrame, signal) {
      if (typeof globalThis.__testStreamPost !== 'function') {
        throw new Error('__testStreamPost not configured');
      }
      return globalThis.__testStreamPost(path, body, onFrame, signal);
    }
  `;
}

function makeReactStub() {
  return `
    export const __storeSubs = [];
    export const useSyncExternalStore = (subscribe, get) => {
      if (typeof globalThis.__captureSubscribe === 'function') globalThis.__captureSubscribe(subscribe);
      return get();
    };
    export const useEffect = () => {};
    export const useState = value => [value, () => {}];
    export const useRef = value => ({ current: value });
  `;
}

async function loadStore() {
  const entry = fileURLToPath(new URL('../src/lib/store.ts', import.meta.url));
  const result = await build({
    entryPoints: [entry],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    loader: { '.json': 'json' },
    plugins: [{
      name: 'stubs',
      setup(b) {
        b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'stub' }));
        b.onResolve({ filter: /^\.\/client$/ }, (args) => {
          if (args.importer.endsWith('store.ts')) return { path: 'client', namespace: 'stub' };
          return null;
        });
        b.onLoad({ filter: /^react$/, namespace: 'stub' }, () => ({ contents: makeReactStub(), loader: 'js' }));
        b.onLoad({ filter: /^client$/, namespace: 'stub' }, () => ({ contents: makeClientStub(), loader: 'js' }));
      },
    }],
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

async function loadChatMetrics() {
  const entry = fileURLToPath(new URL('../src/lib/chat-metrics.ts', import.meta.url));
  const result = await build({
    entryPoints: [entry],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

// Minimal browser globals for store.ts in Node
globalThis.window ??= globalThis;
globalThis.document ??= {
  documentElement: { dataset: {}, style: { setProperty() {} } },
  visibilityState: 'visible',
  hasFocus: () => true,
  addEventListener() {},
};
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.navigator ??= { language: 'en' };
globalThis.location ??= { hash: '#/chat', pathname: '/', search: '', href: 'http://localhost/#/chat' };
globalThis.history ??= { pushState() {}, replaceState() {} };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('delta and reasoning flushes update only the overlay without replacing state.sessions', async () => {
  const store = await loadStore();
  const s1 = store.newSession();

  let emitFrame;
  let finishStream;
  globalThis.__testStreamPost = async (_path, _body, onFrame) => {
    emitFrame = onFrame;
    await new Promise((resolve) => { finishStream = resolve; });
  };

  const turn = store.sendMessage('Hello world');
  // Wait for streamPost to be invoked after initial user+assistant message creation
  for (let i = 0; i < 40 && !emitFrame; i++) await sleep(5);
  assert.ok(emitFrame, 'streamPost should start');

  emitFrame({ type: 'start', model: 'qwen-test', contextMax: 32768 });
  const sessionsAfterStart = store.getState().sessions;
  const activeMsg = sessionsAfterStart.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(activeMsg.streaming, true);

  // Attach a store subscriber (like Sidebar / useBoardNeed) and a focused live-message subscriber
  let storeNotifies = 0;
  let liveNotifies = 0;
  let capturedSub = null;
  globalThis.__captureSubscribe = (sub) => { capturedSub = sub; };
  store.useStore((s) => s.sessions);
  const unsubStore = capturedSub(() => { storeNotifies += 1; });
  store.useLiveMessage(s1.id, activeMsg.id);
  const unsubLive = capturedSub(() => { liveNotifies += 1; });
  globalThis.__captureSubscribe = null;

  // Send reasoning and delta frames across multiple 90 ms flush intervals
  emitFrame({ type: 'reasoning', text: 'Thinking step 1. ' });
  await sleep(110);
  assert.strictEqual(store.getState().sessions, sessionsAfterStart, 'reasoning flush must not replace state.sessions');
  assert.equal(storeNotifies, 0, 'store subscribers must not be notified on reasoning flush');
  assert.equal(liveNotifies, 1, 'live message subscriber should be notified on reasoning flush');

  emitFrame({ type: 'delta', text: 'First ' });
  emitFrame({ type: 'delta', text: 'chunk. ' });
  await sleep(110);
  assert.strictEqual(store.getState().sessions, sessionsAfterStart, 'first delta flush must not replace state.sessions');
  assert.equal(storeNotifies, 0, 'store subscribers must not be notified on delta flush');
  assert.equal(liveNotifies, 2, 'live message subscriber should be notified on first delta flush');

  emitFrame({ type: 'delta', text: 'Second chunk.' });
  await sleep(110);
  assert.strictEqual(store.getState().sessions, sessionsAfterStart, 'second delta flush must not replace state.sessions');
  assert.equal(storeNotifies, 0, 'store subscribers must not be notified on second delta flush');
  assert.equal(liveNotifies, 3, 'live message subscriber should be notified on second delta flush');

  unsubStore();
  unsubLive();

  // Verify overlay holds the live text, reasoning, and token estimates
  const overlay = store.getStreamingOverlay(s1.id, activeMsg.id);
  assert.ok(overlay, 'overlay entry should exist');
  assert.equal(overlay.content, 'First chunk. Second chunk.');
  assert.equal(overlay.reasoning, 'Thinking step 1. ');
  assert.ok(typeof overlay.reasoningStartedAt === 'number');
  assert.ok(typeof overlay.reasoningMs === 'number');
  assert.ok(overlay.tokens > 0);
  assert.ok(overlay.inputTokens > 0);
  assert.equal(store.getSessionOverlayText(s1.id), 'First chunk. Second chunk.');
  assert.strictEqual(store.getSessionStreamingOverlay(s1.id), overlay);

  // Verify committed state.sessions still has empty content before structural boundary
  const storedMsgBeforeCommit = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(storedMsgBeforeCommit.content, '');

  // Structural boundary: agent-tool frame commits full overlay into state.sessions
  emitFrame({
    type: 'agent-tool',
    tool: { id: 't1', name: 'read', args: {}, preview: 'read file', effect: 'read', scope: 'workspace', state: 'running' },
  });
  assert.notStrictEqual(store.getState().sessions, sessionsAfterStart, 'agent-tool should commit into state.sessions');
  assert.equal(store.getStreamingOverlay(s1.id, activeMsg.id), null, 'overlay should clear after commit');
  const storedAfterTool = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(storedAfterTool.content, 'First chunk. Second chunk.');
  assert.equal(storedAfterTool.reasoning, 'Thinking step 1. ');

  // More delta after tool, then done frame commits without duplicating characters
  emitFrame({ type: 'delta', text: ' Final words.' });
  await sleep(110);
  emitFrame({ type: 'done', tokensIn: 10, tokensOut: 20, durationMs: 500, usageSource: 'reported' });
  finishStream();
  await turn;

  const finalMsg = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(finalMsg.content, 'First chunk. Second chunk. Final words.');
  assert.equal(finalMsg.streaming, false);
  assert.equal(store.getStreamingOverlay(s1.id, activeMsg.id), null);
});

test('switching sessions, stopping, and errors commit buffered overlay text with zero lost characters', async () => {
  const store = await loadStore();
  const s1 = store.newSession();
  const s2 = store.newSession();
  store.selectSession(s1.id);

  // 1) Session switch mid-stream commits buffered text (even before 90 ms timer fires)
  let emitFrame;
  let finishStream;
  globalThis.__testStreamPost = async (_path, _body, onFrame, signal) => {
    emitFrame = onFrame;
    await new Promise((resolve, reject) => {
      finishStream = resolve;
      signal?.addEventListener('abort', () => {
        const e = new Error('Aborted');
        e.name = 'AbortError';
        reject(e);
      });
    });
  };

  const turn1 = store.sendMessage('Switch test');
  for (let i = 0; i < 40 && !emitFrame; i++) await sleep(5);
  emitFrame({ type: 'delta', text: 'Buffered before switch.' });
  // Switch immediately before 90 ms timer fires
  store.selectSession(s2.id);
  const afterSwitch = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(afterSwitch.content, 'Buffered before switch.');

  // More text then stopSession aborts and commits
  emitFrame({ type: 'delta', text: ' And before stop.' });
  store.stopSession(s1.id);
  await turn1;
  const afterStop = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
  assert.equal(afterStop.content, 'Buffered before switch. And before stop.');
  assert.equal(afterStop.streaming, false);

  // 2) Stream error commits buffered text
  emitFrame = null;
  globalThis.__testStreamPost = async (_path, _body, onFrame) => {
    onFrame({ type: 'delta', text: 'Partial before failure.' });
    throw new Error('Network dropped');
  };
  store.selectSession(s2.id);
  await store.sendMessage('Error test');
  const afterError = store.getState().sessions.find((s) => s.id === s2.id).messages.at(-1);
  assert.equal(afterError.content, 'Partial before failure.');
  assert.equal(afterError.streaming, false);
  assert.match(afterError.error, /Network dropped/);
});

test('exportConversation includes visible overlay and queued text mid-stream, and the stream continues intact', async () => {
  const store = await loadStore();
  const s1 = store.newSession();
  store.selectSession(s1.id);

  // Capture the Markdown Blob that exportConversation hands to the download link.
  const blobs = [];
  const clicks = [];
  const realCreate = URL.createObjectURL;
  const realRevoke = URL.revokeObjectURL;
  const prevCreateElement = document.createElement;
  const prevBody = document.body;
  URL.createObjectURL = (blob) => { blobs.push(blob); return `blob:test-${blobs.length}`; };
  URL.revokeObjectURL = () => {};
  document.createElement = (tag) => ({ tag, href: '', download: '', click() { clicks.push({ href: this.href, download: this.download }); }, remove() {} });
  document.body = { append() {} };
  const exportText = async () => {
    const before = blobs.length;
    store.exportConversation();
    assert.equal(blobs.length, before + 1, 'exportConversation should create one Blob');
    const blob = blobs.at(-1);
    assert.equal(blob.type, 'text/markdown');
    return blob.text();
  };

  try {
    let emitFrame;
    let finishStream;
    globalThis.__testStreamPost = async (_path, _body, onFrame) => {
      emitFrame = onFrame;
      await new Promise((resolve) => { finishStream = resolve; });
    };

    const turn = store.sendMessage('Export me');
    for (let i = 0; i < 40 && !emitFrame; i++) await sleep(5);
    assert.ok(emitFrame, 'streamPost should start');
    emitFrame({ type: 'start', model: 'qwen-test', contextMax: 32768 });
    const assistantId = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1).id;

    // Visible text sits only in the overlay (flushed after 90 ms), the next chunk is still queued.
    emitFrame({ type: 'delta', text: 'Visible overlay text.' });
    await sleep(110);
    assert.equal(store.getStreamingOverlay(s1.id, assistantId)?.content, 'Visible overlay text.');
    assert.equal(store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1).content, '');
    emitFrame({ type: 'delta', text: ' Queued chunk.' });

    const mid = await exportText();
    assert.match(mid, /## user\n\nExport me/);
    assert.match(mid, /## assistant\n\nVisible overlay text\. Queued chunk\.$/, 'mid-stream export must hold the visible and queued reply text');
    assert.equal(clicks.length, 1);
    assert.match(clicks[0].download, /\.md$/);
    const committed = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
    assert.equal(committed.content, 'Visible overlay text. Queued chunk.');
    assert.equal(committed.streaming, true, 'export must not end the turn');
    assert.equal(store.getStreamingOverlay(s1.id, assistantId), null);

    // The stream continues from the committed text without losing or repeating characters.
    emitFrame({ type: 'delta', text: ' After export.' });
    await sleep(110);
    assert.equal(store.getStreamingOverlay(s1.id, assistantId)?.content, 'Visible overlay text. Queued chunk. After export.');
    emitFrame({ type: 'delta', text: ' Tail.' });
    const mid2 = await exportText();
    assert.match(mid2, /## assistant\n\nVisible overlay text\. Queued chunk\. After export\. Tail\.$/);

    emitFrame({ type: 'delta', text: ' End.' });
    emitFrame({ type: 'done', tokensIn: 10, tokensOut: 20, durationMs: 500, usageSource: 'reported' });
    finishStream();
    await turn;

    const finalMsg = store.getState().sessions.find((s) => s.id === s1.id).messages.at(-1);
    assert.equal(finalMsg.content, 'Visible overlay text. Queued chunk. After export. Tail. End.');
    assert.equal(finalMsg.streaming, false);

    const done = await exportText();
    assert.match(done, /## assistant\n\nVisible overlay text\. Queued chunk\. After export\. Tail\. End\.$/);
    assert.equal(done.split('Visible overlay text.').length, 2, 'completed export holds the reply once');
  } finally {
    URL.createObjectURL = realCreate;
    URL.revokeObjectURL = realRevoke;
    document.createElement = prevCreateElement;
    document.body = prevBody;
  }
});

test('chatMetrics memoizes stable inputs and reflects live overlay token counts', async () => {
  const { chatMetrics } = await loadChatMetrics();
  const session = {
    id: 's-metrics',
    title: 'Metrics test',
    createdAt: '2026-01-01T00:00:00.000Z',
    updatedAt: '2026-01-01T00:00:00.000Z',
    tokensIn: 100,
    tokensOut: 50,
    statsAvailable: true,
    messages: [
      { id: 'u1', role: 'user', content: 'Hi', at: '2026-01-01T00:00:00.000Z' },
      { id: 'a1', role: 'assistant', content: '', at: '2026-01-01T00:00:01.000Z', streaming: true },
    ],
  };

  const overlay1 = { messageId: 'a1', tokens: 42, inputTokens: 18, usageSource: 'estimated' };
  const m1 = chatMetrics(session, null, 32768, 1_700_000_000_000, overlay1);
  const m2 = chatMetrics(session, null, 32768, 1_700_000_000_000, overlay1);
  assert.strictEqual(m1, m2, 'identical inputs should return memoized result');
  assert.equal(m1.total, 100 + 50 + 42 + 18);
  assert.equal(m1.estimated, true);

  const overlay2 = { messageId: 'a1', tokens: 90, inputTokens: 18, usageSource: 'estimated' };
  const m3 = chatMetrics(session, null, 32768, 1_700_000_001_000, overlay2);
  assert.notStrictEqual(m3, m1);
  assert.equal(m3.total, 100 + 50 + 90 + 18);
});

test('UI wiring guards: focused useLiveMessage, IntersectionObserver, rAF ResizeObserver, memoized Sidebar', () => {
  const chat = readFileSync(fileURLToPath(new URL('../src/screens/Chat.tsx', import.meta.url)), 'utf8');
  const sidebar = readFileSync(fileURLToPath(new URL('../src/app/Sidebar.tsx', import.meta.url)), 'utf8');
  const telemetry = readFileSync(fileURLToPath(new URL('../src/components/TelemetryPopover.tsx', import.meta.url)), 'utf8');

  assert.match(chat, /useLiveMessage\(rawMessage\.streaming \? activeSession : null, rawMessage\.streaming \? rawMessage\.id : null\)/);
  assert.doesNotMatch(chat, /promptOffset\(/, 'synchronous promptOffset() calls should be removed');
  assert.match(chat, /new IntersectionObserver\(/);
  assert.match(chat, /requestAnimationFrame\(syncScroll\)/);

  assert.match(sidebar, /useStreamingOverlayVersion\(Boolean\(q\)\)/);
  assert.match(sidebar, /getSessionOverlayText\(s\.id\)/);
  assert.match(sidebar, /const matching = useMemo\(/);
  assert.match(sidebar, /const allMatching = useMemo\(\(\) => \(recentOpen \?/);

  assert.match(telemetry, /getSessionStreamingOverlay\(session\.id\)/);
});

test('scheduled streaming checkpoints save the visible overlay reply with no structural frame, and leave state.sessions alone', async (t) => {
  const { mkdtempSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { installFakeHostFetch } = await import('./helpers/fake-host-chats.mjs');
  const { createChatStore } = await import('../server/chat-store.mjs');

  const dir = mkdtempSync(join(tmpdir(), 'strata-overlay-checkpoint-'));
  const chatStore = createChatStore({ dir });
  const fake = installFakeHostFetch(chatStore);
  const prevStorage = globalThis.localStorage;
  const kept = new Map([['strata.chats.host.v1', '1']]);
  globalThis.localStorage = {
    getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => { kept.set(k, String(v)); }, removeItem: (k) => { kept.delete(k); },
    key: (i) => [...kept.keys()][i] ?? null, get length() { return kept.size; },
  };
  // Fake setTimeout only: the host's file writes are real I/O, so wait for them with setImmediate turns.
  const turnOver = () => new Promise((r) => setImmediate(r));
  const until = async (cond, what) => {
    for (let i = 0; i < 5000 && !cond(); i++) await turnOver();
    assert.ok(cond(), `timed out waiting for ${what}`);
  };
  const checkpoints = () => fake.calls.filter((c) => c.method === 'PUT' && c.headers['x-strata-save-mode'] === 'checkpoint');
  const onDisk = async (id) => JSON.parse(await chatStore.read(id)).session.messages.at(-1);

  // The host has no turns to take over (loadChatsFromHost resumes them).
  globalThis.__testApiGet = async () => ({ turns: [], woken: [] });
  let finishStream = () => {};
  let turn = Promise.resolve();
  try {
    const store = await loadStore();
    await store.loadChatsFromHost();
    await sleep(50);
    const s = store.newSession();
    await store.flushSessions();

    t.mock.timers.enable({ apis: ['setTimeout'] });
    let emitFrame;
    globalThis.__testStreamPost = async (_path, _body, onFrame) => {
      emitFrame = onFrame;
      await new Promise((resolve) => { finishStream = resolve; });
    };
    turn = store.sendMessage('checkpoint');
    await until(() => emitFrame, 'the stream to start');
    emitFrame({ type: 'start', model: 'qwen-test' });
    const sessionsAfterStart = store.getState().sessions;
    const assistantId = sessionsAfterStart.find((x) => x.id === s.id).messages.at(-1).id;

    // One delta, then nothing: no structural frame commits the overlay.
    emitFrame({ type: 'delta', text: 'visible before checkpoint' });
    t.mock.timers.tick(100);
    assert.equal(store.getStreamingOverlay(s.id, assistantId)?.content, 'visible before checkpoint');
    const before = checkpoints().length;
    t.mock.timers.tick(16_000);
    await until(() => checkpoints().length > before, 'the first checkpoint');
    for (let i = 0; i < 200; i++) await turnOver();
    assert.equal((await onDisk(s.id)).content, 'visible before checkpoint', 'the checkpoint holds the visible reply, not an empty message');
    assert.strictEqual(store.getState().sessions, sessionsAfterStart, 'a checkpoint must not replace state.sessions');
    assert.equal(store.getStreamingOverlay(s.id, assistantId)?.content, 'visible before checkpoint', 'the overlay stays live');
    assert.equal(store.getState().sessions.find((x) => x.id === s.id).messages.at(-1).content, '');

    // More text later: the next checkpoint is armed by the overlay and writes the newest text once, not stale and not doubled.
    emitFrame({ type: 'delta', text: ' and after.' });
    t.mock.timers.tick(100);
    const second = checkpoints().length;
    t.mock.timers.tick(31_000);
    await until(() => checkpoints().length > second, 'the second checkpoint');
    for (let i = 0; i < 200; i++) await turnOver();
    assert.equal((await onDisk(s.id)).content, 'visible before checkpoint and after.');
    assert.strictEqual(store.getState().sessions, sessionsAfterStart);

    // Nothing new: no further writes.
    const idle = fake.calls.filter((c) => c.method === 'PUT').length;
    t.mock.timers.tick(60_000);
    for (let i = 0; i < 200; i++) await turnOver();
    assert.equal(fake.calls.filter((c) => c.method === 'PUT').length, idle, 'an unchanged overlay schedules no more saves');

    emitFrame({ type: 'delta', text: ' End.' });
    emitFrame({ type: 'done', tokensIn: 3, tokensOut: 6, durationMs: 50, usageSource: 'reported' });
    finishStream();
    await turn;
    await store.flushSessions();
    const final = await onDisk(s.id);
    assert.equal(final.content, 'visible before checkpoint and after. End.');
    assert.equal(final.streaming, false);
    assert.equal(store.getState().sessions.find((x) => x.id === s.id).messages.at(-1).content, 'visible before checkpoint and after. End.');
  } finally {
    t.mock.timers.reset();
    finishStream();
    await turn.catch(() => {});
    fake.restore();
    globalThis.localStorage = prevStorage;
    globalThis.__testApiGet = null;
    rmSync(dir, { recursive: true, force: true });
  }
});
