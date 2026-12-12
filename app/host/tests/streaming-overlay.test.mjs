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

let freshStores = 0;
/** `fresh`: a module of its own (its own chat list and save timer), for tests that start from a host of their own. */
async function loadStore({ fresh = false } = {}) {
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
  const text = result.outputFiles[0].text + (fresh ? `\n// fresh store ${++freshStores}\n` : '');
  return import(`data:text/javascript;base64,${Buffer.from(text).toString('base64')}`);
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
  const { createChatStore, realIo } = await import('../server/chat-store.mjs');

  const dir = mkdtempSync(join(tmpdir(), 'strata-overlay-checkpoint-'));
  // A slow disk (each file takes 15 ms to land, on the real clock): the test waits for the host's writes, not for a number of turns.
  const realSetTimeout = globalThis.setTimeout;
  const chatStore = createChatStore({ dir, io: { ...realIo, rename: async (...args) => { await new Promise((r) => realSetTimeout(r, 15)); return realIo.rename(...args); } } });
  const fake = installFakeHostFetch(chatStore);
  const prevStorage = globalThis.localStorage;
  const kept = new Map([['strata.chats.host.v1', '1']]);
  globalThis.localStorage = {
    getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => { kept.set(k, String(v)); }, removeItem: (k) => { kept.delete(k); },
    key: (i) => [...kept.keys()][i] ?? null, get length() { return kept.size; },
  };
  // Fake setTimeout only: the host's file writes are real I/O, so wait for them with setImmediate turns.
  const turnOver = () => new Promise((r) => setImmediate(r));
  // Every save the page has started is on disk, and the page has taken the host's answers.
  const settle = async () => { await turnOver(); await chatStore.idle(); await turnOver(); };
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
    await settle();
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
    await settle();
    assert.equal((await onDisk(s.id)).content, 'visible before checkpoint and after.');
    assert.strictEqual(store.getState().sessions, sessionsAfterStart);

    // Nothing new: no further writes.
    const idle = fake.calls.filter((c) => c.method === 'PUT').length;
    t.mock.timers.tick(60_000);
    await settle();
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

/**
 * A page of its own on a host of its own (a real chat store on a slow disk), with only setTimeout faked. `other` is a second window:
 * it writes the host directly and tells this page, as the host's chat event does.
 */
async function streamingPage(t, { failSaveOnce = null } = {}) {
  const { mkdtempSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const { installFakeHostFetch } = await import('./helpers/fake-host-chats.mjs');
  const { createChatStore, realIo, ChatStoreError } = await import('../server/chat-store.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'strata-overlay-remote-'));
  const realSetTimeout = globalThis.setTimeout;
  const chatStore = createChatStore({ dir, io: { ...realIo, rename: async (...args) => { await new Promise((r) => realSetTimeout(r, 15)); return realIo.rename(...args); } } });
  const failing = { id: null };
  // A page's write or removal that the test holds: it reaches the chat store only when the test opens the gate.
  const gates = new Map();
  const gateOf = (kind, id) => { const g = gates.get(`${kind}:${id}`); if (g) gates.delete(`${kind}:${id}`); return g?.p; };
  const hold = (kind, id) => { let open; const p = new Promise((r) => { open = r; }); gates.set(`${kind}:${id}`, { p }); return { open: () => open() }; };
  const hostSide = Object.create(chatStore);
  hostSide.save = async (id, text, opts) => {
    if (failing.id === id) { failing.id = null; throw new ChatStoreError('The disk is full.', 507, 'disk-full'); }
    const gate = gateOf('save', id);
    if (gate) await gate;
    return chatStore.save(id, text, opts);
  };
  hostSide.remove = async (id) => {
    const gate = gateOf('remove', id);
    if (gate) await gate;
    return chatStore.remove(id);
  };
  const fake = installFakeHostFetch(hostSide);
  const prevStorage = globalThis.localStorage;
  const kept = new Map([['strata.chats.host.v1', '1']]);
  globalThis.localStorage = {
    getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => { kept.set(k, String(v)); }, removeItem: (k) => { kept.delete(k); },
    key: (i) => [...kept.keys()][i] ?? null, get length() { return kept.size; },
  };
  globalThis.__testApiGet = async () => ({ turns: [], woken: [] });
  const turnOver = () => new Promise((r) => setImmediate(r));
  const settle = async () => { await turnOver(); await chatStore.idle(); await turnOver(); };
  const until = async (cond, what) => {
    for (let i = 0; i < 5000 && !cond(); i++) await turnOver();
    assert.ok(cond(), `timed out waiting for ${what}`);
  };
  const store = await loadStore({ fresh: true });
  await store.loadChatsFromHost();
  await sleep(50);
  const b = store.newSession();   // a chat this page has, that another window will change or remove
  await store.flushSessions();
  const a = store.newSession();   // the chat that streams
  await store.flushSessions();
  await settle();

  t.mock.timers.enable({ apis: ['setTimeout'] });
  let emitFrame, finishStream = () => {};
  globalThis.__testStreamPost = async (_path, _body, onFrame) => {
    emitFrame = onFrame;
    await new Promise((resolve) => { finishStream = resolve; });
  };
  const turn = store.sendMessage('remote while streaming');
  await until(() => emitFrame, 'the stream to start');
  emitFrame({ type: 'start', model: 'qwen-test' });
  const assistantId = store.getState().sessions.find((x) => x.id === a.id).messages.at(-1).id;
  if (failSaveOnce === 'a') failing.id = a.id;

  const readHost = async (id) => { const text = await chatStore.read(id); return text === null ? null : JSON.parse(text).session; };
  const other = {
    async save(session) {
      const prev = await chatStore.read(session.id);
      const { rev } = await chatStore.save(session.id, JSON.stringify(session), { baseRev: prev ? JSON.parse(prev).rev : null });
      await store.applyChatChange(session.id, rev, false);
    },
    async remove(id) { await chatStore.remove(id); await store.applyChatChange(id, null, true); },
  };
  return {
    store, chatStore, fake, a, b, assistantId, other, readHost, settle, until, dir,
    holdSave: (id) => hold('save', id), holdRemove: (id) => hold('remove', id),
    /** Like until, for a write that starts only after another one lands on the slow disk: waits for the disk between looks. */
    async untilWritten(cond, what) {
      for (let i = 0; i < 200 && !cond(); i++) await settle();
      assert.ok(cond(), `timed out waiting for ${what}`);
    },
    emit: (frame) => emitFrame(frame),
    checkpoints: () => fake.calls.filter((c) => c.method === 'PUT' && c.headers['x-strata-save-mode'] === 'checkpoint'),
    writesOf: (id) => fake.calls.filter((c) => (c.method === 'PUT' || c.method === 'DELETE') && c.path === `/api/chats/${id}`),
    async finish() {
      emitFrame({ type: 'done', tokensIn: 3, tokensOut: 6, durationMs: 50, usageSource: 'reported' });
      finishStream();
      await turn;
      await store.flushSessions();
      await settle();
    },
    cleanup: async () => {
      t.mock.timers.reset();
      finishStream();
      await turn.catch(() => {});
      await chatStore.idle();
      fake.restore();
      globalThis.localStorage = prevStorage;
      globalThis.__testApiGet = null;
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test('a chat made in another window while a reply streams survives the streaming checkpoint (another delta after it)', async (t) => {
  const p = await streamingPage(t);
  try {
    p.emit({ type: 'delta', text: 'visible before' });
    t.mock.timers.tick(100);
    t.mock.timers.tick(5_000);
    const made = { id: 's_other_window', title: 'new in a different window', createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), workspace: '', tokensIn: 0, tokensOut: 0, messages: [{ id: 'm_keep', role: 'user', content: 'keep me', at: new Date().toISOString() }] };
    await p.other.save(made);
    assert.ok(p.store.getState().sessions.some((x) => x.id === made.id), 'the page shows the new chat');
    p.emit({ type: 'delta', text: ' and after it.' });
    t.mock.timers.tick(100);
    const before = p.checkpoints().length;
    t.mock.timers.tick(11_000);
    await p.until(() => p.checkpoints().length > before, 'the checkpoint');
    await p.settle();
    assert.deepEqual(p.writesOf(made.id), [], 'the checkpoint neither removes nor rewrites the other window\'s chat');
    assert.equal((await p.readHost(made.id))?.title, made.title);
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'visible before and after it.', 'the checkpoint still holds the visible reply');
    await p.finish();
    assert.equal((await p.readHost(made.id))?.messages.length, 1, 'and the turn end keeps it too');
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'visible before and after it.');
  } finally { await p.cleanup(); }
});

test('a chat changed in another window while a reply streams is not overwritten by the checkpoint (no delta after it), and the checkpoint is not re-armed', async (t) => {
  const p = await streamingPage(t);
  try {
    p.emit({ type: 'delta', text: 'streaming' });
    t.mock.timers.tick(100);   // the overlay flush arms the checkpoint (due 15 s after it)
    t.mock.timers.tick(10_000);
    const writesB = p.writesOf(p.b.id).length;
    const changed = { ...(await p.readHost(p.b.id)), title: 'renamed in a different window', messages: [{ id: 'm_there', role: 'user', content: 'written there', at: new Date().toISOString() }] };
    await p.other.save(changed);
    assert.equal(p.store.getState().sessions.find((x) => x.id === p.b.id).title, changed.title, 'the page took the change');
    const before = p.checkpoints().length;
    t.mock.timers.tick(4_000);
    await p.settle();
    assert.equal(p.checkpoints().length, before, 'nothing is written before the checkpoint is due');
    t.mock.timers.tick(1_000);
    await p.until(() => p.checkpoints().length > before, 'the checkpoint at its first deadline');
    await p.settle();
    assert.deepEqual(p.writesOf(p.b.id).slice(writesB), [], 'the checkpoint does not write the older copy of the changed chat');
    const onHost = await p.readHost(p.b.id);
    assert.equal(onHost.title, changed.title);
    assert.deepEqual(onHost.messages.map((m) => m.content), ['written there']);
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'streaming');
    await p.finish();
    assert.equal((await p.readHost(p.b.id)).title, changed.title, 'nor does the turn end');
  } finally { await p.cleanup(); }
});

test('a chat removed in another window while a reply streams is not written back by the checkpoint', async (t) => {
  const p = await streamingPage(t);
  try {
    p.emit({ type: 'delta', text: 'streaming' });
    t.mock.timers.tick(100);
    const writesB = p.writesOf(p.b.id).length;
    await p.other.remove(p.b.id);
    assert.equal(p.store.getState().sessions.some((x) => x.id === p.b.id), false);
    const before = p.checkpoints().length;
    t.mock.timers.tick(16_000);
    await p.until(() => p.checkpoints().length > before, 'the checkpoint');
    await p.settle();
    assert.equal(await p.readHost(p.b.id), null, 'the removed chat stays removed');
    assert.deepEqual(p.writesOf(p.b.id).slice(writesB).filter((c) => c.method === 'PUT'), [], 'no write of the removed chat');
    await p.finish();
    assert.equal(await p.readHost(p.b.id), null);
  } finally { await p.cleanup(); }
});

test('a checkpoint that failed and is tried again does not undo what another window did meanwhile, and the streaming chat still saves', async (t) => {
  const p = await streamingPage(t, { failSaveOnce: 'a' });
  try {
    p.emit({ type: 'delta', text: 'streaming' });
    t.mock.timers.tick(100);
    const before = p.checkpoints().length;
    t.mock.timers.tick(16_000);
    await p.until(() => p.checkpoints().length > before, 'the failed checkpoint');
    await p.settle();
    assert.notEqual((await p.readHost(p.a.id)).messages.at(-1)?.content, 'streaming', 'the first checkpoint was refused');
    // Before the retry (8 s later): another window makes a chat and changes b.
    const made = { id: 's_made_there', title: 'made there', createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), workspace: '', tokensIn: 0, tokensOut: 0, messages: [] };
    await p.other.save(made);
    const changed = { ...(await p.readHost(p.b.id)), title: 'renamed there' };
    await p.other.save(changed);
    const writesB = p.writesOf(p.b.id).length;
    const retries = p.writesOf(p.a.id).length;
    t.mock.timers.tick(8_000);
    await p.until(() => p.writesOf(p.a.id).length > retries, 'the retry');
    await p.settle();
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'streaming', 'the retry saves the streaming chat');
    assert.deepEqual(p.writesOf(made.id), [], 'the retry neither removes nor rewrites the new chat');
    assert.equal(p.writesOf(p.b.id).length, writesB, 'the retry does not write the older copy of b');
    assert.equal((await p.readHost(p.b.id)).title, 'renamed there');
    await p.finish();
    assert.ok(await p.readHost(made.id));
    assert.equal((await p.readHost(p.b.id)).title, 'renamed there');
  } finally { await p.cleanup(); }
});

test('a reply that streams on after a save that was running when its checkpoint was armed still reaches the host', async (t) => {
  const p = await streamingPage(t);
  try {
    // Nothing of the turn's start is still being written.
    await p.store.flushSessions();
    await p.settle();
    // A rename of b is being written (held at the host) when a streams.
    const gateB = p.holdSave(p.b.id);
    const putsB = p.writesOf(p.b.id).length;
    p.store.renameSession(p.b.id, 'renamed here');
    await p.until(() => p.writesOf(p.b.id).length > putsB, 'the rename on its way');
    p.emit({ type: 'delta', text: 'early' });
    t.mock.timers.tick(100);   // the overlay arms a checkpoint while that save runs
    const before = p.checkpoints().length;
    gateB.open();
    // The running save writes the waiting list as soon as the rename lands.
    await p.untilWritten(() => p.checkpoints().length > before, 'the checkpoint after the rename');
    await p.settle();
    assert.equal((await p.readHost(p.b.id)).title, 'renamed here');
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'early');
    // More text after that save drained: it needs a checkpoint of its own.
    p.emit({ type: 'delta', text: ' late' });
    t.mock.timers.tick(100);
    const drained = p.checkpoints().length;
    t.mock.timers.tick(61_000);
    await p.until(() => p.checkpoints().length > drained, 'a checkpoint of the later text');
    await p.settle();
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'early late', 'the host holds the reply the person sees, not only its start');
    await p.finish();
    assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'early late');
  } finally { await p.cleanup(); }
});

test('a chat removed here while another window saves a newer copy of it: the newer copy the page shows is written back, durably, once', async (t) => {
  const p = await streamingPage(t);
  try {
    await p.store.flushSessions();
    await p.settle();
    const gate = p.holdRemove(p.b.id);
    const writesB = p.writesOf(p.b.id).length;
    p.store.deleteSession(p.b.id);
    await p.until(() => p.writesOf(p.b.id).length > writesB, 'the removal on its way');
    assert.equal(p.store.getState().sessions.some((x) => x.id === p.b.id), false);
    // Another window saves a newer b before the removal lands: the page takes it back and shows it.
    const changed = { ...(await p.readHost(p.b.id)), title: 'kept in a different window', messages: [{ id: 'm_there', role: 'user', content: 'written there', at: new Date().toISOString() }] };
    await p.other.save(changed);
    assert.equal(p.store.getState().sessions.find((x) => x.id === p.b.id)?.title, changed.title, 'the page shows the newer copy');
    const mark = p.writesOf(p.b.id).length;
    gate.open();
    await p.untilWritten(() => p.writesOf(p.b.id).length > mark, 'the newer copy written back');
    await p.settle();
    const onHost = await p.readHost(p.b.id);
    assert.equal(onHost?.title, changed.title, 'the host has what the page shows');
    assert.deepEqual(onHost.messages.map((m) => m.content), ['written there']);
    const back = p.writesOf(p.b.id).slice(mark);
    assert.deepEqual(back.map((c) => c.method), ['PUT'], 'written back once');
    assert.equal(back[0].headers['x-strata-save-mode'], undefined, 'durably, not as a checkpoint');
    assert.equal(back[0].headers['x-strata-base-rev'], undefined, 'as a chat the host does not have (no stale revision)');
    // No loop: nothing more for b, now or later.
    p.emit({ type: 'delta', text: 'streaming' });
    t.mock.timers.tick(100);
    t.mock.timers.tick(61_000);
    await p.settle();
    await p.finish();
    assert.equal(p.writesOf(p.b.id).length, mark + 1);
    assert.equal((await p.readHost(p.b.id))?.title, changed.title);
    assert.equal(p.store.getState().sessions.find((x) => x.id === p.b.id)?.title, changed.title);
  } finally { await p.cleanup(); }
});

for (const variant of ['opened', 'changed there again']) {
  test(`a chat removed here, saved newer in another window and brought back as a stub by a reconnect, then ${variant}: a streaming checkpoint that waited writes it back whole`, async (t) => {
    const p = await streamingPage(t);
    try {
      await p.store.flushSessions();
      await p.settle();
      const gate = p.holdRemove(p.b.id);
      const writesB = p.writesOf(p.b.id).length;
      p.store.deleteSession(p.b.id);
      await p.until(() => p.writesOf(p.b.id).length > writesB, 'the removal on its way');
      // Another window saves a newer b before the removal lands; this page hears of it only at the reconnect: a stub.
      const prev = JSON.parse(await p.chatStore.read(p.b.id));
      const newer = { ...prev.session, title: 'kept in a different window', messages: [{ id: 'm_there', role: 'user', content: 'written there', at: new Date().toISOString() }] };
      let { rev } = await p.chatStore.save(p.b.id, JSON.stringify(newer), { baseRev: prev.rev });
      await p.store.loadChatsFromHost();
      assert.equal(p.store.isSessionHydrated(p.b.id), false, 'the reconnect brings it back as a stub');
      // The streaming reply arms a checkpoint: its list holds the empty stub of b.
      p.emit({ type: 'delta', text: 'streaming' });
      t.mock.timers.tick(100);
      let shown = newer;
      if (variant === 'opened') {
        assert.ok(await p.store.ensureSessionHydrated(p.b.id), 'the person opens it');
      } else {
        shown = { ...newer, title: 'changed there again', messages: [...newer.messages, { id: 'm_there2', role: 'assistant', content: 'and again', at: new Date().toISOString() }] };
        ({ rev } = await p.chatStore.save(p.b.id, JSON.stringify(shown), { baseRev: rev }));
        await p.store.applyChatChange(p.b.id, rev, false);
        assert.equal(p.store.isSessionHydrated(p.b.id), true, 'the change loads it');
      }
      const mark = p.writesOf(p.b.id).length;
      gate.open();
      await p.untilWritten(() => p.writesOf(p.b.id).slice(mark).some((c) => c.method === 'PUT'), 'b written back');
      await p.settle();
      const back = p.writesOf(p.b.id).slice(mark);
      assert.deepEqual(back.map((c) => c.method), ['PUT'], 'written back once');
      assert.equal(back[0].headers['x-strata-save-mode'], undefined, 'durably, not as a checkpoint');
      const onHost = await p.readHost(p.b.id);
      assert.equal(onHost?.title, shown.title, 'the host has the chat the page shows');
      assert.deepEqual(onHost.messages.map((m) => m.content), shown.messages.map((m) => m.content), 'with its whole history');
      assert.equal((await p.readHost(p.a.id)).messages.at(-1).content, 'streaming', 'the checkpoint holds the visible reply');
      await p.finish();
      assert.equal(p.writesOf(p.b.id).length, mark + 1, 'nothing more is written for b');
      const inPage = p.store.getState().sessions.filter((x) => x.id === p.b.id);
      assert.equal(inPage.length, 1, 'the page shows b once');
      assert.deepEqual(inPage[0].messages.map((m) => m.content), shown.messages.map((m) => m.content));
      // A host started again from its files has b once, whole.
      await p.chatStore.idle();
      const { createChatStore } = await import('../server/chat-store.mjs');
      const reopened = createChatStore({ dir: p.dir });
      const ids = reopened.list().chats.map((c) => c.id);
      assert.equal(ids.filter((id) => id === p.b.id).length, 1, 'listed once after a restart');
      assert.equal(new Set(ids).size, ids.length, 'no chat listed twice');
      assert.deepEqual(JSON.parse(await reopened.read(p.b.id)).session.messages.map((m) => m.content), shown.messages.map((m) => m.content));
      await reopened.idle();
    } finally { await p.cleanup(); }
  });
}
