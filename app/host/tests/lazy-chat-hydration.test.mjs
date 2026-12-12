/**
 * Enriched index.json metadata + lazy active chat hydration regression tests:
 * - Enriched sidebar metadata in index.json and one-time backfill for legacy index.json files
 * - Host-side search (chatStore.search + GET /api/chats/search?q=...) with AbortSignal cancellation
 * - Stub-aware createSessionWriter: never serializes, never PUTs, never auto-DELETEs stubs
 * - Startup issues <= 2 HTTP chat requests (GET /api/chats + at most 1 GET /api/chats/:id)
 * - Mutating (rename/pin/move/archive/delete) or selecting an unhydrated chat hydrates cleanly and never writes messages:[]
 * - syncChatsFromHost refreshes stubs without N+1 GETs and only fetches already-hydrated chats whose rev increased
 * - bootstrap() overlaps GET /api/chats with core shell fetches
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, readFileSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatStore, realIo, validChatId } from '../server/chat-store.mjs';
import { installFakeHostFetch, storeTransport } from './helpers/fake-host-chats.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

// Each bundle gets its own module: the same text imported twice is one module in Node, whose chats would carry over between tests.
let bundles = 0;
async function bundle(entry, plugins = []) {
  const result = await build({
    entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins,
  });
  return import(`data:text/javascript;base64,${Buffer.from(`${result.outputFiles[0].text}\n// bundle ${++bundles}\n`).toString('base64')}`);
}

const persist = await bundle('../src/lib/session-persist.ts');
const sync = await bundle('../src/lib/chat-sync.ts');
const titleMod = await bundle('../src/lib/session-title.ts');
const recentMod = await bundle('../src/lib/recent-chats.ts');
const { createSessionWriter, TransportError, HOST_FLAG_KEY } = persist;
const { hydrateChats } = sync;

const makeChat = (id, idx, extra = {}) => ({
  id,
  title: `Chat ${id}`,
  defaultTitle: false,
  createdAt: `2026-11-${String(1 + (idx % 28)).padStart(2, '0')}T10:${String(idx % 60).padStart(2, '0')}:00.000Z`,
  updatedAt: `2026-11-${String(1 + (idx % 28)).padStart(2, '0')}T11:${String(idx % 60).padStart(2, '0')}:00.000Z`,
  workspace: '/ws/main',
  tokensIn: 100,
  tokensOut: 200,
  messages: [
    { id: `${id}-m0`, role: 'user', content: `Prompt for ${id} with secret-token-${id}`, at: '2026-11-01T10:00:00.000Z' },
    { id: `${id}-m1`, role: 'assistant', content: `Reply for ${id}: ${'z'.repeat(200)}`, at: '2026-11-01T10:01:00.000Z' },
  ],
  ...extra,
});

function fakeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    map,
    get length() { return map.size; },
    key: (i) => [...map.keys()][i] ?? null,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    removeItem: (k) => { map.delete(k); },
    setItem: (k, v) => { map.set(k, String(v)); },
  };
}

function setupBrowserGlobals(storageMap = new Map([[HOST_FLAG_KEY, '1']])) {
  globalThis.window ??= globalThis;
  globalThis.location ??= { hash: '' };
  globalThis.document ??= {
    addEventListener() {},
    querySelector: () => null,
    hasFocus: () => true,
    visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
  };
  globalThis.localStorage = {
    get length() { return storageMap.size; },
    key: (i) => [...storageMap.keys()][i] ?? null,
    getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
    setItem: (k, v) => { storageMap.set(k, String(v)); },
    removeItem: (k) => { storageMap.delete(k); },
  };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
}

test('index.json stores enriched sidebar metadata and backfills legacy index.json once on loadSync', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-enriched-idx-'));
  try {
    assert.equal(validChatId('search'), false, 'search is a reserved chat id');
    const store = createChatStore({ dir });
    const c1 = makeChat('s_one', 1, {
      pinned: true,
      archived: true,
      archivedAt: '2026-11-10T00:00:00.000Z',
      lastReadAt: '2026-11-05T00:00:00.000Z',
      loop: { prompt: 'watch', everyMs: 60000, startedAt: 1, state: 'running', answers: 1 },
      timeSkips: [{ id: 'ts1', startedAt: 1 }],
    });
    await store.save(c1.id, JSON.stringify(c1));
    const entry = store.list().chats[0];
    assert.equal(entry.workspace, '/ws/main');
    assert.equal(entry.pinned, true);
    assert.equal(entry.archived, true);
    assert.equal(entry.archivedAt, '2026-11-10T00:00:00.000Z');
    assert.equal(entry.lastReadAt, '2026-11-05T00:00:00.000Z');
    assert.equal(entry.messageCount, 2);
    assert.equal(entry.lastMessagePreview, 'Prompt for s_one with secret-token-s_one');
    assert.equal(entry.hasRunningLoop, true);
    assert.equal(entry.hasActiveTimeSkip, true);

    // Simulate a legacy index.json (missing messageCount and workspace) with mtime newer than chat file.
    const indexPath = join(dir, 'chats', 'index.json');
    const chatPath = join(dir, 'chats', 's_one.json');
    const past = new Date(Date.now() - 60_000);
    utimesSync(chatPath, past, past);
    writeFileSync(indexPath, JSON.stringify({
      v: 1,
      savedAt: new Date().toISOString(),
      chats: [{ id: 's_one', rev: 1, createdAt: c1.createdAt, updatedAt: c1.updatedAt, bytes: statSync(chatPath).size, title: c1.title }],
    }));

    const reopened = createChatStore({ dir });
    const backfilled = reopened.list().chats[0];
    assert.equal(backfilled.messageCount, 2, 'legacy index backfilled messageCount');
    assert.equal(backfilled.workspace, '/ws/main', 'legacy index backfilled workspace');
    assert.equal(backfilled.pinned, true, 'legacy index backfilled pinned');
    assert.equal(backfilled.lastMessagePreview, 'Prompt for s_one with secret-token-s_one');
    await reopened.idle();

    // Persisted index.json now contains enriched metadata so next restart does not need to re-read files.
    const onDisk = JSON.parse(readFileSync(indexPath, 'utf8'));
    assert.equal(onDisk.chats[0].messageCount, 2);
    assert.equal(onDisk.chats[0].workspace, '/ws/main');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('chatStore.search matches titles and unhydrated message bodies and honors AbortSignal', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-search-'));
  try {
    const store = createChatStore({ dir });
    await store.save('s_alpha', JSON.stringify(makeChat('s_alpha', 1, {
      title: 'Alpha design',
      messages: [
        { id: 'm1', role: 'user', content: 'Discuss kubernetes helm charts', at: '2026-11-01T10:00:00.000Z' },
        { id: 'm2', role: 'assistant', content: 'Here is a unique-needle-phrase inside assistant text', at: '2026-11-01T10:01:00.000Z' },
      ],
    })));
    await store.save('s_beta', JSON.stringify(makeChat('s_beta', 2, {
      title: 'Beta notes',
      messages: [{ id: 'm3', role: 'user', content: 'Ordinary groceries list', at: '2026-11-02T10:00:00.000Z' }],
    })));

    const byMessage = await store.search('unique-needle-phrase');
    assert.deepEqual(byMessage.ids, ['s_alpha']);

    const byTitle = await store.search('beta notes');
    assert.deepEqual(byTitle.ids, ['s_beta']);

    const ac = new AbortController();
    ac.abort();
    const aborted = await store.search('unique-needle-phrase', { signal: ac.signal });
    assert.deepEqual(aborted.ids, []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('sessionWriter.registerStub never serializes, never PUTs, and never deletes stubs absent from a partial list', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-writer-stub-'));
  try {
    const store = createChatStore({ dir });
    const fullA = makeChat('s_a', 1);
    const fullB = makeChat('s_b', 2);
    await store.save('s_a', JSON.stringify(fullA));
    await store.save('s_b', JSON.stringify(fullB));

    const puts = [];
    const removes = [];
    const serialized = [];
    const base = storeTransport(store, TransportError);
    const transport = {
      ...base,
      put: (id, text, baseRev, opts) => { puts.push(id); return base.put(id, text, baseRev, opts); },
      remove: (id) => { removes.push(id); return base.remove(id); },
    };

    const writer = createSessionWriter({ transport, onSerialize: (s) => serialized.push(s.id) });
    writer.adopt(fullA, 1);
    writer.registerStub('s_b', 1);
    assert.equal(writer.isStub('s_b'), true);
    assert.equal(writer.isStub('s_a'), false);
    assert.equal(serialized.includes('s_b'), false, 'registerStub never serializes');

    const stubB = { id: 's_b', title: 'Chat s_b', createdAt: fullB.createdAt, updatedAt: fullB.updatedAt, workspace: '/ws/main', tokensIn: 0, tokensOut: 0, messages: [] };
    assert.equal(writer.dirty(stubB), false, 'a stub is never reported dirty');
    writer.schedule([fullA, stubB]);
    await writer.flush();
    assert.deepEqual(puts, [], 'flushing with an unhydrated stub issues zero PUTs');
    assert.deepEqual(removes, [], 'zero DELETEs');
    assert.equal(serialized.includes('s_b'), false, 'pass never serializes a stub');
    assert.deepEqual(writer.notOnHost(), [], 'notOnHost excludes stubs');

    // Partial list omitting s_b must NEVER delete s_b on the host.
    writer.schedule([fullA]);
    await writer.flush();
    assert.deepEqual(removes, [], 'partial list never deletes an unhydrated stub');
    assert.equal(JSON.parse(await store.read('s_b')).session.messages.length, 2, 's_b on disk is untouched');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('startup issues <= 2 HTTP chat requests for 50 chats, renders sidebar metadata from stubs, and mutating/selecting hydrates cleanly without writing messages:[]', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lazy-store-'));
  const chatStore = createChatStore({ dir });
  for (let i = 0; i < 50; i++) {
    const id = `s_${String(i).padStart(3, '0')}`;
    await chatStore.save(id, JSON.stringify(makeChat(id, i, {
      pinned: i === 5,
      archived: i === 6,
      archivedAt: i === 6 ? new Date().toISOString() : undefined,
      lastReadAt: i === 7 ? '2026-11-01T00:00:00.000Z' : undefined,
    })));
  }
  const fake = installFakeHostFetch(chatStore);
  try {
    setupBrowserGlobals(new Map([[HOST_FLAG_KEY, '1']]));
    const mockClient = {
      name: 'mock-client',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
            export const api = {
              get: async (path) => path === '/api/chat/active' ? { turns: [], woken: [] } : ({}),
              post: async () => ({}), put: async () => ({}), patch: async () => ({}), del: async () => ({}), delete: async () => ({}),
            };
            export function onEvent() { return () => {}; }
            export async function streamPost() {}`,
        }));
      },
    };
    const store = await bundle('../src/lib/store.ts', [mockClient]);
    await store.loadChatsFromHost();

    const getCalls = fake.calls.filter(c => c.method === 'GET' && c.path.startsWith('/api/chats'));
    assert.ok(getCalls.length <= 2, `expected <= 2 startup GET /api/chats* calls, got ${getCalls.length}`);
    assert.equal(getCalls.filter(c => c.path === '/api/chats').length, 1, 'exactly 1 index list call');
    assert.equal(getCalls.filter(c => c.path.startsWith('/api/chats/')).length, 1, 'at most 1 active chat body fetch');
    assert.equal(fake.calls.filter(c => c.method === 'PUT').length, 0, 'zero PUTs on startup');

    const sessions = store.getState().sessions;
    assert.equal(sessions.length, 50);
    const hydratedCount = sessions.filter(s => store.isSessionHydrated(s.id)).length;
    assert.equal(hydratedCount, 1, 'only 1 chat is hydrated at startup');

    // Verify stub metadata matches sidebar helpers before hydration
    const stub5 = sessions.find(s => s.id === 's_005');
    assert.equal(store.isSessionHydrated('s_005'), false);
    assert.equal(stub5.pinned, true);
    assert.equal(stub5.workspace, '/ws/main');
    assert.equal(titleMod.sessionTitle(stub5), 'Chat s_005');
    assert.equal(recentMod.recentChatDescription(stub5), 'Prompt for s_005 with secret-token-s_005');
    assert.equal(store.isUnread(stub5, sessions[0].id), true);

    // Search finds an unhydrated chat by message content
    const found = await store.searchChats('secret-token-s_012');
    assert.deepEqual(found, ['s_012']);
    assert.equal(store.isSessionHydrated('s_012'), false, 'search does not hydrate the chat in browser memory');

    // Rename an unhydrated chat: hydrates first and preserves all messages on disk
    store.renameSession('s_010', 'Renamed s_010');
    await store.ensureSessionHydrated('s_010');
    await new Promise(r => setTimeout(r, 20));
    await store.flushSessions();
    const saved10 = JSON.parse(await chatStore.read('s_010')).session;
    assert.equal(saved10.title, 'Renamed s_010');
    assert.equal(saved10.messages.length, 2, 'rename never overwrites messages with []');

    // Pin an unhydrated chat: hydrates first and preserves all messages on disk
    store.togglePin('s_011');
    await store.ensureSessionHydrated('s_011');
    await new Promise(r => setTimeout(r, 20));
    await store.flushSessions();
    const saved11 = JSON.parse(await chatStore.read('s_011')).session;
    assert.equal(saved11.pinned, true);
    assert.equal(saved11.messages.length, 2, 'togglePin never overwrites messages with []');

    // Archive an unhydrated chat: hydrates first and preserves all messages on disk
    store.toggleArchive('s_012');
    await store.ensureSessionHydrated('s_012');
    await new Promise(r => setTimeout(r, 20));
    await store.flushSessions();
    const saved12 = JSON.parse(await chatStore.read('s_012')).session;
    assert.equal(saved12.archived, true);
    assert.equal(saved12.messages.length, 2, 'toggleArchive never overwrites messages with []');

    // Select an unhydrated chat: hydrates once, second select does not re-fetch
    const getsBeforeSelect = fake.calls.filter(c => c.method === 'GET' && c.path === '/api/chats/s_015').length;
    store.selectSession('s_015');
    await store.ensureSessionHydrated('s_015');
    store.selectSession('s_015');
    await store.ensureSessionHydrated('s_015');
    const getsAfterSelect = fake.calls.filter(c => c.method === 'GET' && c.path === '/api/chats/s_015').length;
    assert.equal(getsAfterSelect - getsBeforeSelect, 1, 'selectSession hydrates once and caches in memory');
    assert.equal(store.getState().sessions.find(s => s.id === 's_015').messages.length, 2);

    // Delete an unhydrated chat: removes from UI and host without ever PUTting a stub
    const putsBeforeDelete = fake.calls.filter(c => c.method === 'PUT' && c.path === '/api/chats/s_020').length;
    store.deleteSession('s_020');
    for (let i = 0; i < 50 && (await chatStore.read('s_020')) !== null; i++) await new Promise(r => setTimeout(r, 10));
    assert.equal(await chatStore.read('s_020'), null, 'deleted stub removed on host');
    assert.equal(fake.calls.filter(c => c.method === 'PUT' && c.path === '/api/chats/s_020').length, putsBeforeDelete, 'deleting a stub never PUTs it');

    // syncChatsFromHost (second call to loadChatsFromHost):
    // Nothing of this page is still waiting to be written (selecting s_015 marks it read, saved "soon"): such a save landing after the
    // host change below would make s_015 newer here than on the host, and the sync would rightly keep this page's copy.
    await store.flushSessions();
    // Update one hydrated chat (s_015) and one unhydrated stub (s_025) directly on host
    const updated15 = { ...makeChat('s_015', 15), title: 'Updated hydrated 15' };
    const updated25 = { ...makeChat('s_025', 25), title: 'Updated stub 25' };
    await chatStore.save('s_015', JSON.stringify(updated15));
    await chatStore.save('s_025', JSON.stringify(updated25));

    const callsBeforeSync = fake.calls.length;
    await store.loadChatsFromHost();
    const syncCalls = fake.calls.slice(callsBeforeSync);
    assert.equal(syncCalls.filter(c => c.method === 'GET' && c.path === '/api/chats').length, 1);
    assert.equal(syncCalls.filter(c => c.method === 'GET' && c.path === '/api/chats/s_015').length, 1, 'hydrated chat with increased rev is re-fetched');
    assert.equal(syncCalls.filter(c => c.method === 'GET' && c.path === '/api/chats/s_025').length, 0, 'unhydrated stub is refreshed from index without GET /:id');
    assert.equal(store.getState().sessions.find(s => s.id === 's_025').title, 'Updated stub 25');
    assert.equal(store.getState().sessions.find(s => s.id === 's_015').title, 'Updated hydrated 15');
  } finally {
    fake.restore();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('bootstrap() overlaps GET /api/chats with core shell fetches instead of waiting serially', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-parallel-boot-'));
  const chatStore = createChatStore({ dir });
  await chatStore.save('s_boot', JSON.stringify(makeChat('s_boot', 1)));
  setupBrowserGlobals(new Map([[HOST_FLAG_KEY, '1']]));

  const prevFetch = globalThis.fetch;
  let chatsStarted = false;
  let shellStartedBeforeChatsDone = false;
  let releaseChats;
  const chatsGate = new Promise(r => { releaseChats = r; });

  globalThis.fetch = async (url) => {
    const path = String(url).replace(/^https?:\/\/[^/]+/, '');
    if (path === '/api/chats') {
      chatsStarted = true;
      await chatsGate;
      return { ok: true, status: 200, json: async () => chatStore.list(), text: async () => JSON.stringify(chatStore.list()) };
    }
    if (path.startsWith('/api/chats/')) {
      const id = decodeURIComponent(path.slice('/api/chats/'.length));
      const text = await chatStore.read(id);
      return { ok: true, status: 200, json: async () => JSON.parse(text), text: async () => text };
    }
    throw new TypeError('unexpected fetch');
  };

  try {
    globalThis.__onApiGet = (path) => {
      if (path === '/api/setup' && chatsStarted) {
        shellStartedBeforeChatsDone = true;
        releaseChats();
      }
    };
    const mockClient = {
      name: 'mock-client',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
            const answers = {
              '/api/setup': { complete: true, dismissed: false, app: { version: '0.2.28', modelsDir: '', dataDir: '' } },
              '/api/models': { mode: 'real', variants: [] },
              '/api/engine': { beginner: { contextLength: 'recommended' }, expert: [], engine: { running: false, uptimeSec: 0, version: '0.1', backend: 'cpu' } },
              '/api/serving': { running: false, baseUrl: '', port: 0, endpoints: {}, access: {}, stats: {}, requests: [], pauseServing: false },
              '/api/workspaces': { workspaces: [{ id: 'root', name: 'Main', path: '/ws/main' }] },
              '/api/chat/active': { turns: [], woken: [] },
            };
            export const api = {
              get: async (path) => {
                globalThis.__onApiGet?.(path);
                return structuredClone(answers[path] ?? {});
              },
              post: async () => ({}), put: async () => ({}), patch: async () => ({}), del: async () => ({}), delete: async () => ({}),
            };
            export function onEvent() { return () => {}; }
            export async function streamPost() {}`,
        }));
      },
    };
    const store = await bundle('../src/lib/store.ts', [mockClient]);
    await store.bootstrap();
    assert.equal(shellStartedBeforeChatsDone, true, '/api/setup started while /api/chats was still in flight');
    assert.equal(store.getState().ready, true);
    assert.equal(store.getState().connection, 'live');
  } finally {
    globalThis.fetch = prevFetch;
    delete globalThis.__onApiGet;
    rmSync(dir, { recursive: true, force: true });
  }
});

/**
 * A store over `count` host chats with a fake host fetch that can fail (503), lose a file (404) or hold the GET of one chat, a mock
 * client that records every streamed turn, and a picture queue the test can see (the real one lives in IndexedDB).
 */
async function lazyStoreHarness(count = 30, { extra = () => ({}), browser = new Map([[HOST_FLAG_KEY, '1']]) } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-lazy-fail-'));
  const chatStore = createChatStore({ dir });
  for (let i = 0; i < count; i++) {
    const id = `s_${String(i).padStart(3, '0')}`;
    await chatStore.save(id, JSON.stringify(makeChat(id, i, extra(id, i))));
  }
  // A chat opened by an earlier test leaves its address in the shared location, which would load that chat at start.
  if (globalThis.location) globalThis.location.hash = '';
  const fake = installFakeHostFetch(chatStore);
  const hostFetch = globalThis.fetch;
  const failing = new Map();   // id -> status answered to GET /api/chats/:id
  const held = new Map();      // id -> promise the GET waits for
  const refusePut = new Map(); // id -> status answered once to the next PUT /api/chats/:id
  const heldRemove = new Map(); // id -> promise the next DELETE /api/chats/:id waits for before it reaches the host
  const removing = new Set();   // ids whose held DELETE has been sent by the page
  globalThis.fetch = async (url, init = {}) => {
    const path = String(url).replace(/^https?:\/\/[^/]+/, '');
    const m = /^\/api\/chats\/([^/?]+)$/.exec(path);
    const id = m ? decodeURIComponent(m[1]) : null;
    if (id && init.method === 'PUT' && refusePut.has(id)) {
      const status = refusePut.get(id);
      refusePut.delete(id);
      fake.calls.push({ method: 'PUT', path, headers: {}, failed: status });
      return { ok: false, status, json: async () => ({ error: 'The disk is full.', code: 'disk-full' }), text: async () => '{}' };
    }
    if (id && init.method === 'DELETE' && heldRemove.has(id)) {
      const gate = heldRemove.get(id);
      heldRemove.delete(id);
      removing.add(id);
      await gate;
    }
    if (id && (init.method ?? 'GET') === 'GET') {
      if (held.has(id)) await held.get(id);
      if (failing.has(id)) {
        fake.calls.push({ method: 'GET', path, headers: {}, failed: failing.get(id) });
        const status = failing.get(id);
        return { ok: false, status, json: async () => ({ error: 'The host is busy.', code: 'busy' }), text: async () => '{}' };
      }
    }
    return hostFetch(url, init);
  };
  setupBrowserGlobals(browser);
  globalThis.__streamPosts = [];
  globalThis.__photoQueues = new Map();
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `
          export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
          export const api = {
            get: async (path) => path === '/api/chat/active' ? { turns: [], woken: [] } : ({}),
            post: async (path, body) => path === '/api/workspaces' ? { id: body.path.split('/').pop(), name: body.path.split('/').pop(), path: body.path }
              : path === '/api/model-providers' ? { connections: [{ id: 'c1', models: [{ id: 'm1' }, { id: 'm2' }] }] } : ({}),
            put: async () => ({}), patch: async () => ({}), del: async () => ({}), delete: async () => ({}),
          };
          export function onEvent() { return () => {}; }
          export async function streamPost(path, body) { globalThis.__streamPosts.push({ path, body }); }`,
      }));
    },
  };
  const realPhotos = here('../src/lib/chat-photos.ts');
  const visiblePhotos = {
    name: 'visible-photos',
    setup(b) {
      b.onResolve({ filter: /\/chat-photos$/ }, (args) => (args.importer.endsWith('visible-photos') ? undefined : { path: 'visible-photos', namespace: 'photos' }));
      b.onLoad({ filter: /.*/, namespace: 'photos' }, () => ({
        loader: 'js', resolveDir: here('../src/lib'),
        contents: `
          export * from ${JSON.stringify(realPhotos)};
          const q = () => globalThis.__photoQueues, key = (id) => id ?? 'new';
          export function pendingChatPhotos(id) { return q().get(key(id)) ?? []; }
          export function takeChatPhotos(id) { const v = q().get(key(id)) ?? []; q().delete(key(id)); return v; }
          export function dropChatPhotoQueue(id) { q().delete(key(id)); }
          export async function deleteStoredChatPhotos() {}`,
      }));
    },
  };
  const store = await bundle('../src/lib/store.ts', [mockClient, visiblePhotos]);
  await store.loadChatsFromHost();
  const onDisk = async (id) => { const t = await chatStore.read(id); return t === null ? null : JSON.parse(t).session; };
  const writesTo = (id) => fake.calls.filter(c => (c.method === 'PUT' || c.method === 'DELETE') && c.path === `/api/chats/${id}`).length;
  const settle = async () => { await new Promise(r => setTimeout(r, 20)); await store.flushSessions(); };
  return {
    store, chatStore, fake, failing, held, refusePut, heldRemove, removing, onDisk, writesTo, settle, dir,
    done() { globalThis.fetch = hostFetch; fake.restore(); rmSync(dir, { recursive: true, force: true }); },
  };
}

test('a chat that fails to load (503) is never sent to with an empty history, keeps the pictures, and sends whole on retry', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    h.failing.set('s_012', 503);
    assert.equal(store.isSessionHydrated('s_012'), false);
    store.selectSession('s_012');
    assert.equal(await store.ensureSessionHydrated('s_012'), null, 'a failed load answers null, never the empty stub');
    assert.equal(store.isSessionHydrated('s_012'), false, 'a failed load is not marked loaded');

    globalThis.__photoQueues.set('s_012', [{ id: 'p1', name: 'cat.png' }]);
    await store.sendMessage('What did we decide?');
    assert.equal(globalThis.__streamPosts.length, 0, 'nothing is sent while the chat has not loaded');
    assert.equal(store.getState().streaming, false, 'no turn is started');
    assert.deepEqual(globalThis.__photoQueues.get('s_012'), [{ id: 'p1', name: 'cat.png' }], 'the pictures stay attached');
    assert.equal(store.getState().sessions.find(s => s.id === 's_012').messages.length, 0, 'nothing is added to the stub');
    assert.ok(store.getState().toasts.some(t => t.title === 'This chat did not load'), 'the person is told');
    await h.settle();
    assert.equal(h.writesTo('s_012'), 0, 'the stub is never written');
    assert.equal((await h.onDisk('s_012')).messages.length, 2, 'the file keeps both messages');

    // Retry: the host answers again. The same send loads the chat first, and the model gets the two messages before it.
    h.failing.delete('s_012');
    globalThis.__photoQueues.delete('s_012');   // pictures need a model that reads them; this send is text only
    await store.sendMessage('What did we decide?');
    assert.equal(store.isSessionHydrated('s_012'), true);
    assert.equal(globalThis.__streamPosts.length, 1);
    const sent = globalThis.__streamPosts[0].body;
    assert.equal(sent.sessionId, 's_012');
    assert.equal(sent.history.length, 2, 'the history holds the two messages on disk');
    assert.match(String(sent.history[0].content), /secret-token-s_012/);
    await h.settle();
    const saved = await h.onDisk('s_012');
    assert.equal(saved.messages.length, 4, 'the two old messages, the question and the reply');
    assert.equal(saved.messages[2].content, 'What did we decide?');
  } finally {
    h.done();
  }
});

test('rename, pin, archive, move and read marks on a chat that fails to load change nothing, and work after a retry', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    await store.addWorkspace('/ws/main');
    await store.addWorkspace('/ws/other');
    const before = structuredClone(store.getState().sessions.find(s => s.id === 's_020'));
    h.failing.set('s_020', 503);
    store.renameSession('s_020', 'Renamed while failing');
    store.togglePin('s_020');
    store.toggleArchive('s_020');
    store.moveSession('s_020', 'other');
    store.markRead('s_020');
    await store.ensureSessionHydrated('s_020');
    await h.settle();
    const after = store.getState().sessions.find(s => s.id === 's_020');
    assert.deepEqual(after, before, 'the stub in memory is unchanged');
    assert.equal(store.isSessionHydrated('s_020'), false);
    assert.equal(h.writesTo('s_020'), 0, 'nothing is written');
    const disk = await h.onDisk('s_020');
    assert.equal(disk.title, 'Chat s_020');
    assert.equal(disk.pinned, undefined);
    assert.equal(disk.workspace, '/ws/main');
    assert.equal(disk.messages.length, 2);

    h.failing.delete('s_020');
    store.renameSession('s_020', 'Renamed after retry');
    store.togglePin('s_020');
    assert.equal(store.moveSession('s_020', 'other'), true);
    await store.ensureSessionHydrated('s_020');
    await h.settle();
    const saved = await h.onDisk('s_020');
    assert.equal(saved.title, 'Renamed after retry');
    assert.equal(saved.pinned, true);
    assert.equal(saved.workspace, '/ws/other');
    assert.equal(saved.messages.length, 2, 'the messages are kept');
  } finally {
    h.done();
  }
});

test('a stub whose file is gone (404) is not marked loaded and is never written or sent to', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    await h.chatStore.remove('s_013');
    store.selectSession('s_013');
    assert.equal(await store.ensureSessionHydrated('s_013'), null);
    assert.equal(store.isSessionHydrated('s_013'), false, 'a 404 is not taken as an empty chat');
    await store.sendMessage('hello?');
    store.renameSession('s_013', 'Ghost');
    await store.ensureSessionHydrated('s_013');
    await h.settle();
    assert.equal(globalThis.__streamPosts.length, 0);
    assert.equal(h.writesTo('s_013'), 0);
    assert.equal(await h.chatStore.read('s_013'), null, 'no empty file is made for it');
  } finally {
    h.done();
  }
});

test('a load that ends after the chat was deleted, or after the person moved on, changes nothing', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    // Deleted while its load is under way: the late answer does not bring it back.
    let release;
    h.held.set('s_014', new Promise(r => { release = r; }));
    const loading = store.ensureSessionHydrated('s_014');
    store.deleteSession('s_014');
    release();
    assert.equal(await loading, null);
    assert.equal(store.getState().sessions.some(s => s.id === 's_014'), false, 'the deleted chat stays deleted');
    await h.settle();
    assert.equal(await h.chatStore.read('s_014'), null, 'the stub is deleted on the host through the writer');

    // A send whose chat loads after the person opened another chat is not sent to either chat.
    let release2;
    h.held.set('s_016', new Promise(r => { release2 = r; }));
    store.selectSession('s_016');
    const sending = store.sendMessage('meant for s_016');
    store.selectSession('s_001');
    release2();
    await sending;
    assert.equal(globalThis.__streamPosts.length, 0, 'nothing is sent to the chat now open');
    await store.ensureSessionHydrated('s_001');
    assert.equal(store.getState().sessions.find(s => s.id === 's_001').messages.length, 2, 'the chat now open gets nothing');
    assert.equal(store.isSessionHydrated('s_016'), true, 'the chat itself did load');
    assert.equal(store.getState().sessions.find(s => s.id === 's_016').messages.length, 2, 'and nothing was added to it');
  } finally {
    h.done();
  }
});

test('sessionWriter.releaseStub lets a deleted stub be removed on the host, tried again after a refusal', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-release-stub-'));
  try {
    const store = createChatStore({ dir });
    await store.save('s_a', JSON.stringify(makeChat('s_a', 1)));
    await store.save('s_b', JSON.stringify(makeChat('s_b', 2)));
    const base = storeTransport(store, TransportError);
    let refuse = 1;
    const transport = {
      ...base,
      remove: (id) => (refuse-- > 0 ? Promise.reject(new TransportError('busy', 503, 'busy')) : base.remove(id)),
    };
    const writer = createSessionWriter({ transport, retryMs: 5, delayMs: 1 });
    writer.enable();
    const fullA = JSON.parse(await store.read('s_a')).session;
    writer.adopt(fullA, 1);
    writer.registerStub('s_b', 1);
    writer.releaseStub('s_b');
    assert.equal(writer.isStub('s_b'), false);
    writer.schedule([fullA]);
    const first = await writer.flush();
    assert.equal(first.ok, false, 'the first delete is refused');
    for (let i = 0; i < 100 && (await store.read('s_b')) !== null; i++) await new Promise(r => setTimeout(r, 10));
    assert.equal(await store.read('s_b'), null, 'the delete is tried again and goes through');
    assert.equal(JSON.parse(await store.read('s_a')).session.messages.length, 2);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('sessionWriter never writes a stub from a list scheduled before the chat loaded; later edits and deletes still go through', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-stale-stub-'));
  try {
    const store = createChatStore({ dir });
    await store.save('s_a', JSON.stringify(makeChat('s_a', 1)));
    await store.save('s_b', JSON.stringify(makeChat('s_b', 2)));
    const base = storeTransport(store, TransportError);
    let refuseA = 1;
    const puts = [];
    const transport = {
      ...base,
      put: (id, text, rev, opts) => {
        puts.push(id);
        if (id === 's_a' && refuseA-- > 0) return Promise.reject(new TransportError('busy', 503, 'busy'));
        return base.put(id, text, rev, opts);
      },
    };
    const writer = createSessionWriter({ transport, retryMs: 5, delayMs: 10_000 });
    writer.enable();
    const fullA = JSON.parse(await store.read('s_a')).session;
    writer.adopt(fullA, 1);
    writer.registerStub('s_b', 1);
    const stubB = { ...makeChat('s_b', 2), messages: [] };
    // A change to s_a is queued while s_b is still a stub (the list holds the empty stub)...
    const editedA = { ...fullA, title: 'A edited' };
    writer.schedule([editedA, stubB]);
    // ...then s_b loads (or another window saves it) before the list is sent.
    const fullB = JSON.parse(await store.read('s_b')).session;
    writer.adopt(fullB, 1);
    assert.equal(writer.isStub('s_b'), false);
    assert.deepEqual(writer.notOnHost().map(s => s.id), ['s_a'], 'the stale stub is never kept as a last-moment copy');
    const first = await writer.flush();
    assert.equal(first.ok, false, 'the first save of s_a is refused, so the same list is sent again');
    for (let i = 0; i < 100 && JSON.parse(await store.read('s_a')).session.title !== 'A edited'; i++) await new Promise(r => setTimeout(r, 10));
    assert.equal(JSON.parse(await store.read('s_a')).session.title, 'A edited', 'the real edit in the same list is saved');
    assert.equal(puts.filter(id => id === 's_b').length, 0, 'the stub in the old list is never sent, first try or retry');
    assert.equal(JSON.parse(await store.read('s_b')).session.messages.length, 2, 's_b keeps both messages');
    assert.deepEqual(writer.notOnHost(), []);

    // A later edit of the loaded chat is a new list: saved whole.
    writer.schedule([editedA, { ...fullB, title: 'B edited' }]);
    assert.equal((await writer.flush()).ok, true);
    const savedB = JSON.parse(await store.read('s_b')).session;
    assert.equal(savedB.title, 'B edited');
    assert.equal(savedB.messages.length, 2);
    // A real delete still removes it.
    writer.schedule([editedA]);
    assert.equal((await writer.flush()).ok, true);
    assert.equal(await store.read('s_b'), null);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a save queued while a chat was a stub does not overwrite that chat after another window\'s change loads it', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    const id = 's_012';
    assert.equal(store.isSessionHydrated(id), false);
    const open = store.getState().sessions.find(s => store.isSessionHydrated(s.id) && s.messages.length > 0);
    store.selectSession(open.id);
    await h.settle();
    // A change that waits (saved "soon"): its list holds the stub of s_012.
    store.selectRemoteModel(null);
    const other = await h.onDisk(id);
    other.title = 'edited in another window';
    const { rev } = await h.chatStore.save(id, JSON.stringify(other), { baseRev: 1 });
    await store.applyChatChange(id, rev, false);
    assert.equal(store.isSessionHydrated(id), true);
    await store.flushSessions();
    assert.equal(h.writesTo(id), 0, 'the stub in the waiting list is not written');
    const disk = await h.onDisk(id);
    assert.equal(disk.messages.length, 2, 'both messages stay on disk');
    assert.equal(disk.title, 'edited in another window');

    store.renameSession(id, 'renamed here');
    await h.settle();
    assert.equal((await h.onDisk(id)).title, 'renamed here', 'an edit after the load is saved');
    assert.equal((await h.onDisk(id)).messages.length, 2);
    store.deleteSession(id);
    await h.settle();
    assert.equal(await h.chatStore.read(id), null, 'a delete after the load goes through');
  } finally {
    h.done();
  }
});

test('a chat moved from the browser and left as a stub is not taken as loaded: a failed load sends nothing, a retry sends its history', async () => {
  const legacy = makeChat('s_100', 1);
  const h = await lazyStoreHarness(30, { browser: new Map([[persist.LEGACY_SESSIONS_KEY, JSON.stringify([legacy])]]) });
  const { store } = h;
  try {
    const id = 's_100';
    assert.ok(await h.onDisk(id), 'the browser chat was moved to the host');
    assert.equal(store.getState().sessions.find(s => s.id === id).messages.length, 0, 'it is shown as a stub');
    assert.equal(store.isSessionHydrated(id), false, 'a stub is never counted as loaded');
    h.failing.set(id, 503);
    store.selectSession(id);
    await store.sendMessage('For this chat');
    await h.settle();
    assert.ok(h.fake.calls.some(c => c.method === 'GET' && c.path === `/api/chats/${id}`), 'the chat is asked for before a send');
    assert.equal(globalThis.__streamPosts.length, 0, 'nothing is sent while it has not loaded');
    assert.equal(h.writesTo(id), 0);
    assert.equal((await h.onDisk(id)).messages.length, 2);

    h.failing.delete(id);
    await store.sendMessage('For this chat');
    assert.equal(globalThis.__streamPosts.length, 1);
    assert.equal(globalThis.__streamPosts[0].body.history.length, 2, 'the model gets the two moved messages');
  } finally {
    h.done();
  }
});

test('a lazily loaded chat shows and sends its saved API model, and a pick or a switch made while it loads is not overwritten', async () => {
  const saved = { connectionId: 'c1', modelId: 'm1' };
  const h = await lazyStoreHarness(30, { extra: (id) => (id === 's_003' ? {} : { preferences: { remoteModel: saved } }) });
  const { store } = h;
  try {
    // Opened as a stub: once it loads, the open chat shows its model and the send uses it.
    assert.equal(store.isSessionHydrated('s_012'), false);
    store.selectSession('s_012');
    await store.ensureSessionHydrated('s_012');
    assert.deepEqual(store.getState().remoteModel, saved);
    await store.sendMessage('For this chat');
    assert.deepEqual(globalThis.__streamPosts[0].body.remoteModel, saved);
    await h.settle();
    assert.deepEqual((await h.onDisk('s_012')).preferences.remoteModel, saved);

    // The local model picked while the chat loads: kept on screen and saved to the chat.
    let release;
    h.held.set('s_014', new Promise(r => { release = r; }));
    store.selectSession('s_014');
    store.selectRemoteModel(null);
    release();
    await store.ensureSessionHydrated('s_014');
    await h.settle();
    assert.equal(store.getState().remoteModel, null, 'the pick made while loading stays');
    assert.equal((await h.onDisk('s_014')).preferences.remoteModel, null, 'and is saved to the chat');

    // Another chat opened while the first loads keeps its own choice.
    await store.ensureSessionHydrated('s_003');
    let release2;
    h.held.set('s_016', new Promise(r => { release2 = r; }));
    store.selectSession('s_016');
    store.selectSession('s_003');
    release2();
    await store.ensureSessionHydrated('s_016');
    assert.equal(store.getState().activeSession, 's_003');
    assert.equal(store.getState().remoteModel, null, 'the chat now open keeps its own (local) model');
    store.selectSession('s_016');
    assert.deepEqual(store.getState().remoteModel, saved, 'the loaded chat shows its model when opened again');
  } finally {
    h.done();
  }
});

// A model picked for a chat whose load failed (still a stub) is kept and saved once a later load succeeds: shown, sent, saved and shown
// again when the chat is reopened, with the chat's other preferences kept and nothing ever written over the stub.
const API_A = { connectionId: 'c1', modelId: 'm1' };
const API_B = { connectionId: 'c1', modelId: 'm2' };
const withPrefs = (remoteModel) => (id) => ({ preferences: { thinking: 'high', useTools: false, ...(remoteModel === undefined ? {} : { remoteModel }) } });

async function failedPickHarness(remoteModel) {
  const h = await lazyStoreHarness(30, { extra: withPrefs(remoteModel) });
  await h.store.saveModelConnection({});   // the host answers with connection c1 and its models m1, m2
  return h;
}

/** Open the stub while its load fails with 503, pick `pick`, and check that nothing reached the chat's file. */
async function pickWhileFailing(h, id, pick) {
  const { store } = h;
  h.failing.set(id, 503);
  store.selectSession(id);
  store.selectRemoteModel(pick);
  await h.settle();
  assert.equal(store.isSessionHydrated(id), false, 'the chat did not load');
  assert.deepEqual(store.getState().remoteModel, pick, 'the pick is shown');
  assert.equal(h.writesTo(id), 0, 'nothing is written over the chat while it has not loaded');
}

test('a local pick made while a chat with a saved API model fails to load is sent, saved and kept after the retry and on reopening', async () => {
  const h = await failedPickHarness(API_A);
  const { store } = h;
  const id = 's_012';
  try {
    await pickWhileFailing(h, id, null);
    assert.deepEqual((await h.onDisk(id)).preferences.remoteModel, API_A, 'the file still has the old choice');

    h.failing.delete(id);
    await store.sendMessage('retry');
    await h.settle();
    assert.equal(globalThis.__streamPosts.length, 1);
    assert.equal(globalThis.__streamPosts[0].body.remoteModel ?? null, null, 'the send uses the local model');
    assert.equal(globalThis.__streamPosts[0].body.history.length, 2, 'and the whole chat');
    assert.equal(store.getState().remoteModel, null);
    const prefs = (await h.onDisk(id)).preferences;
    assert.equal(prefs.remoteModel, null, 'the local pick is saved to the chat');
    assert.equal(prefs.thinking, 'high', 'other preferences are kept');
    assert.equal(prefs.useTools, false, 'other preferences are kept');

    store.selectSession('s_003');
    store.selectSession(id);
    await h.settle();
    assert.equal(store.getState().remoteModel, null, 'reopening the chat shows the local pick');
  } finally {
    h.done();
  }
});

test('an API model picked while a local chat fails to load is saved when the chat is opened again, and shown on reopening', async () => {
  const h = await failedPickHarness(undefined);
  const { store } = h;
  const id = 's_014';
  try {
    await pickWhileFailing(h, id, API_B);
    assert.equal((await h.onDisk(id)).preferences.remoteModel, undefined);

    // The retry is opening the chat again: it loads this time.
    h.failing.delete(id);
    store.selectSession('s_003');
    store.selectSession(id);
    await store.ensureSessionHydrated(id);
    await h.settle();
    assert.equal(store.isSessionHydrated(id), true);
    assert.deepEqual(store.getState().remoteModel, API_B, 'the pick stays shown');
    const prefs = (await h.onDisk(id)).preferences;
    assert.deepEqual(prefs.remoteModel, API_B, 'and is saved to the chat');
    assert.equal(prefs.thinking, 'high');

    store.selectSession('s_003');
    assert.equal(store.getState().remoteModel, null, 'the other chat keeps its own (local) model');
    store.selectSession(id);
    assert.deepEqual(store.getState().remoteModel, API_B, 'reopening shows the saved pick');
    await store.sendMessage('with the API model');
    assert.deepEqual(globalThis.__streamPosts.at(-1).body.remoteModel, API_B);
  } finally {
    h.done();
  }
});

test('a pick on a chat that failed to load survives switching chats and further failures, and the last pick is the one saved', async () => {
  const h = await failedPickHarness(API_A);
  const { store } = h;
  const id = 's_016';
  try {
    await pickWhileFailing(h, id, API_B);

    // Another chat opened meanwhile shows its own model; coming back shows the pick, not the file's old choice.
    await store.ensureSessionHydrated('s_003');
    store.selectSession('s_003');
    assert.deepEqual(store.getState().remoteModel, API_A);
    store.selectSession(id);
    await h.settle();
    assert.equal(store.isSessionHydrated(id), false, 'still failing');
    assert.deepEqual(store.getState().remoteModel, API_B, 'the pick is shown again');

    // A second pick while it still fails replaces the first.
    store.selectRemoteModel(null);
    await h.settle();
    assert.equal(h.writesTo(id), 0);

    // The chat loads while another chat is open (it is loaded in the background): the pick is saved, the open chat is untouched.
    store.selectSession('s_003');
    h.failing.delete(id);
    await store.ensureSessionHydrated(id);
    await h.settle();
    assert.deepEqual(store.getState().remoteModel, API_A, 'the open chat keeps its own model');
    assert.equal((await h.onDisk(id)).preferences.remoteModel, null, 'the last pick is saved');
    assert.deepEqual((await h.onDisk('s_003')).preferences.remoteModel, API_A, 'the other chat keeps its own choice');
    store.selectSession(id);
    assert.equal(store.getState().remoteModel, null, 'reopening shows the saved pick');

    // A pick on a loaded chat is saved directly.
    store.selectRemoteModel(API_A);
    await h.settle();
    assert.deepEqual((await h.onDisk(id)).preferences.remoteModel, API_A);
  } finally {
    h.done();
  }
});

test('a chat deleted after a pick that could not be saved stays deleted and the pick is forgotten', async () => {
  const h = await failedPickHarness(API_A);
  const { store } = h;
  const id = 's_018';
  try {
    await pickWhileFailing(h, id, null);
    store.deleteSession(id);
    h.failing.delete(id);
    await h.settle();
    assert.equal(store.getState().sessions.some(s => s.id === id), false);
    assert.equal(await h.onDisk(id), null, 'the chat is deleted on the host');
    assert.equal(await store.ensureSessionHydrated(id), null);
    await h.settle();
    assert.equal(await h.onDisk(id), null, 'and is not written back by the forgotten pick');
    assert.equal(h.fake.calls.filter(c => c.method === 'PUT' && c.path === `/api/chats/${id}`).length, 0, 'never written');
  } finally {
    h.done();
  }
});

test('a save tried again after a refusal does not remove a chat another window made that a reconnect brought in and the person then opened', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    const mine = 's_003';
    assert.ok(await store.ensureSessionHydrated(mine));
    await h.settle();
    // This window's rename is refused (disk full): the writer keeps that list to try again.
    h.refusePut.set(mine, 507);
    store.renameSession(mine, 'renamed here');
    // Wait for the refusal without a flush (a flush would try the refused chat again at once).
    for (let i = 0; i < 100 && !h.fake.calls.some(c => c.failed === 507); i++) await new Promise(r => setTimeout(r, 5));
    await new Promise(r => setTimeout(r, 20));
    assert.ok(h.fake.calls.some(c => c.failed === 507), 'the rename was refused');
    assert.notEqual((await h.onDisk(mine)).title, 'renamed here');
    // Meanwhile another window makes a chat; this page hears of it only at the reconnect.
    const made = 's_made_there';
    await h.chatStore.save(made, JSON.stringify({ ...makeChat(made, 99), title: 'made in another window' }));
    await store.loadChatsFromHost();
    assert.equal(store.isSessionHydrated(made), false, 'the reconnect brings it in as a stub');
    assert.ok(await store.ensureSessionHydrated(made), 'the person opens it');
    // The retry of the refused save.
    await store.flushSessions();
    assert.equal((await h.onDisk(mine)).title, 'renamed here', 'the refused rename is saved by the retry');
    const kept = await h.onDisk(made);
    assert.ok(kept, 'the chat made in another window is still on the host');
    assert.equal(kept.messages.length, 2);
    assert.equal(h.writesTo(made), 0, 'the retry neither removes nor rewrites it');
    assert.ok(store.getState().sessions.some(s => s.id === made));
  } finally {
    h.done();
  }
});

test('a save waiting when a reconnect finds a loaded chat removed in another window does not write it back', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    const gone = 's_004', open = 's_005';
    assert.ok(await store.ensureSessionHydrated(gone));
    assert.ok(await store.ensureSessionHydrated(open));
    store.selectSession(open);
    await h.settle();
    // A preference change of the open chat waits (saved "soon"); its list holds the loaded chat s_004.
    store.selectRemoteModel(null);
    // Another window removes s_004; this page hears of it only at the reconnect.
    await h.chatStore.remove(gone);
    await store.loadChatsFromHost();
    assert.equal(store.getState().sessions.some(s => s.id === gone), false, 'the reconnect forgets it');
    const before = h.writesTo(gone);
    await store.flushSessions();
    assert.equal(await h.chatStore.read(gone), null, 'the waiting save does not bring it back');
    assert.equal(h.writesTo(gone), before, 'nothing is written for it');
    assert.equal(store.getState().sessions.some(s => s.id === gone), false);
    assert.ok(await h.onDisk(open), 'the open chat is still saved');
  } finally {
    h.done();
  }
});

for (const variant of ['opened', 'changed there again', 'unopened']) {
  test(`a chat deleted here while another window saves it, brought back as a stub by a reconnect and then ${variant}, stays on the host whole after a preference save that waited`, async () => {
    const h = await lazyStoreHarness();
    const { store } = h;
    try {
      const open = 's_002', gone = 's_006';
      assert.ok(await store.ensureSessionHydrated(open));
      assert.ok(await store.ensureSessionHydrated(gone));
      store.selectSession(open);
      await h.settle();
      // This window deletes the chat; the removal is held on its way to the host.
      let release;
      h.heldRemove.set(gone, new Promise(r => { release = r; }));
      store.deleteSession(gone);
      for (let i = 0; i < 100 && !h.removing.has(gone); i++) await new Promise(r => setTimeout(r, 5));
      assert.ok(h.removing.has(gone), 'the removal is on its way');
      // Another window saves a newer copy first; this page hears of it at the reconnect, which brings it back as a stub.
      const before = JSON.parse(await h.chatStore.read(gone));
      const newer = { ...before.session, title: 'kept in another window', messages: [...before.session.messages, { id: 'm_there', role: 'user', content: 'written there', at: '2026-11-20T10:00:00.000Z' }] };
      let { rev } = await h.chatStore.save(gone, JSON.stringify(newer), { baseRev: before.rev });
      await store.loadChatsFromHost();
      assert.equal(store.isSessionHydrated(gone), false, 'the reconnect brings it back as a stub');
      // A preference change of the open chat waits (saved "soon"): its list holds the empty stub.
      store.selectRemoteModel(null);
      let shown = newer;
      if (variant === 'opened') {
        assert.ok(await store.ensureSessionHydrated(gone), 'the person opens it');
      } else if (variant === 'changed there again') {
        shown = { ...newer, title: 'changed there again', messages: [...newer.messages, { id: 'm_there2', role: 'assistant', content: 'and again', at: '2026-11-20T10:01:00.000Z' }] };
        ({ rev } = await h.chatStore.save(gone, JSON.stringify(shown), { baseRev: rev }));
        await store.applyChatChange(gone, rev, false);
        assert.equal(store.isSessionHydrated(gone), true, 'the change loads it');
      }
      // The held removal lands after the other window's copy: the host refuses it against the revision this page saw.
      release();
      await h.settle();
      const inPage = store.getState().sessions.filter(s => s.id === gone);
      assert.equal(inPage.length, 1, 'the page shows the chat once');
      if (variant === 'unopened') {
        assert.equal(store.isSessionHydrated(gone), false, 'it is still a stub');
        assert.equal(inPage[0].messages.length, 0, 'its messages were never loaded');
        assert.equal(inPage[0].messageCount, shown.messages.length, 'the stub keeps the newer index metadata');
      } else {
        assert.deepEqual(inPage[0].messages.map(m => m.content), shown.messages.map(m => m.content));
      }
      const disk = await h.onDisk(gone);
      assert.ok(disk, 'newer chat survives without being opened');
      assert.equal(disk.title, shown.title);
      assert.deepEqual(disk.messages.map(m => m.content), shown.messages.map(m => m.content), 'with its whole history');
      assert.ok(await h.onDisk(open), 'the open chat is saved');
      assert.equal(h.fake.calls.filter(c => c.method === 'PUT' && c.path === `/api/chats/${gone}`).length, 0, 'never written over the newer copy');
      // Nothing more is written for it, and a host started again from its files has it once, whole.
      const writes = h.writesTo(gone);
      await store.flushSessions();
      await h.settle();
      assert.equal(h.writesTo(gone), writes, 'nothing more is written');
      await h.chatStore.idle();
      const reopened = createChatStore({ dir: h.dir });
      const ids = reopened.list().chats.map(c => c.id);
      assert.equal(ids.filter(id => id === gone).length, 1, 'listed once after a restart');
      assert.equal(new Set(ids).size, ids.length, 'no chat listed twice');
      assert.deepEqual(JSON.parse(await reopened.read(gone)).session.messages.map(m => m.content), shown.messages.map(m => m.content));
      await reopened.idle();
    } finally {
      h.done();
    }
  });
}

test('a chat deleted here, saved newer elsewhere and brought back as a stub whose load fails while the removal waits stays whole on the host', async () => {
  const h = await lazyStoreHarness();
  const { store } = h;
  try {
    const open = 's_002', gone = 's_006';
    assert.ok(await store.ensureSessionHydrated(open));
    assert.ok(await store.ensureSessionHydrated(gone));
    store.selectSession(open);
    await h.settle();
    let release;
    h.heldRemove.set(gone, new Promise(r => { release = r; }));
    store.deleteSession(gone);
    for (let i = 0; i < 100 && !h.removing.has(gone); i++) await new Promise(r => setTimeout(r, 5));
    assert.ok(h.removing.has(gone), 'the removal is on its way');
    const before = JSON.parse(await h.chatStore.read(gone));
    const newer = { ...before.session, title: 'kept in another window', messages: [...before.session.messages, { id: 'm_there', role: 'user', content: 'written there', at: '2026-11-20T10:00:00.000Z' }] };
    await h.chatStore.save(gone, JSON.stringify(newer), { baseRev: before.rev });
    await store.loadChatsFromHost();
    assert.equal(store.isSessionHydrated(gone), false, 'the reconnect brings it back as a stub');
    // The person opens it while the host is busy: the load fails, and the held removal then lands.
    h.failing.set(gone, 503);
    store.selectSession(gone);
    assert.equal(await store.ensureSessionHydrated(gone), null, 'the load failed');
    assert.equal(store.isSessionHydrated(gone), false);
    release();
    await h.settle();
    const disk = await h.onDisk(gone);
    assert.ok(disk, 'the newer copy is still on the host');
    assert.equal(disk.title, newer.title);
    assert.deepEqual(disk.messages.map(m => m.content), newer.messages.map(m => m.content));
    assert.equal(h.fake.calls.filter(c => c.method === 'PUT' && c.path === `/api/chats/${gone}`).length, 0, 'the failed load is never written');
    // A later load succeeds and shows the whole newer copy.
    h.failing.delete(gone);
    const loaded = await store.ensureSessionHydrated(gone);
    assert.ok(loaded, 'the retry loads it');
    assert.equal(store.isSessionHydrated(gone), true);
    assert.equal(loaded.title, newer.title);
    assert.deepEqual(loaded.messages.map(m => m.content), newer.messages.map(m => m.content));
    await h.settle();
    assert.deepEqual((await h.onDisk(gone)).messages.map(m => m.content), newer.messages.map(m => m.content), 'still whole after the load');
  } finally {
    h.done();
  }
});
