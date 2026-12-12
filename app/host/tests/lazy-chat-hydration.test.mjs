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

async function bundle(entry, plugins = []) {
  const result = await build({
    entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins,
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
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
