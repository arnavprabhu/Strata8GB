/**
 * #3604 / #3603: the chat list is saved at most once a second and only the chats that changed are sent.
 * #5192: nothing is ever cut out of a saved chat. Chats are files on the host (owner decision 11-04): big chats, restart, the move from the
 * browser's two old layouts, a full disk, a host that is away, two windows.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatStore, realIo } from '../server/chat-store.mjs';
import { storeTransport, installFakeHostFetch } from './helpers/fake-host-chats.mjs';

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
const { createSessionWriter, serializeSession, readBrowserSessions, exportSessions, TransportError, LEGACY_SESSIONS_KEY, SESSION_INDEX_KEY, SESSION_KEY_PREFIX, HOST_FLAG_KEY, PENDING_KEY } = persist;
const { hydrateChats, keepLastMomentCopy, takeLastMomentCopy } = sync;

/** A Storage with a quota, like the browser's. */
function fakeStorage(limit = Infinity) {
  const map = new Map();
  const used = () => [...map].reduce((n, [k, v]) => n + k.length + v.length, 0);
  return {
    map,
    get length() { return map.size; },
    key: (i) => [...map.keys()][i] ?? null,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    removeItem: (k) => { map.delete(k); },
    setItem(k, v) {
      const before = map.has(k) ? k.length + map.get(k).length : 0;
      if (used() - before + k.length + String(v).length > limit) { const e = new Error('The quota has been exceeded.'); e.name = 'QuotaExceededError'; throw e; }
      map.set(k, String(v));
    },
  };
}
const chat = (id, n, len, extra = {}) => ({
  id, title: `Chat ${id}`, createdAt: `2026-11-0${(id.charCodeAt(0) % 8) + 1}`, updatedAt: id, workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: Array.from({ length: n }, (_, i) => ({ id: `${id}-m${i}`, role: i % 2 ? 'assistant' : 'user', content: `${id}:${i}:` + String.fromCharCode(97 + (i % 26)).repeat(len) })),
  ...extra,
});
const host = (io = realIo) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-persist-'));
  const store = createChatStore({ dir, io });
  const state = { offline: false };
  const transport = storeTransport(store, TransportError, state);
  return { dir, store, state, transport, reopen: () => createChatStore({ dir }), done: () => rmSync(dir, { recursive: true, force: true }) };
};
const writerOn = (h, opts = {}) => createSessionWriter({ transport: h.transport, ...opts });
const saveAll = async (h, sessions, opts) => { const w = writerOn(h, opts); w.schedule(sessions); await w.flush(); return w; };
const fromHost = async (h) => { const out = []; for (const e of h.reopen().list().chats) out.push(JSON.parse(await h.reopen().read(e.id)).session); return out; };

test('2,000 schedules inside a second produce one save, and the newest state wins', async (t) => {
  const h = host();
  try {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let puts = 0;
    const put = h.transport.put;
    h.transport.put = (...a) => { puts++; return put(...a); };
    const writer = writerOn(h, { delayMs: 1_000 });
    for (let i = 0; i < 2_000; i++) writer.schedule([{ id: 's1', seq: i, messages: [] }]);
    assert.equal(puts, 0, 'nothing is sent synchronously');
    t.mock.timers.tick(1_000);
    await writer.flush();
    assert.equal(puts, 1);
    assert.equal((await fromHost(h))[0].seq, 1_999);
    writer.schedule([{ id: 's1', seq: 2_000, messages: [] }]);
    await writer.flush();
    assert.equal(puts, 2);
    assert.equal((await fromHost(h))[0].seq, 2_000);
    await writer.flush();
    assert.equal(puts, 2, 'a flush with nothing pending sends nothing');
  } finally { h.done(); }
});

test('only the chat that changed is serialised and sent again', async () => {
  const h = host();
  try {
    const seen = [], sent = [];
    const put = h.transport.put;
    h.transport.put = (id, ...a) => { sent.push(id); return put(id, ...a); };
    const writer = writerOn(h, { onSerialize: (s) => seen.push(s.id) });
    const a = { id: 'a', updatedAt: '1', messages: [{ id: 'm', content: 'x'.repeat(1000) }] };
    const b = { id: 'b', updatedAt: '2', messages: [] };
    writer.schedule([a, b]); await writer.flush();
    assert.deepEqual(seen.sort(), ['a', 'b']);
    seen.length = 0; sent.length = 0;
    for (let i = 0; i < 50; i++) { writer.schedule([a, { ...b, title: `t${i}` }]); await writer.flush(); }
    assert.equal(seen.filter((id) => id === 'a').length, 0, 'the untouched chat is never stringified again');
    assert.equal(sent.filter((id) => id === 'a').length, 0, 'the untouched chat is never sent again');
    assert.equal(sent.filter((id) => id === 'b').length, 50);
    assert.equal(h.reopen().list().chats.length, 2);
  } finally { h.done(); }
});

/* #5192: the register's own numbers. Twelve messages of 140,000 characters went through the real serializer and six came back. */
test('#5192: 12 messages of 140,000 characters are saved and restored whole, twice over (save, restart, save, restart)', async () => {
  const h = host();
  try {
    const original = chat('s_a', 12, 140_000);
    const before = JSON.stringify(original);
    await saveAll(h, [original]);
    const first = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [] });
    assert.equal(first.sessions.length, 1);
    assert.equal(first.sessions[0].messages.length, 12, 'all twelve messages come back');
    assert.equal(JSON.stringify(first.sessions[0]), before, 'byte for byte after one restart');
    const w = createSessionWriter({ transport: h.transport, known: first.revs });
    first.sessions.forEach((s) => w.adopt(s, first.revs.get(s.id)));
    w.schedule([{ ...first.sessions[0], title: 'renamed' }]); await w.flush();
    const second = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [] });
    assert.equal(JSON.stringify({ ...second.sessions[0], title: original.title }), before, 'byte for byte after two restarts (apart from the rename)');
    assert.equal(JSON.stringify(original), before, 'the chat in memory was not changed');
  } finally { h.done(); }
});

test('#5192: far more text than the browser could hold (over 10 MB) keeps every chat and every message', async () => {
  const h = host();
  try {
    const chats = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((id, i) => chat(`s_${id}`, 8, 100_000, { updatedAt: String(i) }));
    const total = chats.reduce((n, c) => n + JSON.stringify(c).length, 0);
    assert.ok(total > 5_000_000, `fixture is ${total} characters`);
    chats.push({ id: 's_big', createdAt: '2026-11-01', updatedAt: 'z', messages: [{ id: '1', role: 'user', content: 'p'.repeat(250_000) }, { id: '2', role: 'assistant', content: 'ok', tools: [{ name: 'read', result: 'y'.repeat(6_000_000) }] }] });
    await saveAll(h, chats);
    const back = await fromHost(h);
    assert.equal(back.length, chats.length);
    for (const c of chats) assert.equal(JSON.stringify(back.find((s) => s.id === c.id)), JSON.stringify(c));
    assert.equal(serializeSession(chats[0]), JSON.stringify(chats[0]));
    assert.ok(!JSON.stringify(back).includes('shortened'));
  } finally { h.done(); }
});

test('a full disk is reported as such: the chat keeps its last file, the others still save, the unsaved chat is offered whole, and it saves by itself when there is room', async () => {
  let full = false;
  const h = host({ ...realIo, async writeFile(path, data) { if (full && /s_b\.json/.test(path)) throw Object.assign(new Error('no space left on device'), { code: 'ENOSPC' }); return realIo.writeFile(path, data); } });
  try {
    const results = [];
    const writer = writerOn(h, { onResult: (r) => results.push(r), retryMs: 5 });
    const small = chat('s_s', 2, 100), big = chat('s_b', 4, 1_000);
    writer.schedule([small, big]); await writer.flush();
    assert.equal(results.at(-1).ok, true);
    const goodCopy = await h.reopen().read('s_b');
    full = true;
    const grown = { ...big, messages: [...big.messages, { id: 'b-big', role: 'user', content: 'g'.repeat(5_000) }] };
    const fresh = chat('s_n', 2, 100);
    writer.schedule([fresh, small, grown]); const r = await writer.flush();
    assert.equal(r.ok, false);
    assert.deepEqual(r.failed.map((f) => [f.id, f.reason]), [['s_b', 'disk-full']]);
    assert.equal(await h.reopen().read('s_b'), goodCopy, 'the last file of the chat is untouched');
    assert.ok(await h.reopen().read('s_n'), 'the other chats are still saved');
    assert.deepEqual(writer.unsaved().map((s) => s.id), ['s_b']);
    assert.equal(JSON.parse(exportSessions(writer.unsaved()))[0].messages.length, 5, 'the unsaved chat is complete');
    // room is made; the retry saves the chat without being asked again
    full = false;
    for (let i = 0; i < 200 && writer.unsaved().length; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(writer.unsaved().length, 0, 'saved by itself');
    assert.equal(results.at(-1).ok, true);
    assert.equal(JSON.parse(await h.reopen().read('s_b')).session.messages.length, 5);
  } finally { h.done(); }
});

test('a refused write (no permission) is reported as permission; a host that is away is reported as offline and caught up when it is back', async () => {
  let denied = true;
  const h = host({ ...realIo, async writeFile(path, data) { if (denied) throw Object.assign(new Error('access denied'), { code: 'EACCES' }); return realIo.writeFile(path, data); } });
  try {
    const results = [];
    const writer = writerOn(h, { onResult: (r) => results.push(r), retryMs: 5 });
    writer.schedule([chat('s_p', 1, 5)]); await writer.flush();
    assert.equal(results.at(-1).failed[0].reason, 'permission');
    denied = false; h.state.offline = true;
    for (let i = 0; i < 100 && results.length < 3; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(results.at(-1).failed[0].reason, 'offline', 'a host that does not answer is not a disk problem');
    h.state.offline = false;
    for (let i = 0; i < 200 && writer.unsaved().length; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(writer.unsaved().length, 0);
    assert.equal(h.reopen().list().chats.length, 1);
  } finally { h.done(); }
});

test('a chat removed from the list is removed on the host; chats this writer never saw are not; nothing is saved before the writer is enabled', async () => {
  const h = host();
  try {
    await h.store.save('s_other_window', JSON.stringify(chat('s_other_window', 1, 5)));
    const a = chat('s_a', 1, 5), b = chat('s_b', 1, 5);
    const writer = writerOn(h, { enabled: false });
    writer.schedule([a, b]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id), ['s_other_window'], 'off: nothing is sent');
    writer.enable(); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b', 's_other_window']);
    writer.schedule([a]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_other_window']);
    writer.schedule([]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id), ['s_other_window'], 'an empty list removes the chats this window had, not the other window\'s');
  } finally { h.done(); }
});

/* The move from the browser's storage */
function browserWith({ legacy = [], perChat = [], order = [] } = {}) {
  const storage = fakeStorage();
  if (legacy.length) storage.setItem(LEGACY_SESSIONS_KEY, JSON.stringify(legacy));
  for (const c of perChat) storage.setItem(`${SESSION_KEY_PREFIX}${c.id}`, JSON.stringify(c));
  if (order.length) storage.setItem(SESSION_INDEX_KEY, JSON.stringify({ v: 2, ids: order }));
  return storage;
}
const snapshot = (storage) => JSON.stringify([...storage.map].sort());

test('the browser\'s chats move to the host from both old layouts (the 0.2.10 list and the per-chat entries), once, and the browser copy is left as it is', async () => {
  const h = host();
  try {
    const legacyOnly = chat('s_old', 12, 140_000), both = chat('s_both', 3, 100, { title: 'old list' });
    const bothNewer = chat('s_both', 5, 100, { title: 'per-chat entry' }), perChatOnly = chat('s_new', 2, 100);
    const browser = browserWith({ legacy: [legacyOnly, both], perChat: [bothNewer, perChatOnly], order: ['s_new', 's_both'] });
    const before = snapshot(browser);
    const read = readBrowserSessions(browser);
    assert.deepEqual(read.sessions.map((s) => s.id), ['s_new', 's_both', 's_old']);
    assert.equal(read.sessions.find((s) => s.id === 's_both').title, 'per-chat entry', 'the per-chat entry wins where a chat is in both');
    const result = await hydrateChats({ transport: h.transport, browser, current: read.sessions });
    assert.equal(result.moved, 3);
    assert.equal(result.failed.length, 0);
    assert.equal(browser.getItem(HOST_FLAG_KEY), '1');
    const onHost = Object.fromEntries((await fromHost(h)).map((s) => [s.id, s]));
    assert.equal(JSON.stringify(onHost.s_old), JSON.stringify(legacyOnly), 'the big chat arrived whole');
    assert.equal(onHost.s_both.title, 'per-chat entry');
    assert.deepEqual(result.sessions.map((s) => s.id).sort(), ['s_both', 's_new', 's_old']);
    const after = new Map(browser.map); after.delete(HOST_FLAG_KEY);
    assert.equal(JSON.stringify([...after].sort()), before, 'the browser copy is untouched (it stays as a fallback for one release)');
    // later: the person deletes a chat on the host; the next start does not bring it back from the browser copy
    await h.store.remove('s_old');
    const again = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.equal(again.moved, 0);
    assert.deepEqual(again.sessions.map((s) => s.id).sort(), ['s_both', 's_new']);
  } finally { h.done(); }
});

test('a move that the host refuses (disk full) is not flagged as done, keeps the chats in the page, and is tried again at the next start', async () => {
  let full = true;
  const h = host({ ...realIo, async writeFile(path, data) { if (full && /s_x\.json/.test(path)) throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); return realIo.writeFile(path, data); } });
  try {
    const browser = browserWith({ legacy: [chat('s_x', 3, 50), chat('s_y', 2, 50)] });
    const current = readBrowserSessions(browser).sessions;
    const first = await hydrateChats({ transport: h.transport, browser, current });
    assert.equal(first.failed.length, 1);
    assert.equal(browser.getItem(HOST_FLAG_KEY), null, 'not done');
    assert.deepEqual(first.sessions.map((s) => s.id).sort(), ['s_x', 's_y'], 'the chat the host refused is still shown');
    full = false;
    const second = await hydrateChats({ transport: h.transport, browser, current: first.sessions });
    assert.equal(second.failed.length, 0);
    assert.equal(browser.getItem(HOST_FLAG_KEY), '1');
    assert.deepEqual((await fromHost(h)).map((s) => s.id).sort(), ['s_x', 's_y']);
  } finally { h.done(); }
});

test('a host that is not answering at start leaves the page with what it has and moves nothing', async () => {
  const h = host();
  try {
    h.state.offline = true;
    const browser = browserWith({ legacy: [chat('s_a', 1, 5)] });
    const current = readBrowserSessions(browser).sessions;
    const result = await hydrateChats({ transport: h.transport, browser, current });
    assert.equal(result.offline, true);
    assert.deepEqual(result.sessions, current);
    assert.equal(browser.getItem(HOST_FLAG_KEY), null);
  } finally { h.done(); }
});

test('the last-moment copy: chats the host had not confirmed come back at the next start when newer, and the copy is used up', async () => {
  const h = host();
  try {
    const browser = fakeStorage();
    await saveAll(h, [chat('s_a', 2, 10, { updatedAt: '2026-11-04T10:00:00Z' })]);
    const unsaved = [chat('s_a', 4, 10, { updatedAt: '2026-11-04T10:05:00Z' }), chat('s_b', 1, 10, { updatedAt: '2026-11-04T10:06:00Z' })];
    assert.equal(keepLastMomentCopy(browser, unsaved), true);
    const result = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.deepEqual(result.recovered.sort(), ['s_a', 's_b']);
    assert.equal(result.sessions.find((s) => s.id === 's_a').messages.length, 4);
    assert.equal(browser.getItem(PENDING_KEY), null);
    // an older copy than the host's file is dropped
    keepLastMomentCopy(browser, [chat('s_a', 1, 10, { updatedAt: '2026-11-01T00:00:00Z' })]);
    const older = takeLastMomentCopy(browser, [chat('s_a', 4, 10, { updatedAt: '2026-11-04T10:05:00Z' })], new Map());
    assert.deepEqual(older.ids, []);
    // a copy that does not fit the browser is not an error
    assert.equal(keepLastMomentCopy(fakeStorage(10), unsaved), false);
  } finally { h.done(); }
});

test('two windows on one host: neither removes the other\'s chats; the same chat saved from an older copy keeps the displaced version on the host', async () => {
  const h = host();
  try {
    const a = createSessionWriter({ transport: h.transport });
    const b = createSessionWriter({ transport: h.transport });
    const chatA = chat('s_a', 2, 10), chatB = chat('s_b', 2, 10);
    a.schedule([chatA]); await a.flush();
    b.schedule([chatB]); await b.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b']);
    // window B opens chat A (rev 1) and keeps its copy; window A then saves a longer chat A, then B saves from its older copy
    const opened = await h.transport.get('s_a');
    b.adopt(opened.session, opened.rev);
    const longer = chat('s_a', 6, 10);
    a.schedule([longer, chatB]); await a.flush();
    b.schedule([{ ...opened.session, title: 'edited in window B' }, chatB]); const r = await b.flush();
    assert.equal(r.ok, true);
    assert.equal(JSON.parse(await h.reopen().read('s_a')).session.title, 'edited in window B');
    const kept = await import('node:fs').then((fs) => fs.readdirSync(join(h.dir, 'chats', 'conflicts')));
    assert.equal(kept.length, 1, 'window A\'s version is kept on the host');
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b']);
  } finally { h.done(); }
});

/* End to end through the real store: a 1,500-token streamed answer, the host's files, a restart. */
test('a streamed answer of 1,500 tokens is a handful of saves to the host, the final text is on disk, and a restart brings it back', async () => {
  const h = host();
  const fake = installFakeHostFetch(h.store);
  try {
    globalThis.window ??= globalThis;
    globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
    const memory = new Map();
    globalThis.localStorage = {
      get length() { return memory.size; }, key: (i) => [...memory.keys()][i] ?? null,
      getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: (k) => memory.delete(k),
    };
    globalThis.navigator ??= { language: 'en' };
    globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
    const TOKENS = 1_500;
    const mockClient = {
      name: 'mock-client',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error {}
            const reject = async () => { throw new Error('offline'); };
            export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
            export function onEvent() { return () => {}; }
            export async function streamPost(path, body, onFrame) {
              onFrame({ type: 'start', model: 'm', contextMax: 8192, requestId: 'r1' });
              for (let i = 0; i < ${TOKENS}; i++) onFrame({ type: 'delta', text: 'word ' });
              onFrame({ type: 'done', tokensIn: 10, tokensOut: ${TOKENS}, durationMs: 100, usageSource: 'reported' });
            }`,
        }));
      },
    };
    const store = await bundle('../src/lib/store.ts', [mockClient]);
    await store.loadChatsFromHost();   // the first read of the host's chats (bootstrap does this first; here the rest of it is mocked away)
    const before = fake.calls.filter((c) => c.method === 'PUT').length;
    await store.sendMessage('Write a long answer');
    await store.flushSessions();
    const puts = fake.calls.filter((c) => c.method === 'PUT').length - before;
    assert.ok(puts >= 1 && puts <= 6, `a 1,500-token answer sent the chat ${puts} times`);
    assert.ok(fake.calls.filter((c) => c.method === 'PUT').every((c) => c.headers['x-strata-client'] && c.headers['x-strata-window']), 'every save names the page and the window');
    const saved = (await fromHost(h)).find((s) => s.messages.some((m) => m.role === 'assistant'));
    const answer = saved.messages.find((m) => m.role === 'assistant');
    assert.ok(answer.content.length >= TOKENS * 5 - 10, 'the finished answer is what is on disk');
    assert.equal(answer.streaming, false);
    assert.equal([...memory.keys()].filter((k) => k.startsWith('strata.session')).length, 0, 'nothing is written to the browser storage any more');
  } finally { fake.restore(); h.done(); }
});

// #5923: a reply streamed into a big chat rewrote the whole chat once a second (about 1 MB/s for a 1 MB chat, growing with the chat).
// The wait before a scheduled save now grows with the size of the chats that changed; small chats still save within a second, and a
// turn's end (flush) saves at once.
const countingTransport = () => { const t = { bytes: 0, puts: 0, rev: 0 }; t.put = async (id, text) => { t.bytes += text.length; t.puts++; t.last = text; return { rev: ++t.rev }; }; t.remove = async () => {}; return t; };
async function streamFor(t, writer, base, seconds) {
  let s = base;
  for (let ms = 0; ms < seconds * 1000; ms += 100) {
    s = { ...s, messages: [...s.messages.slice(0, -1), { ...s.messages.at(-1), content: s.messages.at(-1).content + 'tok ' }] };
    writer.schedule([s]);
    t.mock.timers.tick(100);
    for (let i = 0; i < 3; i++) await new Promise(r => setImmediate(r));
  }
  return s;
}

test('#5923: a reply streamed for a minute into a 1 MB chat writes about 12 MB (a save at least every 5 s), not 60; a small chat still saves within a second; the turn end saves at once', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const big = chat('big', 20, 50_000);
  const tr1 = countingTransport();
  const w1 = createSessionWriter({ transport: tr1 });
  w1.adopt(big, 1);
  const last = await streamFor(t, w1, big, 60);
  const size = serializeSession(big).length;
  assert.ok(size > 1_000_000, String(size));
  assert.ok(tr1.bytes <= 13 * size, `a minute of streaming wrote ${(tr1.bytes / 1e6).toFixed(1)} MB for a ${(size / 1e6).toFixed(1)} MB chat (${tr1.puts} saves)`);
  assert.ok(tr1.puts >= 11, `saved at least every 5 s while the reply streams (${tr1.puts} saves)`);
  t.diagnostic(`one minute: ${tr1.puts} saves, ${(tr1.bytes / 1e6).toFixed(1)} MB for a ${(size / 1e6).toFixed(2)} MB chat`);
  const end = { ...last, messages: [...last.messages.slice(0, -1), { ...last.messages.at(-1), content: last.messages.at(-1).content + 'done.' }] };
  w1.schedule([end]);
  await w1.flush();
  assert.equal(JSON.parse(tr1.last).messages.at(-1).content, end.messages.at(-1).content, 'the turn end saves the newest state at once');

  const small = chat('small', 4, 200);
  const tr2 = countingTransport();
  const w2 = createSessionWriter({ transport: tr2 });
  w2.adopt(small, 1);
  await streamFor(t, w2, small, 3);
  assert.ok(tr2.puts >= 2, `a small chat saves about once a second (${tr2.puts} saves in 3 s)`);
});

test('#7435: 15-30s streaming checkpoints pass durable:false and turn-end flush upgrades to durable:true', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const big = chat('big7435', 20, 50_000);
  const calls = [];
  const transport = {
    rev: 0,
    async put(id, text, baseRev, opts) {
      calls.push({ id, bytes: text.length, durable: opts?.durable !== false });
      return { rev: ++this.rev, conflict: false };
    },
    async remove() {},
  };
  const writer = createSessionWriter({ transport, delayMs: 15_000, maxDelayMs: 30_000 });
  writer.adopt(big, 1);
  const last = await streamFor(t, writer, big, 60);
  assert.ok(calls.length <= 4, `60s of streaming produced ${calls.length} checkpoints (expected <= 4)`);
  assert.ok(calls.length >= 1, 'at least one checkpoint fired');
  assert.ok(calls.every(c => c.durable === false), 'all scheduled checkpoints use durable:false');
  writer.schedule([{ ...last, messages: [...last.messages.slice(0, -1), { ...last.messages.at(-1), content: last.messages.at(-1).content + 'done.', streaming: false }] }]);
  await writer.flush();
  assert.equal(calls.at(-1).durable, true, 'turn-end flush persists durably');
});

test('prepare: a scheduled save writes the list as it is when the save runs, and isScheduled reports the waiting timer', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const base = chat('prep', 2, 10);
  let live = 'first';
  const seen = [];
  const tr = countingTransport();
  const writer = createSessionWriter({
    transport: tr, delayMs: 15_000, maxDelayMs: 30_000,
    prepare: (list) => { seen.push(list); return list.map(s => ({ ...s, messages: [...s.messages.slice(0, -1), { ...s.messages.at(-1), content: live }] })); },
  });
  writer.adopt(base, 1);
  assert.equal(writer.isScheduled(), false);
  writer.schedule([base]);
  assert.equal(writer.isScheduled(), true);
  live = 'newest';   // changed after the schedule, before the save runs
  t.mock.timers.tick(15_000);
  for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r));
  assert.equal(writer.isScheduled(), false);
  assert.equal(tr.puts, 1);
  assert.equal(JSON.parse(tr.last).messages.at(-1).content, 'newest', 'the save holds the text from when it ran, not when it was scheduled');
  assert.equal(seen[0][0], base, 'prepare gets the scheduled list itself');
  assert.equal(base.messages.at(-1).content.startsWith('prep:1:'), true, 'prepare must not change the scheduled list');
  // The same prepared text again is the same content: no second write.
  writer.schedule([base]);
  t.mock.timers.tick(15_000);
  for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r));
  assert.equal(tr.puts, 1);
});

/** A host in memory that records each write and removal; `gate` can hold a write until the test lets it land. */
function memoryHost() {
  const files = new Map();   // id -> { rev, session }
  const ops = [];
  const removeRevs = [];   // [id, baseRev] of each removal the writer asked for
  let gate = null;
  let removeGate = null;
  let failNext = null;
  const durables = [];   // [id, durable] of each write
  return {
    files, ops, removeRevs, durables,
    hold(id) { let open; const p = new Promise(r => { open = r; }); gate = { id, p, open }; return gate; },
    /** Hold a removal: it reaches the host (and removes the file) only when the test lets it. */
    holdRemove(id) { let open; const p = new Promise(r => { open = r; }); removeGate = { id, p, open }; return removeGate; },
    failOnce(id) { failNext = id; },
    /** Another window saves or removes a chat: the host changes, nothing of this writer is involved. */
    remoteSave(session) { const rev = (files.get(session.id)?.rev ?? 0) + 1; files.set(session.id, { rev, session }); return rev; },
    remoteRemove(id) { files.delete(id); },
    transport: {
      async put(id, text, baseRev, opts) {
        ops.push(['put', id, baseRev]);
        durables.push([id, opts?.durable !== false]);
        if (failNext === id) { failNext = null; throw Object.assign(new TransportError('The disk is full.', 507, 'disk-full')); }
        if (gate && gate.id === id) { const g = gate; gate = null; await g.p; }
        const rev = (files.get(id)?.rev ?? 0) + 1;
        files.set(id, { rev, session: JSON.parse(text) });
        return { rev, conflict: false };
      },
      async remove(id, baseRev = null) {
        ops.push(['remove', id]);
        removeRevs.push([id, baseRev]);
        if (removeGate && removeGate.id === id) { const g = removeGate; removeGate = null; await g.p; }
        const current = files.get(id);
        if (current && baseRev !== null && baseRev !== undefined && Number(baseRev) !== current.rev) {
          throw new TransportError('This chat changed in another window.', 409, 'stale-rev');
        }
        files.delete(id);
      },
    },
  };
}
const turns = async (n = 10) => { for (let i = 0; i < n; i++) await new Promise(r => setImmediate(r)); };

test('takeRemote: a scheduled save neither removes a chat made in another window nor writes an older copy over one changed or removed there; the deadline stays', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
  const a = chat('s_a', 2, 10), b = chat('s_b', 2, 10), c = chat('s_c', 2, 10);
  for (const s of [a, b, c]) writer.adopt(s, h.remoteSave(s));
  const mine = { ...a, title: 'renamed here' };   // a change of this window, scheduled
  writer.schedule([mine, b, c]);
  t.mock.timers.tick(10_000);
  // Meanwhile, in another window: a new chat, a change to b, and c removed.
  const d = chat('s_d', 1, 10);
  writer.adopt(d, h.remoteSave(d)); writer.takeRemote(d.id, d);
  const b2 = { ...b, title: 'changed there', messages: [...b.messages, { id: 'b-x', role: 'user', content: 'there' }] };
  writer.adopt(b2, h.remoteSave(b2)); writer.takeRemote(b2.id, b2);
  h.remoteRemove(c.id); writer.forget(c.id); writer.takeRemote(c.id, null);
  assert.equal(writer.isScheduled(), true);
  await turns();
  assert.deepEqual(h.ops, [], 'taking another window\'s change writes nothing by itself');
  t.mock.timers.tick(4_999);
  await turns();
  assert.deepEqual(h.ops, [], 'the deadline is not moved earlier');
  t.mock.timers.tick(1);
  await turns();
  assert.deepEqual(h.ops, [['put', 's_a', 1]], 'the save goes when it was due (not re-armed), with this window\'s change only');
  assert.equal(h.files.get('s_a').session.title, 'renamed here', 'the page\'s own change is written');
  assert.equal(h.files.get('s_b').session.title, 'changed there');
  assert.equal(h.files.get('s_b').session.messages.length, 3);
  assert.ok(h.files.has('s_d'), 'the new chat is not removed');
  assert.equal(h.files.has('s_c'), false, 'the removed chat is not written back');
  assert.deepEqual(writer.notOnHost(), []);
});

test('takeRemote: a save tried again after a failure uses the other window\'s state, not the list of the failed pass', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000, retryMs: 8_000 });
  const a = chat('s_a', 2, 10), b = chat('s_b', 2, 10), c = chat('s_c', 2, 10);
  for (const s of [a, b, c]) writer.adopt(s, h.remoteSave(s));
  const mine = { ...a, title: 'renamed here' };
  h.failOnce('s_a');
  writer.schedule([mine, b, c]);
  t.mock.timers.tick(15_000);
  await turns();
  assert.deepEqual(writer.unsaved().map(s => s.id), ['s_a']);
  // Before the retry: another window makes d, changes b and removes c.
  const d = chat('s_d', 1, 10);
  writer.adopt(d, h.remoteSave(d)); writer.takeRemote(d.id, d);
  const b2 = { ...b, title: 'changed there' };
  writer.adopt(b2, h.remoteSave(b2)); writer.takeRemote(b2.id, b2);
  h.remoteRemove(c.id); writer.forget(c.id); writer.takeRemote(c.id, null);
  h.ops.length = 0;
  t.mock.timers.tick(8_000);
  await turns();
  assert.deepEqual(h.ops, [['put', 's_a', 1]], 'only the failed chat is written again');
  assert.equal(h.files.get('s_a').session.title, 'renamed here');
  assert.equal(h.files.get('s_b').session.title, 'changed there');
  assert.ok(h.files.has('s_d'));
  assert.equal(h.files.has('s_c'), false);
  assert.deepEqual(writer.unsaved(), []);
  // A flush with nothing new (the page going away) uses the same fresh list.
  await writer.flush();
  assert.deepEqual(h.ops, [['put', 's_a', 1]]);
});

test('takeRemote: a pass already writing leaves a chat another window changed meanwhile; an older copy that lands after it is put right at once', async () => {
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport });
  const a = chat('s_a', 2, 10), b = chat('s_b', 2, 10), c = chat('s_c', 2, 10), e = chat('s_e', 2, 10);
  for (const s of [a, b, c, e]) writer.adopt(s, h.remoteSave(s));
  // 1) The pass is busy with a when b changes and c is removed elsewhere: it must not reach b or c with its older list.
  const a1 = { ...a, title: 'a here' }, b1 = { ...b, title: 'b here' }, c1 = { ...c, title: 'c here' };
  const gateA = h.hold('s_a');
  writer.schedule([a1, b1, c1, e]);
  const run = writer.flush();
  await turns();
  const b2 = { ...b, title: 'b there' };
  writer.adopt(b2, h.remoteSave(b2)); writer.takeRemote(b2.id, b2);
  h.remoteRemove(c.id); writer.forget(c.id); writer.takeRemote(c.id, null);
  gateA.open();
  await run;
  assert.deepEqual(h.ops.map(o => o.slice(0, 2)), [['put', 's_a']]);
  assert.equal(h.files.get('s_b').session.title, 'b there');
  assert.equal(h.files.has('s_c'), false);
  // 2) This window's older copy of e is on its way when e changes elsewhere, and lands after it: e is written back to the other window's state.
  h.ops.length = 0;
  const e1 = { ...e, title: 'e here (older list)' };
  const gateE = h.hold('s_e');
  writer.schedule([a1, b2, e1]);
  const run2 = writer.flush();
  await turns();
  const e2 = { ...e, title: 'e there' };
  writer.adopt(e2, h.remoteSave(e2)); writer.takeRemote(e2.id, e2);   // rev 2 on the host; the held write will be rev 3
  gateE.open();
  await run2;
  assert.equal(h.files.get('s_e').session.title, 'e there', 'the other window\'s change is what the host keeps');
  assert.deepEqual(h.ops.map(o => o.slice(0, 2)), [['put', 's_e'], ['put', 's_e']]);
  assert.equal(writer.dirty(e2), false);
  assert.equal(writer.rev('s_e'), 4);
});

test('isScheduled: a timer whose list a running pass already wrote waits for nothing, so the next change schedules a save of its own', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
  const a = chat('s_a', 2, 10), b = chat('s_b', 2, 10);
  for (const s of [a, b]) writer.adopt(s, h.remoteSave(s));
  // A rename of b is being written (held) when a streams: its checkpoint is scheduled while that pass runs.
  const b1 = { ...b, title: 'renamed' };
  const gateB = h.hold('s_b');
  writer.schedule([a, b1]);
  const run = writer.flush();
  await turns();
  const early = { ...a, title: 'early' };
  writer.schedule([early, b1]);
  assert.equal(writer.isScheduled(), true, 'a list waits for its timer');
  gateB.open();
  await run;   // the running save writes the waiting list as soon as it ends
  assert.equal(h.files.get('s_a').session.title, 'early');
  assert.equal(writer.isScheduled(), false, 'the timer is still set, but its list was written: nothing waits for it');
  // The next change: a caller that trusts isScheduled() now schedules it, and the save goes.
  const late = { ...a, title: 'early late' };
  if (!writer.isScheduled()) writer.schedule([late, b1]);
  assert.equal(writer.isScheduled(), true);
  t.mock.timers.tick(61_000);
  await turns();
  assert.equal(h.files.get('s_a').session.title, 'early late', 'the change after the drained pass is on the host');
  assert.equal(writer.isScheduled(), false);
  assert.deepEqual(writer.notOnHost(), []);
});

test('takeRemote: a removal on its way when another window saved a newer copy is refused by the host, so the newer copy is never deleted', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
  const a = chat('s_a', 2, 10), x = chat('s_x', 2, 10);
  for (const s of [a, x]) writer.adopt(s, h.remoteSave(s));
  // This window removes x (a streaming checkpoint, not durable); the removal is held.
  const gateX = h.holdRemove('s_x');
  writer.schedule([a]);
  const run = writer.flush({ durable: false });
  await turns();
  assert.deepEqual(h.ops, [['remove', 's_x']]);
  assert.deepEqual(h.removeRevs, [['s_x', 1]], 'the removal names the revision this page last saw');
  // Another window saves a newer x before the removal lands; this page takes it back.
  const x2 = { ...x, title: 'newer there', messages: [...x.messages, { id: 'x-n', role: 'user', content: 'keep' }] };
  writer.adopt(x2, h.remoteSave(x2)); writer.takeRemote(x2.id, x2);
  gateX.open();
  await run;
  assert.equal(h.files.get('s_x')?.session.title, 'newer there', 'the host keeps the newer copy instead of deleting it');
  assert.equal(h.files.get('s_x').session.messages.length, 3);
  assert.deepEqual(h.ops, [['remove', 's_x']], 'the refused removal writes nothing back over the newer copy');
  assert.equal(writer.rev('s_x'), h.files.get('s_x').rev);
  assert.equal(writer.dirty(x2), false);
  assert.deepEqual(writer.notOnHost(), []);
  // No loop: nothing more is written, now or later.
  await writer.flush();
  t.mock.timers.tick(61_000);
  await turns();
  assert.deepEqual(h.ops, [['remove', 's_x']]);
  // An explicit delete after this page has the newer copy still goes through, against that copy's revision.
  writer.schedule([a]);
  assert.equal((await writer.flush()).ok, true);
  assert.equal(h.files.has('s_x'), false);
  assert.deepEqual(h.removeRevs.at(-1), ['s_x', 2]);
  // A removal on its way when another window removes the chat too stays removed.
  h.ops.length = 0;
  const gateA = h.holdRemove('s_a');
  writer.schedule([]);
  const run2 = writer.flush();
  await turns();
  h.remoteRemove('s_a'); writer.forget('s_a'); writer.takeRemote('s_a', null);
  gateA.open();
  await run2;
  assert.equal(h.files.has('s_a'), false);
  assert.deepEqual(h.ops, [['remove', 's_a']]);
});

for (const variant of ['loaded', 'changed there again']) {
  test(`takeRemote: a chat removed here that a reconnect brings back as a stub and that is then ${variant} keeps the host's newer copy; a later explicit delete removes it`, async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const h = memoryHost();
    const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
    const a = chat('s_a', 2, 10), x = chat('s_x', 2, 10);
    for (const s of [a, x]) writer.adopt(s, h.remoteSave(s));
    // This window removes x; the removal is held.
    const gateX = h.holdRemove('s_x');
    writer.schedule([a]);
    const run = writer.flush();
    await turns();
    assert.deepEqual(h.ops, [['remove', 's_x']]);
    // Another window saves a newer x; the reconnect brings it back here as a stub (the index's revision, no messages).
    const x2 = { ...x, title: 'newer there', messages: [...x.messages, { id: 'x-n', role: 'user', content: 'keep' }] };
    writer.registerStub('s_x', h.remoteSave(x2));
    // A save of a waits (a preference change, a streaming checkpoint): its list holds the empty stub of x.
    const a2 = { ...a, title: 'a changed here' };
    writer.schedule([a2, { ...x2, messages: [] }]);
    assert.deepEqual(writer.notOnHost().map(s => s.id), ['s_a'], 'the stub is not a last-moment copy');
    // x loads, or another window changes it again: the page shows it whole.
    let shown = x2;
    if (variant === 'changed there again') shown = { ...x2, title: 'newer still', messages: [...x2.messages, { id: 'x-n2', role: 'assistant', content: 'kept too' }] };
    const shownRev = variant === 'loaded' ? h.files.get('s_x').rev : h.remoteSave(shown);
    writer.adopt(shown, shownRev);
    writer.takeRemote('s_x', shown);
    gateX.open();
    await run;
    assert.equal(h.files.get('s_x')?.session.title, shown.title, 'the host has the chat the page shows');
    assert.deepEqual(h.files.get('s_x').session.messages, shown.messages, 'with its whole history');
    assert.equal(h.files.get('s_a').session.title, 'a changed here', 'the waiting change of a is saved too');
    assert.deepEqual(h.ops.filter(([op, id]) => op === 'put' && id === 's_x'), [], 'nothing is written back over the newer copy');
    assert.deepEqual(h.removeRevs, [['s_x', 1]], 'the removal was tried against the revision this page saw');
    assert.equal(writer.dirty(shown), false);
    assert.deepEqual(writer.notOnHost(), []);
    const settled = h.ops.length;
    await writer.flush();
    t.mock.timers.tick(61_000);
    await turns();
    assert.equal(h.ops.length, settled, 'nothing more is written');
    // An explicit delete after the page has that copy still goes through, against that copy's revision.
    writer.schedule([a2]);
    assert.equal((await writer.flush()).ok, true);
    assert.equal(h.files.has('s_x'), false);
    assert.deepEqual(h.removeRevs.at(-1), ['s_x', shownRev]);
  });
}

test('takeRemote: a chat removed here, saved newer elsewhere and brought back as a stub is not deleted while it is unopened; its explicit delete later still goes through', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
  const a = chat('s_a', 2, 10), x = chat('s_x', 2, 10);
  for (const s of [a, x]) writer.adopt(s, h.remoteSave(s));
  // This window removes x; the removal is held.
  const gateX = h.holdRemove('s_x');
  writer.schedule([a]);
  const run = writer.flush();
  await turns();
  assert.deepEqual(h.removeRevs, [['s_x', 1]]);
  // Another window saves a newer x; the reconnect brings it back as a stub, and a save of a then waits.
  const x2 = { ...x, title: 'newer there', messages: [...x.messages, { id: 'x-n', role: 'user', content: 'keep' }] };
  writer.registerStub('s_x', h.remoteSave(x2));
  const a2 = { ...a, title: 'a changed here' };
  writer.schedule([a2, { ...x2, messages: [] }]);
  gateX.open();
  await run;
  assert.equal(h.files.get('s_x')?.session.title, x2.title, 'the host keeps the newer copy, unopened here');
  assert.deepEqual(h.files.get('s_x').session.messages, x2.messages, 'with its whole history');
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), [['remove', 's_x']], 'never written over or deleted');
  assert.equal(writer.isStub('s_x'), true, 'the stub stays protected');
  assert.deepEqual(writer.notOnHost(), [], 'the changes were written; the stub is not a last-moment copy');
  assert.equal(h.files.get('s_a').session.title, 'a changed here');
  // No loop: nothing more is written, now or later.
  const settled = h.ops.length;
  await writer.flush();
  t.mock.timers.tick(61_000);
  await turns();
  assert.equal(h.ops.length, settled);
  // An explicit delete of the stub still goes through, against the revision the reconnect gave it.
  writer.releaseStub('s_x');
  writer.schedule([a2]);
  assert.equal((await writer.flush()).ok, true);
  assert.equal(h.files.has('s_x'), false);
  assert.deepEqual(h.removeRevs.at(-1), ['s_x', 2]);
});

test('takeRemote: a removal refused for a newer copy this page has not heard of yet stops, and keeps the id protected until a reconnect', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000, maxDelayMs: 30_000 });
  const a = chat('s_a', 2, 10), x = chat('s_x', 2, 10);
  for (const s of [a, x]) writer.adopt(s, h.remoteSave(s));
  const gateX = h.holdRemove('s_x');
  writer.schedule([a]);
  const run = writer.flush();
  await turns();
  // Another window saves x while the removal is held, but this page has not been told yet.
  const x2 = { ...x, title: 'newer there', messages: [...x.messages, { id: 'x-n', role: 'user', content: 'keep' }] };
  h.remoteSave(x2);
  gateX.open();
  await run;
  assert.equal(h.files.get('s_x')?.session.title, x2.title, 'the host keeps the newer copy');
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), [['remove', 's_x']], 'the refused removal is not tried again');
  assert.equal(writer.isStub('s_x'), true, 'the id stays protected as a stub until a reconnect brings it in');
  // A later list that still lacks it writes nothing for it and does not delete it again.
  writer.schedule([{ ...a, title: 'a later' }]);
  assert.equal((await writer.flush()).ok, true);
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), [['remove', 's_x']]);
  assert.deepEqual(writer.notOnHost().map(s => s.id), [], 'the newer copy is not a last-moment copy of this page');
  assert.equal(h.files.get('s_x').session.messages.length, 3);
  // The reconnect registers the revision it has; an explicit delete of that stub then goes through.
  writer.registerStub('s_x', h.files.get('s_x').rev);
  writer.releaseStub('s_x');
  writer.schedule([{ ...a, title: 'a later' }]);
  assert.equal((await writer.flush()).ok, true);
  assert.equal(h.files.has('s_x'), false);
});

test('takeRemote: a chat still a stub keeps its protection, and a pass under way never writes the stub it was given, even after the chat loads', async () => {
  const h = memoryHost();
  const writer = createSessionWriter({ transport: h.transport, delayMs: 15_000 });
  const a = chat('s_a', 2, 10), x = chat('s_x', 2, 10);
  writer.adopt(a, h.remoteSave(a));
  writer.registerStub('s_x', h.remoteSave(x));
  const stubX = { ...x, messages: [] };
  // Handed the whole chat while it is still a stub here (not adopted): the list keeps it covered, nothing is written for it.
  writer.schedule([{ ...a, title: 'one' }, stubX]);
  writer.takeRemote('s_x', x);
  assert.equal((await writer.flush()).ok, true);
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), [], 'a stub is never written');
  // A pass is writing a list that holds the stub; x loads while it runs.
  const gateA = h.hold('s_a');
  writer.schedule([{ ...a, title: 'two' }, stubX]);
  const run = writer.flush();
  await turns();
  writer.adopt(x, h.files.get('s_x').rev);
  writer.takeRemote('s_x', x);
  gateA.open();
  assert.equal((await run).ok, true);
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), [], 'the pass under way does not write the empty stub, and x is already on the host');
  assert.equal(h.files.get('s_x').session.messages.length, 2);
  assert.equal(h.files.get('s_a').session.title, 'two');
  assert.deepEqual(writer.notOnHost(), []);
  // A refused save tried again holds the loaded chat: still nothing to write for it.
  h.failOnce('s_a');
  writer.schedule([{ ...a, title: 'three' }, x]);
  assert.equal((await writer.flush()).ok, false);
  assert.equal((await writer.flush()).ok, true);
  assert.equal(h.files.get('s_a').session.title, 'three');
  assert.deepEqual(h.ops.filter(([, id]) => id === 's_x'), []);
  // A real change of the loaded chat is written whole.
  writer.schedule([{ ...a, title: 'three' }, { ...x, title: 'x here' }]);
  assert.equal((await writer.flush()).ok, true);
  assert.equal(h.files.get('s_x').session.title, 'x here');
  assert.equal(h.files.get('s_x').session.messages.length, 2);
});
