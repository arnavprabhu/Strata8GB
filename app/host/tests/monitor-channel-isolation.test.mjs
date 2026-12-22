/** Regression tests ensuring 1 Hz monitor updates stay isolated in the dedicated useMonitor channel. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));

function makeClientStub() {
  return `
    export class ApiError extends Error { constructor(status, message) { super(message); this.status = status; } }
    export const api = {
      get: async (path) => {
        if (path === '/api/setup') return { complete: true, dismissed: false };
        if (path === '/api/models') return { mode: 'real', loaded: null, variants: [] };
        if (path === '/api/engine') return { beginner: { contextLength: '32k' } };
        if (path === '/api/serving') return { requests: [], stats: {} };
        if (path === '/api/workspaces') return { workspaces: [{ id: 'w1', name: 'Default', path: '/tmp' }] };
        if (path === '/api/chats') return { sessions: [] };
        return null;
      },
      post: async () => ({}),
      del: async () => ({}),
      put: async () => ({}),
    };
    export const onEvent = (cb) => {
      globalThis.__testEmitSseEvent = cb;
      return () => { if (globalThis.__testEmitSseEvent === cb) globalThis.__testEmitSseEvent = null; };
    };
    export async function streamPost() {}
  `;
}

function makeReactStub() {
  return `
    export const useSyncExternalStore = (subscribe, get) => {
      if (typeof globalThis.__captureSubscribe === 'function') globalThis.__captureSubscribe(subscribe, get);
      return get();
    };
    export const useEffect = () => {};
    export const useState = value => [value, () => {}];
    export const useRef = value => ({ current: value });
  `;
}

let freshStores = 0;
async function loadStore() {
  const entry = resolve(root, 'src/lib/store.ts');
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
        b.onResolve({ filter: /^\.\/client$/ }, (args) =>
          args.importer.endsWith('store.ts') ? { path: 'client', namespace: 'stub' } : null,
        );
        b.onLoad({ filter: /^react$/, namespace: 'stub' }, () => ({ contents: makeReactStub(), loader: 'js' }));
        b.onLoad({ filter: /^client$/, namespace: 'stub' }, () => ({ contents: makeClientStub(), loader: 'js' }));
      },
    }],
  });
  const text = `${result.outputFiles[0].text}\n// fresh monitor isolation store ${++freshStores}\n`;
  return import(`data:text/javascript;base64,${Buffer.from(text).toString('base64')}`);
}

// Minimal browser globals for store.ts in Node
globalThis.window ??= globalThis;
globalThis.document ??= {
  documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } },
  querySelector: () => null,
  visibilityState: 'visible',
  hasFocus: () => true,
  addEventListener() {},
};
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.navigator ??= { language: 'en' };
globalThis.location ??= { hash: '#/chat', pathname: '/', search: '', href: 'http://localhost/#/chat' };
globalThis.history ??= { pushState() {}, replaceState() {} };

const makeFrame = (t, outputTps = 42, overrides = {}) => ({
  phase: 'generating',
  phaseLabel: 'Generating response',
  variantId: 'qwen',
  prompt: { done: 100, total: 100, pct: 100 },
  outputTps,
  promptTps: 1000,
  queue: { running: 1, waiting: 0 },
  context: { usedTokens: 200, maxTokens: 32768, pct: 0.6 },
  expertCache: { used: 32, total: 64 },
  hardware: { gpuLoad: 80, vramUsedGb: 12, vramTotalGb: 24, ramUsedGb: 16, ramTotalGb: 64, gpuTempC: 65, tempLimitC: 90, diskReadGbs: 0.4 },
  totals: { tokensIn: 100, tokensOut: 50, requests: 1, avgTps: outputTps, since: '2026-01-01T00:00:00Z', ttftMs: 100, cachedTokens: 0, uncachedTokens: 100 },
  latestSample: { t, outputTps, promptTps: 0, gpuLoad: 80, vramUsedGb: 12, ramUsedGb: 16, gpuTempC: 65, diskReadGbs: 0.4 },
  requestsVersion: '1:r1',
  ...overrides,
});

function captureHook(callHook) {
  let subscribe = null;
  let getSnapshot = null;
  globalThis.__captureSubscribe = (sub, get) => { subscribe = sub; getSnapshot = get; };
  const initial = callHook();
  globalThis.__captureSubscribe = null;
  return { subscribe, getSnapshot, initial };
}

test('setMonitorSnapshot and monitor SSE events notify useMonitor subscribers and invoke zero useStore listeners', async () => {
  const store = await loadStore();
  await store.bootstrap();
  assert.equal(typeof globalThis.__testEmitSseEvent, 'function', 'bootstrap must wire onEvent(applyEvent)');

  let storeNotifies = 0;
  let monitorFullNotifies = 0;
  let monitorPhaseNotifies = 0;

  const storeHook = captureHook(() => store.useStore((s) => s.language));
  const wholeStateHook = captureHook(() => store.useStore((s) => s));
  const monitorFullHook = captureHook(() => store.useMonitor());
  const monitorPhaseHook = captureHook(() => store.useMonitor((m) => m?.phase ?? null));

  const unsubStore = storeHook.subscribe(() => { storeNotifies += 1; });
  const unsubWhole = wholeStateHook.subscribe(() => { storeNotifies += 1; });
  const unsubMonitorFull = monitorFullHook.subscribe(() => { monitorFullNotifies += 1; });
  const unsubMonitorPhase = monitorPhaseHook.subscribe(() => { monitorPhaseNotifies += 1; });

  const stateBefore = store.getState();

  // 1. Full snapshot via setMonitorSnapshot
  const reqs = [{ id: 'r1', at: '2026-01-01T00:00:00Z', client: 'Local', endpoint: '/v1/chat', state: 'done', tokensIn: 10, tokensOut: 20, durationMs: 500, model: 'qwen', tps: 42 }];
  store.setMonitorSnapshot(makeFrame(1000, 42, {
    history: [{ t: 1000, outputTps: 42, promptTps: 0, gpuLoad: 80, vramUsedGb: 12, ramUsedGb: 16, gpuTempC: 65, diskReadGbs: 0.4 }],
    requests: reqs,
  }));

  assert.strictEqual(store.getState(), stateBefore, 'setMonitorSnapshot must not replace root state object');
  assert.equal(storeNotifies, 0, 'setMonitorSnapshot must invoke zero useStore listeners');
  assert.equal(monitorFullNotifies, 1, 'setMonitorSnapshot must notify useMonitor() subscribers');
  assert.equal(monitorPhaseNotifies, 1, 'setMonitorSnapshot must notify selector useMonitor(...) subscribers');
  assert.equal(store.getState().monitor?.outputTps, 42);
  assert.equal(monitorFullHook.getSnapshot()?.outputTps, 42);
  assert.equal(monitorPhaseHook.getSnapshot(), 'generating');

  // 2. Compact 1 Hz SSE monitor frames via applyEvent
  for (let i = 1; i <= 5; i++) {
    globalThis.__testEmitSseEvent({ event: 'monitor', data: makeFrame(1000 + i * 1000, 42 + i) });
  }

  assert.strictEqual(store.getState(), stateBefore, 'monitor SSE frames must not replace root state object');
  assert.equal(storeNotifies, 0, 'monitor SSE frames must invoke zero useStore listeners');
  assert.equal(monitorFullNotifies, 6, 'monitor SSE frames must notify useMonitor() subscribers on each frame');
  assert.equal(monitorPhaseNotifies, 6, 'monitor SSE frames must notify selector useMonitor(...) subscribers on each frame');
  assert.equal(store.getState().monitor?.history.length, 6, 'getState().monitor must retain merged ring buffer');
  assert.deepEqual(store.getState().monitor?.requests, reqs, 'getState().monitor must preserve hydrated requests');
  assert.equal(monitorFullHook.getSnapshot()?.outputTps, 47);

  // 3. Unrelated store mutation notifies useStore and invokes zero monitorListeners
  store.setNavOpen(true);
  assert.equal(storeNotifies, 2, 'non-monitor store mutations must still notify useStore listeners');
  assert.equal(monitorFullNotifies, 6, 'non-monitor store mutations must not notify useMonitor subscribers');
  assert.equal(monitorPhaseNotifies, 6, 'non-monitor store mutations must not notify useMonitor subscribers');
  assert.equal(store.getState().monitor?.outputTps, 47, 'subsequent set() must preserve latest state.monitor');

  unsubStore();
  unsubWhole();
  unsubMonitorFull();
  unsubMonitorPhase();
});

test('no source file subscribes to s.monitor via useStore', () => {
  const srcDir = resolve(root, 'src');
  const violations = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir)) {
      const full = join(dir, entry);
      const st = statSync(full);
      if (st.isDirectory()) {
        walk(full);
      } else if (/\.(ts|tsx)$/.test(entry)) {
        const text = readFileSync(full, 'utf8')
          .replace(/\/\*[\s\S]*?\*\//g, '')
          .replace(/\/\/[^\n]*/g, '');
        if (/useStore\([^)]*\.monitor\b/.test(text)) {
          violations.push(full);
        }
      }
    }
  };
  walk(srcDir);
  assert.deepEqual(violations, [], `Found useStore subscriptions reading .monitor (use useMonitor instead): ${violations.join(', ')}`);
});
