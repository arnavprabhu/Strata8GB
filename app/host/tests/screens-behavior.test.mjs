/**
 * Behavioral rendering and DOM-mounting tests for ModelRun.tsx, Monitor.tsx, Serving.tsx, and Tasks.tsx.
 * Renders the real React screen components via esbuild + react-dom/server and mounts TasksScreen in
 * headless Chromium via playwright-core instead of scanning source files with readFileSync.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { findBrowser } from '../server/agent/browser-probe.mjs';

const root = resolve(import.meta.dirname, '..');

function stubFor(file, overrides) {
  const source = readFileSync(resolve(root, 'src/lib', file), 'utf8');
  const names = new Set(
    [...source.matchAll(/export\s+(?:async\s+)?(?:function\*?|const|let|var|class)\s+([A-Za-z_$][\w$]*)/g)].map(m => m[1]),
  );
  for (const m of source.matchAll(/export\s*\{([^}]*)\}/g)) {
    for (const part of m[1].split(',')) names.add(part.split(/\s+as\s+/).pop().trim());
  }
  names.delete('');
  const lines = [...names].filter(n => !(n in overrides)).map(n => `export const ${n} = (...a) => Promise.resolve({});`);
  for (const [n, v] of Object.entries(overrides)) lines.push(`export const ${n} = ${v};`);
  return lines.join('\n');
}

const ssrStubs = {
  native: stubFor('native.ts', {
    useNative: '(sel) => sel ? sel(globalThis.__native) : globalThis.__native',
    nativeState: '() => globalThis.__native',
    nativeSettled: '() => globalThis.__nativeSettled ?? true',
    subscribeNative: '() => () => {}',
    nativeRouting: '() => null',
    selectNativeStructural: 's => s',
    selectNativePhaseStructural: 's => s',
  }),
  store: stubFor('store.ts', {
    useStore: 'sel => sel(globalThis.__store)',
    getState: '() => globalThis.__store',
    useLifecycle: '() => globalThis.__lifecycle ?? { allowed: true, reason: "" }',
  }),
  client: stubFor('client.ts', {
    api: '{ get: () => Promise.resolve({ tasks: [] }), post: () => Promise.resolve({}), patch: () => Promise.resolve({}), del: () => Promise.resolve({}) }',
  }),
  router: stubFor('router.ts', {
    useLocation: '() => globalThis.__location ?? { screen: "tasks", param: null, query: new URLSearchParams() }',
    parseLocation: '(hash = "") => { const clean = String(hash).replace(/^#\\/?/, ""); const [pathPart, qPart] = clean.split("?"); const segs = pathPart.split("/").filter(Boolean); return { screen: segs[0] || "chat", param: segs[1] || null, query: new URLSearchParams(qPart || "") }; }',
    navigate: '() => {}',
  }),
  'kept-state': stubFor('kept-state.ts', {
    useKept: '(key, initial) => [globalThis.__kept?.[key] ?? initial, () => {}]',
  }),
};

let ssrDir;
let ssrMod;

async function loadSsr() {
  if (ssrMod) return ssrMod;
  ssrDir = mkdtempSync(join(tmpdir(), 'strata-screens-ssr-'));
  const stubPlugin = {
    name: 'stubs',
    setup(b) {
      b.onResolve({ filter: /\/lib\/(native|store|client|router|kept-state)$/ }, args => ({
        path: args.path.split('/').pop(),
        namespace: 'stub',
      }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, args => ({
        contents: ssrStubs[args.path],
        loader: 'js',
        resolveDir: root,
      }));
    },
  };
  const out = join(ssrDir, 'screens.cjs');
  await build({
    stdin: {
      contents: `
        export { ModelRunScreen } from ${JSON.stringify(resolve(root, 'src/screens/ModelRun.tsx'))};
        export { MonitorScreen } from ${JSON.stringify(resolve(root, 'src/screens/Monitor.tsx'))};
        export { ServingScreen } from ${JSON.stringify(resolve(root, 'src/screens/Serving.tsx'))};
        export { TasksScreen } from ${JSON.stringify(resolve(root, 'src/screens/Tasks.tsx'))};
        export { renderToString } from 'react-dom/server';
        export { createElement } from 'react';
      `,
      resolveDir: root,
      sourcefile: 'entry.tsx',
      loader: 'tsx',
    },
    bundle: true,
    format: 'cjs',
    platform: 'node',
    outfile: out,
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: [stubPlugin],
    loader: { '.svg': 'dataurl', '.png': 'dataurl', '.css': 'empty' },
  });
  globalThis.window ??= globalThis;
  globalThis.window.location ??= { hash: '' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
  globalThis.sessionStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
  ssrMod = createRequire(import.meta.url)(out);
  return ssrMod;
}

test.after(() => {
  if (ssrDir) rmSync(ssrDir, { recursive: true, force: true });
});

function makeHardware(overrides = {}) {
  return {
    host: { name: 'workstation', platform: 'linux', arch: 'x64' },
    os: 'linux',
    arch: 'x64',
    cpu: { model: 'AMD Ryzen 9 7950X', cores: 16, threads: 32 },
    processors: [{ id: 'cpu0', socket: '0', model: 'AMD Ryzen 9 7950X', cores: 16, threads: 32 }],
    memory: { totalGb: 64, availableGb: 48 },
    accelerator: { backend: 'cuda', unified: false, usableVramGb: 16 },
    gpus: [{ id: 'gpu0', index: 0, name: 'NVIDIA RTX 4080', vendor: 'nvidia', backend: 'cuda', vramGb: 16, unified: false }],
    ...overrides,
  };
}

function makeEngine() {
  return {
    engine: { version: '0.2.28', backend: 'cuda' },
    beginner: { contextLength: '64k' },
    headroom: 'shared',
    expert: [
      { id: 'ctx.length', value: '64K', defaultValue: '64K', type: 'select', options: ['32K', '64K', '128K', '256K'], group: 'Context', label: 'Context length' },
      { id: 'gpu.layers', value: 'Automatic', defaultValue: 'Automatic', type: 'select', options: ['Automatic', 'CPU only'], group: 'GPU', label: 'GPU layers' },
      { id: 'server.parallel', value: 1, defaultValue: 1, type: 'number', group: 'Server', label: 'Parallel' },
      { id: 'mem.mmap', value: true, defaultValue: true, type: 'boolean', group: 'Memory', label: 'Memory map' },
      { id: 'mem.lock', value: false, defaultValue: false, type: 'boolean', group: 'Memory', label: 'Memory lock' },
      { id: 'cpu.threads', value: 12, defaultValue: 12, type: 'number', group: 'CPU', label: 'Threads' },
    ],
  };
}

function makeLibrary(variantOverrides = {}) {
  const variant = {
    id: 'qwen-iq3',
    family: 'Qwen3.8',
    name: 'IQ3_S',
    quant: 'IQ3_S',
    state: 'loaded',
    diskGb: 48.2,
    contextMax: 131072,
    installedAt: '2026-01-01T00:00:00Z',
    ...variantOverrides,
  };
  return {
    mode: 'simulated',
    loaded: variant.state === 'loaded' ? variant.id : null,
    disk: { modelsDir: '/tmp/models', freeGb: 200 },
    variants: [variant],
  };
}

function makeMonitor(overrides = {}) {
  return {
    phase: 'generating',
    phaseLabel: 'Generating response',
    outputTps: 42.5,
    promptTps: 310,
    telemetry: { throughput: 'engine', context: 'reported' },
    prompt: { done: 1024, total: 1024, pct: 100 },
    generation: { done: 128, total: 512 },
    context: { usedTokens: 4096, maxTokens: 65536 },
    queue: { running: 1, waiting: 0 },
    expertCache: { source: 'engine', used: 24, total: 64, memoryGb: 6.2 },
    hardware: {
      cpuLoad: 34,
      ramUsedGb: 22.4,
      ramTotalGb: 64,
      energyWh: 18.5,
      cpuTempC: 61,
      ssdTempC: 42,
      diskReadGbs: 0.45,
      diskWriteMbs: 12.5,
      gpus: [{
        id: 'gpu0',
        source: 'sensor',
        utilizationPct: 87,
        memoryUsedGb: 11.4,
        memoryTotalGb: 16,
        temperatureC: 68,
        powerW: 215,
        powerLimitW: 320,
        pcieGen: 4,
        pcieGenMax: 4,
        pcieWidth: 16,
        pcieRxMbs: 512.3,
        fanPct: 55,
        clockMhz: 2410,
      }],
    },
    history: [{ t: Date.now() - 3000, outputTps: 40, promptTps: 300, gpuLoad: 85, vramUsedGb: 11.2, gpuTempC: 67, powerW: 210, pcieRxMbs: 500, cpuLoad: 32, diskReadGbs: 0.4 }],
    requests: [{
      id: 'req-1',
      at: '2026-12-12T10:00:00Z',
      state: 'done',
      model: 'qwen-iq3',
      instanceId: 'inst-1',
      tokensIn: 1024,
      cachedTokens: 512,
      tokensOut: 256,
      tps: 42.5,
      promptTps: 310,
      hitRate: 0.885,
      pcieShare: 0.05,
      durationMs: 6020,
      usageSource: 'reported',
    }],
    totals: { requests: 2, promptMs: 2000, decodeMs: 6000, uncachedTokens: 1024, tokensOut: 256, cachedTokens: 512 },
    conversationCache: { enabled: true, parked: 1, slots: 4, memoryGb: 1.5, budgetGb: 8, parks: 3, restores: 2, evictions: 0, lastEvent: 'restored', lastTokens: 512, lastAt: 1700000000 },
    mcp: { tools: 2, servers: [{ name: 'filesystem', state: 'ready', transport: 'stdio', tools: [{ name: 'read_file', description: 'Read a file' }] }] },
    ...overrides,
  };
}

function makeServing(overrides = {}) {
  return {
    running: true,
    baseUrl: 'http://127.0.0.1:8791/v1',
    localUrl: 'http://127.0.0.1:8791/v1',
    endpoints: { openai: '/chat/completions', anthropic: '/messages', models: '/models' },
    access: { apiKeySet: false, apiKeyHint: '', otherDevices: false },
    sharing: { active: false, url: null },
    tunnel: { status: 'off', url: null },
    mcpTools: [],
    stats: { running: 0, waiting: 0, completed: 0 },
    requests: [],
    ...overrides,
  };
}

// ------------------------------------------------------------------------------------------------ ModelRun.tsx

test('ModelRunScreen renders loading placeholder before native state settles', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__nativeSettled = false;
  globalThis.__store = { connection: 'live', busy: {} };
  globalThis.window.location.hash = '#/models';

  const html = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(html, /role="status"/);
  assert.match(html, /aria-label="Loading…"/);
});

test('ModelRunScreen renders native model view and local model route when native is active', async () => {
  const m = await loadSsr();
  globalThis.__nativeSettled = true;
  globalThis.__native = {
    available: true, repo: '', summary: '', error: null,
    installed: { models: [], data_folder: '', engine: { version: null } },
    hardware: null, instances: [], jobs: [], defaultId: null, fields: [], capabilities: {},
    catalog: { families: [], contexts: [32768] },
  };
  globalThis.__store = { setup: { complete: true, choices: {}, app: { modelsDir: '' } }, hardware: null, busy: {} };

  globalThis.window.location.hash = '#/models';
  const nativeHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.equal(typeof nativeHtml, 'string');
  assert.ok(nativeHtml.length > 0);

  globalThis.window.location.hash = '#/models/local';
  const localHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(localHtml, /local|model|Back/i);
});

test('ModelRunScreen legacy mode renders disconnected/loading fallback when engine or library is missing', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__nativeSettled = true;
  globalThis.window.location.hash = '#/models';

  globalThis.__store = { connection: 'offline', engine: null, library: null, hardware: null, runtime: null, imageModels: null, configDraft: null, busy: {} };
  const offlineHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(offlineHtml, /Connect the engine to configure a model/);

  globalThis.__store = { ...globalThis.__store, connection: 'live' };
  const loadingHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(loadingHtml, /Loading your models and settings/);
});

test('ModelRunScreen legacy mode renders context presets, computer use, download CTA, and local model note', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__nativeSettled = true;
  globalThis.window.location.hash = '#/models';

  globalThis.__store = {
    connection: 'live',
    engine: makeEngine(),
    hardware: makeHardware(),
    library: makeLibrary({ contextMax: 131072, state: 'loaded' }),
    runtime: { mode: 'simulated', revision: 1, instances: [], capabilities: { multipleModels: true, deviceAssignment: true }, memory: { ramGb: 0, budgetGb: 48, reserveGb: 8, devices: [] } },
    imageModels: { selected: 'off', applied: 'off', generationAvailable: true, variants: [] },
    configDraft: null,
    busy: {},
  };
  const loadedHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(loadedHtml, /Conversation context/);
  assert.match(loadedHtml, /Leave room for other apps/);
  assert.match(loadedHtml, /Maximum performance/);
  assert.match(loadedHtml, /Tune model/);
  assert.match(loadedHtml, /Load model/);
  assert.match(loadedHtml, /<button[^>]*disabled=""[^>]*><span>256(?:<!-- -->)?K<\/span><\/button>/, '256K preset disabled when model contextMax is 128K');

  // Uninstalled model shows Download CTA
  globalThis.__store = {
    ...globalThis.__store,
    library: makeLibrary({ state: 'available', installedAt: null }),
  };
  const uninstalledHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(uninstalledHtml, /Download model version/);

  // Local GGUF model renders local architecture note
  globalThis.__store = {
    ...globalThis.__store,
    library: makeLibrary({ local: { path: '/tmp/custom.gguf', architecture: 'qwen3' } }),
  };
  const localHtml = m.renderToString(m.createElement(m.ModelRunScreen));
  assert.match(localHtml, /Local model/);
  assert.match(localHtml, /qwen3/);
  assert.match(localHtml, /Change file/);
});

// ------------------------------------------------------------------------------------------------ Monitor.tsx

test('MonitorScreen renders waiting state when telemetry is not yet available', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__kept = {};
  globalThis.__store = { monitor: null, hardware: null, runtime: null, serving: null, electricityPrice: 0 };

  const html = m.renderToString(m.createElement(m.MonitorScreen));
  assert.match(html, /Waiting for engine telemetry/);
});

test('MonitorScreen renders overview metrics, unified GPU label, detailed view sections, and multi-model table', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__kept = { 'monitor.view': 'overview' };
  const runtimeSingle = {
    mode: 'real',
    instances: [{ id: 'inst-1', family: 'Qwen3.8', name: 'IQ3_S', apiModelId: 'qwen-iq3', gpuIds: ['gpu0'], memory: { context: 65536 }, phase: 'generating', outputTps: 42.5, promptTps: 310, active: 1, queued: 0 }],
  };
  const sampleMonitor = makeMonitor();
  globalThis.__store = {
    monitor: sampleMonitor,
    hardware: makeHardware(),
    runtime: runtimeSingle,
    serving: { requests: sampleMonitor.requests },
    electricityPrice: 0.15,
  };

  const overviewHtml = m.renderToString(m.createElement(m.MonitorScreen));
  assert.match(overviewHtml, /Model state/);
  assert.match(overviewHtml, /Generating/);
  assert.match(overviewHtml, /GPU load/);
  assert.match(overviewHtml, /VRAM/);
  assert.match(overviewHtml, /Context fill/);
  assert.match(overviewHtml, /System RAM/);
  assert.doesNotMatch(overviewHtml, /Recent requests/);
  assert.doesNotMatch(overviewHtml, /Conversation cache/);

  // Unified GPU renders "Shared GPU memory"
  globalThis.__store = {
    ...globalThis.__store,
    hardware: makeHardware({ gpus: [{ id: 'gpu0', index: 0, name: 'Apple M3 Max', vendor: 'apple', backend: 'metal', vramGb: 48, unified: true }] }),
  };
  const unifiedHtml = m.renderToString(m.createElement(m.MonitorScreen));
  assert.match(unifiedHtml, /Shared GPU memory/);

  // Detailed view renders thermal/power/PCIe/requests/cache/MCP sections
  globalThis.__kept = { 'monitor.view': 'detailed' };
  globalThis.__store = {
    ...globalThis.__store,
    hardware: makeHardware(),
    runtime: {
      mode: 'real',
      instances: [
        { id: 'inst-1', family: 'Qwen3.8', name: 'IQ3_S', apiModelId: 'qwen-iq3', gpuIds: ['gpu0'], memory: { context: 65536 }, phase: 'generating', outputTps: 42.5, promptTps: 310, active: 1, queued: 0 },
        { id: 'inst-2', family: 'Swift', name: 'Q4_K', apiModelId: 'swift-q4', gpuIds: [], memory: { context: 32768 }, phase: 'idle', outputTps: 0, promptTps: 0, active: 0, queued: 0 },
      ],
    },
  };
  const detailedHtml = m.renderToString(m.createElement(m.MonitorScreen));
  assert.match(detailedHtml, /Model performance/);
  assert.match(detailedHtml, /GPU temp/);
  assert.match(detailedHtml, /Power/);
  assert.match(detailedHtml, /PCIe/);
  assert.match(detailedHtml, /Disk read/);
  assert.match(detailedHtml, /Energy since start/);
  assert.match(detailedHtml, /Recent requests/);
  assert.match(detailedHtml, /VRAM hit rate/);
  assert.match(detailedHtml, /Conversation cache/);
  assert.match(detailedHtml, /MCP servers/);
  assert.match(detailedHtml, /filesystem/);
  globalThis.__kept = {};
});

// ------------------------------------------------------------------------------------------------ Serving.tsx

test('ServingScreen renders waiting state, single-model access controls, sharing/tunnel URLs, and multi-model requests', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__store = { serving: null, runtime: null, hardware: null };
  assert.match(m.renderToString(m.createElement(m.ServingScreen)), /Waiting for API status/);

  const singleRuntime = {
    mode: 'real',
    defaultId: 'inst-1',
    instances: [{ id: 'inst-1', family: 'Qwen3.8', name: 'IQ3_S', apiModelId: 'qwen-iq3', gpuIds: ['gpu0'], memory: { context: 65536 } }],
  };
  globalThis.__store = { serving: makeServing(), runtime: singleRuntime, hardware: makeHardware() };
  const basicHtml = m.renderToString(m.createElement(m.ServingScreen));
  assert.match(basicHtml, /http:\/\/127\.0\.0\.1:8791\/v1/);
  assert.match(basicHtml, /qwen-iq3/);
  assert.match(basicHtml, /API listening/);
  assert.match(basicHtml, /Model ready/);
  assert.match(basicHtml, /Set key/);
  assert.match(basicHtml, /Create an API key first/);
  assert.match(basicHtml, /No requests yet/);

  // API key set + local sharing two addresses + Cloudflare tunnel + multi-model + requests
  const multiRuntime = {
    mode: 'real',
    defaultId: 'inst-1',
    instances: [
      { id: 'inst-1', family: 'Qwen3.8', name: 'IQ3_S', apiModelId: 'qwen-iq3', gpuIds: ['gpu0'], memory: { context: 65536 } },
      { id: 'inst-2', family: 'Swift', name: 'Q4_K', apiModelId: 'swift-q4', gpuIds: ['gpu0'], memory: { context: 32768 } },
    ],
  };
  globalThis.__store = {
    serving: makeServing({
      access: { apiKeySet: true, apiKeyHint: 'sk-…1234', otherDevices: true },
      sharing: { active: true, url: 'http://192.168.1.42:8792/v1' },
      tunnel: { status: 'connected', url: 'https://demo.trycloudflare.com/v1' },
      stats: { running: 1, waiting: 0, completed: 1 },
      requests: [
        { id: 'req-done', at: '2026-12-12T10:00:00Z', client: 'Claude Code', endpoint: '/v1/messages', model: 'qwen-iq3', instanceId: 'inst-1', state: 'done', tokensIn: 400, tokensOut: 120, durationMs: 2400, usageSource: 'reported' },
        { id: 'req-err', at: '2026-12-12T10:01:00Z', client: 'curl', endpoint: '/v1/chat/completions', model: 'swift-q4', instanceId: 'inst-2', state: 'error', tokensIn: 50, tokensOut: 0, durationMs: 120, usageSource: 'reported' },
      ],
    }),
    runtime: multiRuntime,
    hardware: makeHardware(),
  };
  const richHtml = m.renderToString(m.createElement(m.ServingScreen));
  assert.match(richHtml, /API base URL on this computer/);
  assert.match(richHtml, /Address for other devices/);
  assert.match(richHtml, /http:\/\/192\.168\.1\.42:8792\/v1/);
  assert.match(richHtml, /Shared on local network/);
  assert.match(richHtml, /https:\/\/demo\.trycloudflare\.com\/v1/);
  assert.match(richHtml, /Change key/);
  assert.match(richHtml, /Remove key/);
  assert.match(richHtml, /Available models/);
  assert.match(richHtml, /Claude Code/);
  assert.match(richHtml, /swift-q4/);
});

// ------------------------------------------------------------------------------------------------ Tasks.tsx

test('TasksScreen renders Board and Schedule views according to route query', async () => {
  const m = await loadSsr();
  globalThis.__native = null;
  globalThis.__store = { library: makeLibrary(), hardware: makeHardware() };

  globalThis.__location = { screen: 'tasks', param: null, query: new URLSearchParams() };
  const boardHtml = m.renderToString(m.createElement(m.TasksScreen));
  assert.match(boardHtml, /Tasks/);
  assert.match(boardHtml, /Board/);
  assert.match(boardHtml, /Schedule/);
  assert.match(boardHtml, /New task/);
  assert.doesNotMatch(boardHtml, /Sort tasks/);

  globalThis.__location = { screen: 'tasks', param: null, query: new URLSearchParams('view=schedule') };
  const scheduleHtml = m.renderToString(m.createElement(m.TasksScreen));
  assert.match(scheduleHtml, /Sort tasks/);
  assert.match(scheduleHtml, /Loading tasks/);
});

test('TasksScreen mounts in headless Chromium, loads /api/tasks, filters by search, and toggles schedule view', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const mountDir = mkdtempSync(join(tmpdir(), 'strata-tasks-dom-'));
  const bundleOut = join(mountDir, 'tasks-mount.js');
  const mountStubs = {
    native: stubFor('native.ts', {
      useNative: '() => false',
      nativeState: '() => null',
    }),
    store: stubFor('store.ts', {
      useStore: 'sel => sel({ library: { mode: "real", loaded: "qwen-iq3", variants: [{ id: "qwen-iq3", family: "Qwen3.8", name: "IQ3_S", state: "loaded" }] } })',
    }),
    router: `
      import { useSyncExternalStore } from 'react';
      const listeners = new Set();
      let current = { screen: 'tasks', param: null, query: new URLSearchParams('view=schedule') };
      export function useLocation() {
        return useSyncExternalStore(fn => { listeners.add(fn); return () => listeners.delete(fn); }, () => current);
      }
      export function navigate(screen, param, query) {
        current = { screen, param: param ?? null, query: new URLSearchParams(query || {}) };
        for (const fn of listeners) fn();
      }
      export function parseLocation() { return current; }
    `,
    client: `
      export const api = {
        async get(url) {
          const res = await fetch(url);
          return res.json();
        },
        post: () => Promise.resolve({}),
        patch: () => Promise.resolve({}),
        del: () => Promise.resolve({}),
      };
    `,
  };
  const mountPlugin = {
    name: 'mount-stubs',
    setup(b) {
      b.onResolve({ filter: /\/lib\/(native|store|client|router)$/ }, args => ({
        path: args.path.split('/').pop(),
        namespace: 'stub',
      }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, args => ({
        contents: mountStubs[args.path],
        loader: 'js',
        resolveDir: root,
      }));
    },
  };

  await build({
    stdin: {
      contents: `
        import React from 'react';
        import { createRoot } from 'react-dom/client';
        import { TasksScreen } from ${JSON.stringify(resolve(root, 'src/screens/Tasks.tsx'))};
        createRoot(document.getElementById('root')).render(React.createElement(TasksScreen));
      `,
      resolveDir: root,
      sourcefile: 'mount.tsx',
      loader: 'tsx',
    },
    bundle: true,
    format: 'esm',
    platform: 'browser',
    outfile: bundleOut,
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: [mountPlugin],
    loader: { '.svg': 'dataurl', '.png': 'dataurl', '.css': 'empty' },
  });

  const jsCode = readFileSync(bundleOut, 'utf8');
  const tasksPayload = {
    tasks: [
      { id: 't1', title: 'Daily digest', prompt: 'Summarize unread notes', enabled: true, status: 'idle', schedule: { kind: 'daily', time: '09:00' }, timeZone: 'UTC', nextRunAt: '2026-12-13T09:00:00Z' },
      { id: 't2', title: 'Nightly backup', prompt: 'Check workspace snapshots', enabled: false, status: 'idle', schedule: { kind: 'daily', time: '23:00' }, timeZone: 'UTC', nextRunAt: '2026-12-13T23:00:00Z' },
    ],
  };

  const server = createServer((req, res) => {
    const url = req.url.split('?')[0];
    if (url === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><html><body><div id="root"></div><script type="module" src="/app.js"></script></body></html>');
      return;
    }
    if (url === '/app.js') {
      res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
      res.end(jsCode);
      return;
    }
    if (url === '/api/tasks') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify(tasksPayload));
      return;
    }
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ cards: [], items: [] }));
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const { chromium } = await import('playwright-core');
  const browser = await chromium.launch({
    executablePath: probe.path,
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });

  try {
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('.task-row');

    const titles = await page.locator('.task-row__title-btn').allTextContents();
    assert.deepEqual(titles, ['Daily digest', 'Nightly backup']);

    // Search filters visible task rows live
    await page.getByLabel('Search tasks').fill('backup');
    const filtered = await page.locator('.task-row__title-btn').allTextContents();
    assert.deepEqual(filtered, ['Nightly backup']);

    // Clear search and switch to Board view
    await page.getByLabel('Search tasks').fill('');
    await page.locator('button', { hasText: 'Board' }).click();
    assert.equal(await page.locator('.task-row').count(), 0, 'Schedule list unmounts when switching to Board view');
  } finally {
    await browser.close();
    await new Promise(r => server.close(r));
    rmSync(mountDir, { recursive: true, force: true });
  }
});
