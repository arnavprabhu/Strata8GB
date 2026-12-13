import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { createNativeControl } from '../server/native-control.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { EventHub, EVENT_BACKLOG_MAX } from '../server/util.mjs';
import { finishJob } from './helpers/native-fixture.mjs';

const hostRoot = join(import.meta.dirname, '..');

function makeEngineMetrics({
  time = 1700000000,
  sampleCount = 60,
  requestCount = 200,
  liveState = 'generating',
  tokS = 44.5,
  gpuUtil = 82,
  gpuTemp = 67,
} = {}) {
  const series = (base, step) => Array.from({ length: sampleCount }, (_, i) => Number((base + i * step).toFixed(2)));
  return {
    time,
    engine: { model: 'qwen3.6-35b-a3b-q2_0', max_context: 32768, expert_slots: 48, experts: 64, expert_cache_mib: 8192 },
    live: { state: liveState, phase: liveState === 'idle' ? 'Waiting' : 'Generating response', prompt_read: 500, prompt_total: 500, prompt_tokens: 500, generated: 120, max_tokens: 600, tok_s: tokS, prefill_tok_s_mean: 1200, running: liveState === 'idle' ? 0 : 1, queued: 0 },
    hardware: { gpu_util: gpuUtil, gpu_mem_used: 16 * 1024 ** 3, gpu_mem_total: 24 * 1024 ** 3, gpu_temp: gpuTemp, gpu_power: 240, gpu_power_limit: 450, gpu_pcie_rx_mb: 95, cpu: 22, ram_used: 18 * 1024 ** 3, ram_total: 64 * 1024 ** 3, disk_read_mb: 10, disk_write_mb: 2 },
    history: {
      tok_s: series(40, 0.1),
      prefill_tok_s_mean: series(1100, 2),
      gpu_util: series(50, 0.5),
      gpu_mem_used: series(12 * 1024 ** 3, 1024 ** 2),
      gpu_temp: series(60, 0.1),
      gpu_power: series(200, 1),
      gpu_pcie_rx_mb: series(80, 0.5),
      cpu: series(15, 0.2),
      ram_used: series(16 * 1024 ** 3, 1024 ** 2),
      disk_read_mb: series(5, 0.1),
    },
    requests: Array.from({ length: requestCount }, (_, i) => ({
      id: `req-${requestCount - i}`,
      time: time - i * 5,
      finish: 'stop',
      prompt_tokens: 400 + i,
      reused: 200,
      output_tokens: 100 + i,
      decode_tok_s: 44.5,
      prompt_ms: 250,
      hit_rate: 0.85,
      pcie_share: 0.05,
      duration_s: 3.2,
    })),
    totals: { requests: requestCount, prompt_tokens: 80000, output_tokens: 20000, reused: 40000, since: time - 3600 },
  };
}

function makeNativeFixture({ getMetrics }) {
  const root = mkdtempSync(join(tmpdir(), 'strata-native-slim-'));
  const repo = join(root, 'repo');
  const directory = join(root, 'data');
  const venvBin = process.platform === 'win32' ? '.venv/Scripts' : '.venv/bin';
  const venvPy = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
  for (const rel of ['tools', 'serve', venvBin, 'Strata-data', 'engine/.previous']) mkdirSync(join(repo, rel), { recursive: true });
  mkdirSync(join(root, 'Strata-data'), { recursive: true });
  writeFileSync(join(repo, 'setup.py'), '# setup --rollback-engine\n');
  writeFileSync(join(repo, 'tools/strata_mcp.py'), 'fixture');
  writeFileSync(join(repo, venvPy), 'fixture');
  writeFileSync(join(repo, 'serve/server.py'), `${NATIVE_FIELDS.map(f => f.id).join('\n')}\n/v1/responses\n`);
  writeFileSync(join(repo, 'strata-iq2_xs.json'), JSON.stringify({ model: 'iq2_xs', gpu: 0, args: ['--max-context', '32768'] }));

  const catalog = {
    families: [{
      family: 'qwen',
      title: 'Qwen3.8-Flash-Next',
      about: 'Fixture'.repeat(50),
      images: true,
      sizes: [{ id: 'iq2_xs', model: 'IQ2_XS', download_gb: 68, ram_needed_gb: 48, about: 'Compact', on_this_pc: 'fits', installed: true }],
    }],
    contexts: [32768],
    recommendation: { family: 'qwen', model: 'IQ2_XS', context: 32768 },
  };
  const installed = {
    models: [{ model: 'iq2_xs', config: 'strata-iq2_xs.json', model_name: 'Qwen iq2_xs', context: 32768, images: 'gpu', ready: true, kv: 'int8' }],
    data_folder: join(root, 'Strata-data'),
    engine: { version: 'v0.1.74' },
  };

  const spawnProcess = (command, args) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.exitCode = null;
    child.kill = () => {
      child.exitCode = 0;
      queueMicrotask(() => child.emit('exit', 0));
      return true;
    };
    if (args[0]?.endsWith('strata_mcp.py')) {
      child.stdin = {
        write(line) {
          const msg = JSON.parse(line);
          if (!msg.id) return;
          let result;
          if (msg.method === 'initialize') result = { protocolVersion: '2024-11-05' };
          else if (msg.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_install'].map(name => ({ name })) };
          else if (msg.params.name === 'strata_models') result = { structuredContent: catalog };
          else if (msg.params.name === 'strata_status') result = { structuredContent: { installed, hardware: { ram_gb: 64, gpus: [{ index: 0, name: 'RTX 4090', vram_gb: 24 }] }, running: [], summary: 'ok' } };
          else result = { structuredContent: { summary: 'ok', install: { running: false, exit_code: 0 } } };
          queueMicrotask(() => child.stdout.emit('data', Buffer.from(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result })}\n`)));
        },
      };
    } else if (command === 'git' || args[0] === '-c') {
      queueMicrotask(() => {
        if (command === 'git') child.stdout.emit('data', Buffer.from('v0.1.74\n'));
        child.exitCode = 0;
        child.emit('exit', 0);
      });
    }
    return child;
  };

  const fetcher = async (url) => {
    if (url.includes('/metrics')) return Response.json(getMetrics(url));
    if (url.endsWith('/mcp')) return Response.json({ tools: 1, servers: [{ name: 'files', status: 'ready', tools: [{ name: 'read_file' }] }] });
    return Response.json({ status: 'ok' });
  };

  const fullEvents = [];
  const telemetryEvents = [];
  const control = createNativeControl({
    directory,
    defaultRepo: repo,
    spawnProcess,
    fetcher,
    changed: value => fullEvents.push(value),
    telemetryChanged: value => telemetryEvents.push(value),
  });

  return {
    root,
    repo,
    directory,
    control,
    fullEvents,
    telemetryEvents,
    cleanup: async () => {
      await control.close();
      rmSync(root, { recursive: true, force: true });
    },
  };
}

test('native-control poll() emits slim native-metrics frames under 3 KB omitting static slices, full history, and full requests', async () => {
  let current = makeEngineMetrics({ time: 1700000000, sampleCount: 60, requestCount: 200, tokS: 44.5, gpuUtil: 82 });
  const fx = makeNativeFixture({ getMetrics: () => current });
  try {
    await fx.control.refresh(true);
    const loadJob = fx.control.operation('load', { model: 'iq2_xs', gpus: [0] });
    const done = await finishJob(fx.control, loadJob.id);
    assert.equal(done.state, 'done', done.error);
    await new Promise(r => setTimeout(r, 40));

    // Next active tick with updated live metrics
    fx.fullEvents.length = 0;
    fx.telemetryEvents.length = 0;
    current = makeEngineMetrics({ time: 1700000002, sampleCount: 60, requestCount: 200, tokS: 46.8, gpuUtil: 88 });
    await fx.control.poll();

    assert.equal(fx.fullEvents.length, 0, 'routine telemetry tick must not emit full native snapshot');
    assert.equal(fx.telemetryEvents.length, 1, 'changed metrics tick must emit one compact native-metrics frame');

    const frame = fx.telemetryEvents[0];
    for (const forbidden of ['catalog', 'installed', 'hardware', 'fields', 'jobs', 'capabilities']) {
      assert.equal(forbidden in frame, false, `telemetry frame must omit ${forbidden}`);
    }
    assert.equal(frame.instances.length, 1);
    const inst = frame.instances[0];
    assert.equal('history' in inst.metrics, false, 'telemetry frame must omit full history');
    assert.equal('requests' in inst.metrics, false, 'telemetry frame must omit full requests');
    assert.ok(inst.metrics.latestSample, 'telemetry frame must include latestSample');
    assert.equal(typeof inst.metrics.requestsVersion, 'string');
    assert.equal(inst.metrics.live.tok_s, 46.8);

    const bytes = Buffer.byteLength(JSON.stringify(frame), 'utf8');
    assert.ok(bytes < 3072, `compact 200-request native-metrics frame was ${bytes} B, expected < 3072 B`);

    // Full state() for GET /api/native still contains everything
    const fullState = fx.control.state();
    assert.equal(fullState.instances[0].metrics.requests.length, 200);
    assert.equal(fullState.instances[0].metrics.history.tok_s.length, 60);
    assert.ok(fullState.catalog && fullState.installed && fullState.fields.length > 0);
  } finally {
    await fx.cleanup();
  }
});

test('idle poll() ticks with unchanged metrics emit zero SSE frames and skip jobStore.save() and readFileSync(setup.py)', async () => {
  const baseMetrics = makeEngineMetrics({ time: 1700001000, sampleCount: 60, requestCount: 200, liveState: 'idle', tokS: 0, gpuUtil: 2, gpuTemp: 41 });
  let tickTime = 1700001000;
  const fx = makeNativeFixture({
    getMetrics: () => ({ ...baseMetrics, time: tickTime }),
  });
  try {
    await fx.control.refresh(true);
    const loadJob = fx.control.operation('load', { model: 'iq2_xs', gpus: [0] });
    const done = await finishJob(fx.control, loadJob.id);
    assert.equal(done.state, 'done', done.error);
    await new Promise(r => setTimeout(r, 40));

    // Clear counters and instrument fs calls
    fx.fullEvents.length = 0;
    fx.telemetryEvents.length = 0;
    let jobWrites = 0;
    let setupReads = 0;
    const origWrite = fs.writeFileSync;
    const origRead = fs.readFileSync;
    fs.writeFileSync = function (path, ...args) {
      if (String(path).includes('native-jobs.json')) jobWrites++;
      return origWrite.call(this, path, ...args);
    };
    fs.readFileSync = function (path, ...args) {
      if (String(path).endsWith('setup.py')) setupReads++;
      return origRead.call(this, path, ...args);
    };
    syncBuiltinESMExports();
    try {
      // Even when engine updates time, unchanged live/hardware/totals/phase/sample emits zero frames
      tickTime += 2;
      await fx.control.poll();
      tickTime += 2;
      await fx.control.poll();
    } finally {
      fs.writeFileSync = origWrite;
      fs.readFileSync = origRead;
      syncBuiltinESMExports();
    }

    assert.equal(fx.fullEvents.length, 0, 'idle poll must emit zero full native frames');
    assert.equal(fx.telemetryEvents.length, 0, 'idle poll with unchanged metrics must emit zero native-metrics frames');
    assert.equal(jobWrites, 0, 'idle poll must not invoke jobStore.save()');
    assert.equal(setupReads, 0, 'idle poll must not invoke readFileSync(setup.py)');
  } finally {
    await fx.cleanup();
  }
});

test('EventHub drops superseded native and native-metrics frames when writableNeedDrain is true without disconnecting', () => {
  const hub = new EventHub();
  let writes = 0;
  let destroyed = false;
  const res = Object.assign(new EventEmitter(), {
    writableNeedDrain: true,
    writableLength: EVENT_BACKLOG_MAX + 1024,
    writeHead() {},
    write() { writes++; },
    destroy() { destroyed = true; },
  });
  hub.add(res);
  writes = 0; // ignore ': connected\n\n'

  for (let i = 0; i < 100; i++) {
    hub.send('native', { rev: i, payload: 'x'.repeat(80_000) });
    hub.send('native-metrics', { rev: i, instances: [] });
  }
  assert.equal(writes, 0, 'superseded native and native-metrics frames must be skipped while writableNeedDrain is true');
  assert.equal(destroyed, false, 'slow client receiving only replaceable frames must not be disconnected');
  assert.equal(hub.size, 1);
});

async function loadFrontendNative() {
  const built = await build({
    stdin: {
      contents: `export * from './src/lib/native';`,
      resolveDir: hostRoot,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: [{
      name: 'mock-react-client',
      setup(b) {
        b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'mock-react' }));
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'mock-client' }));
        b.onLoad({ filter: /.*/, namespace: 'mock-react' }, () => ({
          loader: 'js',
          contents: `
            export function useSyncExternalStore(sub, snap) { return snap(); }
            export function useEffect() {}
          `,
        }));
        b.onLoad({ filter: /.*/, namespace: 'mock-client' }, () => ({
          loader: 'js',
          contents: `
            export const getCalls = [];
            export const api = {
              get: async (path) => {
                getCalls.push(path);
                return globalThis.__mockNativeResponse ?? { available: true, repo: '', summary: '', error: null, catalog: null, installed: null, hardware: null, fields: [], instances: [], defaultId: null, jobs: [], capabilities: { updates: false, rollback: false, calibration: false } };
              },
              post: async () => ({}),
            };
          `,
        }));
      },
    }],
  });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-native-fe-'));
  try {
    writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
    return await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

test('frontend native store merges compact deltas, preserves static slice refs, caps history at 60, keeps the HTTP poll with dedupe, and hydrates on requestsVersion mismatch', async () => {
  const mod = await loadFrontendNative();
  const {
    applyNativeEvent,
    applyNativeMetricsEvent,
    mergeNativeTelemetry,
    nativeState,
    nativePollDelay,
    selectNativeStructural,
    instanceRequestsVersion,
  } = mod;

  const catalog = { families: [{ family: 'qwen', title: 'Qwen', about: '', experimental: false, images: true, sizes: [] }], contexts: [32768], recommendation: { family: null, model: null }, context_note: '' };
  const installed = { models: [], data_folder: '/models', engine: { version: '0.1.74' } };
  const hardware = { ram_gb: 64, gpus: [{ index: 0, name: 'RTX 4090', vram_gb: 24, usable: true }] };
  const fields = [{ id: 'context', label: 'Context', group: 'Core', type: 'number' }];
  const jobs = [];
  const capabilities = { updates: true, rollback: false, calibration: false };

  const initialReqs = [{ id: 'req-1', time: 1000, prompt_tokens: 100, output_tokens: 50, decode_tok_s: 40 }];
  const initialTotals = { requests: 1, prompt_tokens: 100, output_tokens: 50 };
  const initialRv = instanceRequestsVersion({ totals: initialTotals, requests: initialReqs });

  const base = {
    rev: 1,
    available: true,
    repo: '/repo',
    summary: 'ready',
    error: null,
    catalog,
    installed,
    hardware,
    fields,
    jobs,
    capabilities,
    defaultId: 'inst-1',
    instances: [{
      id: 'inst-1',
      apiModelId: 'qwen',
      model: 'iq2_xs',
      label: 'Qwen',
      port: 18500,
      gpus: [0],
      status: 'ready',
      phase: 'idle',
      loadedAt: '2026-01-01T00:00:00Z',
      error: null,
      metrics: {
        time: 1000,
        live: { state: 'idle', tok_s: 0 },
        hardware: { gpu_util: 5, gpu_temp: 40 },
        totals: initialTotals,
        engine: { max_context: 32768 },
        history: { tok_s: [10], gpu_util: [5] },
        requests: initialReqs,
        requestsVersion: initialRv,
        mcp: { tools: 1, servers: [{ name: 'files', status: 'ready' }] },
      },
    }],
  };

  applyNativeEvent(base);
  const structBefore = selectNativeStructural(nativeState());

  // Append 65 telemetry samples -> history must cap at 60, static refs preserved, structuralState ref unchanged!
  let cur = nativeState();
  for (let i = 1; i <= 65; i++) {
    const merged = mergeNativeTelemetry(cur, {
      rev: 1 + i,
      defaultId: 'inst-1',
      instances: [{
        id: 'inst-1',
        status: 'ready',
        phase: 'generating',
        error: null,
        metrics: {
          time: 1000 + i * 2,
          live: { state: 'generating', tok_s: 40 + i * 0.1 },
          hardware: { gpu_util: 80, gpu_temp: 65 },
          totals: initialTotals,
          engine: { max_context: 32768 },
          latestSample: { tok_s: 40 + i * 0.1, gpu_util: 80 },
          requestsVersion: initialRv,
        },
      }],
    });
    assert.equal(merged.needsHydration, false);
    cur = merged.next;
  }

  assert.equal(cur.catalog, catalog, 'catalog reference preserved');
  assert.equal(cur.installed, installed, 'installed reference preserved');
  assert.equal(cur.hardware, hardware, 'hardware reference preserved');
  assert.equal(cur.fields, fields, 'fields reference preserved');
  assert.equal(cur.jobs, jobs, 'jobs reference preserved');
  assert.equal(cur.capabilities, capabilities, 'capabilities reference preserved');
  assert.equal(cur.instances[0].metrics.history.tok_s.length, 60, 'history capped at 60 samples');
  assert.equal(cur.instances[0].metrics.history.tok_s[59], 40 + 65 * 0.1);
  assert.equal(cur.instances[0].metrics.mcp.servers[0].name, 'files', 'mcp preserved when omitted from delta');

  // Apply one compact event through applyNativeMetricsEvent and verify structuralState reference does NOT change
  applyNativeMetricsEvent({
    rev: 2,
    defaultId: 'inst-1',
    instances: [{
      id: 'inst-1',
      status: 'ready',
      phase: 'generating',
      error: null,
      metrics: {
        time: 1002,
        live: { state: 'generating', tok_s: 52.3 },
        hardware: { gpu_util: 90, gpu_temp: 68 },
        totals: initialTotals,
        engine: { max_context: 32768 },
        latestSample: { tok_s: 52.3, gpu_util: 90 },
        requestsVersion: initialRv,
      },
    }],
  });
  assert.equal(selectNativeStructural(nativeState()), structBefore, 'selectNativeStructural must return identical ref across live metrics ticks');
  assert.equal(nativeState().instances[0].metrics.live.tok_s, 52.3);

  // Divergent requestsVersion triggers needsHydration
  const diverged = mergeNativeTelemetry(nativeState(), {
    rev: 3,
    defaultId: 'inst-1',
    instances: [{
      id: 'inst-1',
      status: 'ready',
      phase: 'idle',
      error: null,
      metrics: {
        time: 1004,
        live: { state: 'idle', tok_s: 0 },
        totals: { requests: 10, prompt_tokens: 1000, output_tokens: 500 },
        requestsVersion: '10:req-10:1004:10',
      },
    }],
  });
  assert.equal(diverged.needsHydration, true, 'requestsVersion mismatch must trigger full hydration');

  // A full read that brings the same content (the HTTP poll, a 'native' frame) is a fresh object: it wakes no listener and keeps every slice's reference.
  const settledState = nativeState();
  const structSettled = selectNativeStructural(settledState);
  let wakes = 0;
  const stop = mod.subscribeNative(() => { wakes += 1; });
  applyNativeEvent(JSON.parse(JSON.stringify(settledState)));
  assert.equal(wakes, 0, 'an unchanged full read wakes no listener');
  assert.equal(nativeState(), settledState, 'an unchanged full read keeps the state object');
  // A full read that changes only the jobs keeps the other slices' references.
  const withJob = JSON.parse(JSON.stringify(settledState));
  withJob.jobs = [{ id: 'j0', kind: 'install', state: 'done', startedAt: '', summary: 'Done', error: null, result: null }];
  applyNativeEvent(withJob);
  stop();
  assert.equal(wakes, 1, 'a changed full read wakes the listeners once');
  assert.equal(nativeState().catalog, settledState.catalog, 'catalog reference kept across a full read');
  assert.equal(nativeState().installed, settledState.installed, 'installed reference kept across a full read');
  assert.equal(nativeState().instances, settledState.instances, 'instances reference kept across a full read');
  assert.notEqual(selectNativeStructural(nativeState()), structSettled, 'a jobs change is structural');
  assert.equal(nativeState().jobs[0].id, 'j0');

  // The HTTP poll keeps running while SSE is connected (the host re-reads Control only when the page asks); quicker while a job runs
  assert.equal(nativePollDelay(base, false, false), 2500);
  assert.equal(nativePollDelay(base, false, true), 2500, 'HTTP polling continues while SSE is connected: the host re-reads Control only when the page asks');
  const withRunningJob = { ...base, jobs: [{ id: 'j1', kind: 'install', state: 'running', startedAt: '', summary: '', error: null, result: null }] };
  assert.equal(nativePollDelay(withRunningJob, false, true), 1000, 'HTTP polling continues while a job is running');
  assert.equal(nativePollDelay(withRunningJob, true, true), null, 'HTTP polling pauses while hidden');
});

test('ChatModelPicker and ComposerControls selectors do not trigger re-renders when only instance.metrics.live changes', async () => {
  // Verify with a real React render harness (using react + react-dom/client or react-test-renderer-free sync store check)
  // that both ChatModelPicker and ComposerControls use narrow selectors whose snapshot stays Object.is identical
  // across live metrics updates.
  const built = await build({
    stdin: {
      contents: `
        import React from 'react';
        import { renderToStaticMarkup } from 'react-dom/server';
        import { applyNativeEvent, applyNativeMetricsEvent, nativeState } from './src/lib/native';
        import { ChatModelPicker } from './src/components/ChatModelPicker';
        import { ComposerControls } from './src/components/ComposerControls';
        export { React, renderToStaticMarkup, applyNativeEvent, applyNativeMetricsEvent, nativeState, ChatModelPicker, ComposerControls };
      `,
      resolveDir: hostRoot,
      loader: 'tsx',
    },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    jsx: 'automatic',
    logLevel: 'silent',
    loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
    banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
    plugins: [{
      name: 'track-use-sync-external-store',
      setup(b) {
        b.onResolve({ filter: /\.\/DictationControl$/ }, () => ({ path: 'dictation-stub', namespace: 'dictation-stub' }));
        b.onLoad({ filter: /.*/, namespace: 'dictation-stub' }, () => ({ contents: 'export function DictationControl() { return null; }', loader: 'js' }));
        // Intercept useNative calls in ChatModelPicker and ComposerControls
        b.onLoad({ filter: /src\/lib\/native\.ts$/ }, async (args) => {
          const src = fs.readFileSync(args.path, 'utf8');
          const instrumented = src.replace(
            'const slice=useSyncExternalStore(subscribeNative,()=>selector(state),()=>selector(state));',
            `const slice=useSyncExternalStore(subscribeNative,()=>selector(state),()=>selector(state));
             if (globalThis.__recordedSelectors) globalThis.__recordedSelectors.push({ selector, value: slice });`,
          );
          return { contents: instrumented, loader: 'ts' };
        });
      },
    }],
  });

  const tmp = mkdtempSync(join(tmpdir(), 'strata-native-render-'));
  try {
    writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
    const mod = await import(pathToFileURL(join(tmp, 'mod.mjs')).href);

    const baseState = {
      rev: 1,
      available: true,
      repo: '/repo',
      summary: 'ok',
      error: null,
      catalog: null,
      installed: { models: [], data_folder: '/m', engine: { version: '0.1.74' } },
      hardware: null,
      fields: [],
      jobs: [],
      capabilities: { updates: true, rollback: false, calibration: false },
      defaultId: 'inst-1',
      instances: [{
        id: 'inst-1',
        apiModelId: 'qwen',
        model: 'iq2_xs',
        label: 'Qwen 3.8',
        port: 18500,
        gpus: [0],
        status: 'ready',
        phase: 'idle',
        loadedAt: '2026-01-01T00:00:00Z',
        error: null,
        metrics: {
          time: 1000,
          live: { state: 'idle', tok_s: 0, running: 0, queued: 0 },
          hardware: { gpu_util: 5, gpu_temp: 42 },
          totals: { requests: 0 },
          engine: { max_context: 32768 },
          requests: [],
          requestsVersion: '0:::0',
        },
      }],
    };
    mod.applyNativeEvent(baseState);

    // Render ChatModelPicker and ComposerControls, capturing every useNative selector they registered
    globalThis.__recordedSelectors = [];
    const pickerHtml = mod.renderToStaticMarkup(mod.React.createElement(mod.ChatModelPicker));
    assert.ok(pickerHtml.includes('Qwen 3.8'), 'ChatModelPicker renders loaded native model');
    const pickerSelectors = [...globalThis.__recordedSelectors];
    assert.ok(pickerSelectors.length >= 2, 'ChatModelPicker and NativeChatModelPicker register selectors');

    globalThis.__recordedSelectors = [];
    mod.renderToStaticMarkup(mod.React.createElement(mod.ComposerControls, {
      session: null,
      disabled: false,
      onAttach: () => {},
      onError: () => {},
      onSlash: () => {},
    }));
    const composerSelectors = [...globalThis.__recordedSelectors];
    assert.ok(composerSelectors.length >= 1, 'ComposerControls registers selector');

    // Push a 2-second live telemetry delta changing only live metrics & GPU telemetry
    mod.applyNativeMetricsEvent({
      rev: 2,
      defaultId: 'inst-1',
      instances: [{
        id: 'inst-1',
        status: 'ready',
        phase: 'generating',
        error: null,
        metrics: {
          time: 1002,
          live: { state: 'generating', tok_s: 51.4, running: 1, queued: 0 },
          hardware: { gpu_util: 95, gpu_temp: 71 },
          totals: { requests: 0 },
          engine: { max_context: 32768 },
          latestSample: { tok_s: 51.4, gpu_util: 95 },
          requestsVersion: '0:::0',
        },
      }],
    });

    const after = mod.nativeState();
    assert.equal(after.instances[0].metrics.live.tok_s, 51.4);

    // Every selector registered by ChatModelPicker and ComposerControls must return an Object.is-identical snapshot
    // (which causes React's useSyncExternalStore to bail out with zero re-renders).
    for (const rec of pickerSelectors) {
      assert.equal(Object.is(rec.value, rec.selector(after)), true, 'ChatModelPicker selector must stay Object.is identical on live metrics tick');
    }
    for (const rec of composerSelectors) {
      assert.equal(Object.is(rec.value, rec.selector(after)), true, 'ComposerControls selector must stay Object.is identical on live metrics tick');
    }
  } finally {
    delete globalThis.__recordedSelectors;
    rmSync(tmp, { recursive: true, force: true });
  }
});
