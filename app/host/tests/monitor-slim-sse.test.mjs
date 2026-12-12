import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import { originalDashboard, requestsVersionOf } from '../server/monitor-dashboard.mjs';
import * as monitor from '../server/monitor.mjs';

const root = join(import.meta.dirname, '..');

async function loadStoreHelpers() {
  const built = await build({
    stdin: {
      contents: `export { mergeMonitorFrame, setMonitorSnapshot, getState } from './src/lib/store';`,
      resolveDir: root,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    jsx: 'automatic',
    logLevel: 'silent',
    loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
    banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
  });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-monitor-slim-'));
  try {
    writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
    return await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

const gpu = (id, index = 0) => ({ id, index, unified: false, vramGb: 24, name: `RTX ${id}`, vendor: 'nvidia', backend: 'cuda' });

function makeEngineRaw(sampleCount = 60, requestCount = 200) {
  const nowS = Math.floor(Date.now() / 1000);
  const series = (base, step) => Array.from({ length: sampleCount }, (_, i) => base + i * step);
  return {
    engine: { model: 'qwen3.6-35b-a3b-q2_0', max_context: 32768, expert_slots: 48, experts: 64, expert_cache_mib: 8192 },
    live: { state: 'generating', phase: 'Generating response', prompt_read: 500, prompt_total: 500, prompt_tokens: 500, generated: 120, max_tokens: 600, tok_s: 44.5, prefill_tok_s_mean: 1200, running: 1, queued: 0 },
    hardware: { gpu_util: 82, gpu_mem_used: 16 * 1024 ** 3, gpu_mem_total: 24 * 1024 ** 3, gpu_temp: 67, gpu_power: 240, gpu_power_limit: 450, gpu_pcie_rx_mb: 95, cpu: 22, ram_used: 18 * 1024 ** 3, ram_total: 64 * 1024 ** 3, disk_read_mb: 10, disk_write_mb: 2 },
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
      time: nowS - i * 5,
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
    totals: { requests: requestCount, prompt_tokens: 80000, output_tokens: 20000, reused: 40000, since: nowS - 3600 },
  };
}

test('originalDashboard compact mode omits history and requests while keeping latestSample and requestsVersion', () => {
  const raw = makeEngineRaw(60, 200);
  const fallback = {
    context: { maxTokens: 32768 },
    hardware: { gpus: [], vramTotalGb: 24, ramTotalGb: 64 },
    history: [{ t: 1, outputTps: 1 }],
    requests: [{ id: 'stale' }],
    totals: {},
    telemetry: {},
  };
  const compact = originalDashboard(raw, { gpus: [gpu('a')] }, fallback, { includeHistory: false, includeRequests: false });
  assert.equal('history' in compact, false, 'compact dashboard must omit history');
  assert.equal('requests' in compact, false, 'compact dashboard must omit requests');
  assert.ok(compact.latestSample, 'compact dashboard must include latestSample');
  assert.equal(compact.latestSample.outputTps, raw.history.tok_s[59]);
  assert.equal(compact.latestSample.gpuLoad, raw.history.gpu_util[59]);
  assert.equal(compact.requestsVersion, requestsVersionOf(raw.requests));
  assert.ok(Buffer.byteLength(JSON.stringify(compact), 'utf8') < 3072, 'compact 200-request engine frame must be under 3 KB');

  const full = originalDashboard(raw, { gpus: [gpu('a')] }, fallback);
  assert.equal(full.history.length, 60);
  assert.equal(full.requests.length, 200);
  assert.equal(full.latestSample.outputTps, full.history[59].outputTps);
  assert.equal(full.requestsVersion, compact.requestsVersion);
});

test('originalDashboard memoizes mapped requests when raw.requests and engine.model are unchanged', () => {
  const raw = makeEngineRaw(10, 50);
  const fallback = { context: { maxTokens: 32768 }, hardware: { gpus: [] }, history: [], totals: {}, telemetry: {} };
  const first = originalDashboard(raw, { gpus: [gpu('a')] }, fallback);
  const second = originalDashboard(raw, { gpus: [gpu('a')] }, fallback);
  assert.equal(first.requests, second.requests, 'identical raw.requests and model must reuse memoized array');

  const changedModel = { ...raw, engine: { ...raw.engine, model: 'different-model' } };
  const third = originalDashboard(changedModel, { gpus: [gpu('a')] }, fallback);
  assert.notEqual(third.requests, first.requests);
  assert.equal(third.requests[0].model, 'different-model');
});

test('store mergeMonitorFrame merges compact frames into a 60-sample ring buffer and preserves requests', async () => {
  const { mergeMonitorFrame, setMonitorSnapshot, getState } = await loadStoreHelpers();
  const baseFrame = (overrides = {}) => ({
    phase: 'generating',
    phaseLabel: 'Generating response',
    variantId: 'qwen',
    prompt: { done: 100, total: 100, pct: 100 },
    outputTps: 45,
    promptTps: 1000,
    queue: { running: 1, waiting: 0 },
    context: { usedTokens: 200, maxTokens: 32768, pct: 0.6 },
    expertCache: { used: 32, total: 64 },
    hardware: { gpuLoad: 80, vramUsedGb: 12, vramTotalGb: 24, ramUsedGb: 16, ramTotalGb: 64, gpuTempC: 65, tempLimitC: 90 },
    totals: { tokensIn: 100, tokensOut: 50, requests: 1, avgTps: 45, since: '2026-01-01T00:00:00Z', ttftMs: 100, cachedTokens: 0, uncachedTokens: 100 },
    ...overrides,
  });
  const sample = (t, outputTps = 45) => ({
    t, outputTps, promptTps: 0, gpuLoad: 80, vramUsedGb: 12, ramUsedGb: 16, gpuTempC: 65, diskReadGbs: 0,
  });

  // Initial compact frame when prev is null
  let cur = mergeMonitorFrame(null, baseFrame({ latestSample: sample(1000), requestsVersion: '0' }));
  assert.equal(cur.history.length, 1);
  assert.equal(cur.history[0].t, 1000);
  assert.deepEqual(cur.requests, []);

  // Full hydration snapshot replaces history and requests
  const hydratedReqs = [{ id: 'r1', at: '2026-01-01T00:00:00Z', client: 'Local', endpoint: '/v1/chat', state: 'done', tokensIn: 10, tokensOut: 20, durationMs: 500, model: 'qwen', tps: 40 }];
  cur = mergeMonitorFrame(cur, baseFrame({
    history: [sample(1000), sample(2000)],
    requests: hydratedReqs,
    requestsVersion: '1:r1:2026-01-01T00:00:00Z:done',
  }));
  assert.equal(cur.history.length, 2);
  assert.deepEqual(cur.requests, hydratedReqs);

  // Duplicate timestamp does not append
  cur = mergeMonitorFrame(cur, baseFrame({ latestSample: sample(2000), requestsVersion: '1:r1:2026-01-01T00:00:00Z:done' }));
  assert.equal(cur.history.length, 2);
  assert.deepEqual(cur.requests, hydratedReqs);

  // Older timestamp does not append
  cur = mergeMonitorFrame(cur, baseFrame({ latestSample: sample(1500) }));
  assert.equal(cur.history.length, 2);

  // Append 65 newer samples -> capped at 60, requests preserved
  for (let i = 1; i <= 65; i++) {
    cur = mergeMonitorFrame(cur, baseFrame({ latestSample: sample(2000 + i * 1000, i) }));
  }
  assert.equal(cur.history.length, 60);
  assert.equal(cur.history[0].t, 2000 + 6 * 1000);
  assert.equal(cur.history[59].t, 2000 + 65 * 1000);
  assert.deepEqual(cur.requests, hydratedReqs, 'compact frames must preserve existing requests');

  // setMonitorSnapshot updates store state with full snapshot
  const fullSnap = baseFrame({ history: [sample(90000)], requests: hydratedReqs, requestsVersion: '1:r1:2026-01-01T00:00:00Z:done' });
  setMonitorSnapshot(fullSnap);
  assert.equal(getState().monitor?.history.length, 1);
  assert.equal(getState().monitor?.history[0].t, 90000);
  assert.deepEqual(getState().monitor?.requests, hydratedReqs);
});

test('monitor.mjs SSE broadcasts omit history and requests, stay under 3 KB, and tick calls hardwareSnapshot once', async () => {
  const sent = [];
  const fakeHub = {
    size: 1,
    send(event, payload) {
      if (event === 'monitor') sent.push(payload);
    },
  };
  const hardware = {
    gpus: [gpu('GPU-0', 0), gpu('GPU-1', 1)],
    processors: [{ id: 'cpu0', model: 'Test CPU', cores: 8, threads: 16, socket: '0' }],
    memory: { totalGb: 64, usedGb: 16 },
    accelerator: { usableVramGb: 48, unified: false },
  };
  monitor.init(fakeHub, hardware);
  await monitor.beginLoading('qwen');
  monitor.beginReading(512, 'qwen');
  monitor.progressReading(256);
  monitor.beginThinking();
  monitor.beginGenerating();
  monitor.idle();

  assert.ok(sent.length >= 6, 'phase transitions must emit monitor SSE frames');
  for (const frame of sent) {
    assert.equal('history' in frame, false, 'monitor SSE broadcast must not include history');
    assert.equal('requests' in frame, false, 'monitor SSE broadcast must not include requests');
    assert.equal(typeof frame.requestsVersion, 'string');
    const bytes = Buffer.byteLength(JSON.stringify(frame), 'utf8');
    assert.ok(bytes < 3072, `compact 2-GPU monitor SSE frame was ${bytes} B, expected < 3072 B`);
  }

  // Full snapshot for GET /api/monitor still includes history and requests
  const full = monitor.snapshot();
  assert.ok(Array.isArray(full.history));
  assert.ok(Array.isArray(full.requests));

  // Verify tick() only calls hardwareSnapshot() once
  const src = readFileSync(join(root, 'server', 'monitor.mjs'), 'utf8');
  const tickBody = src.slice(src.indexOf('function tick()'), src.indexOf('function buildSnapshot('));
  const hwCalls = tickBody.match(/hardwareSnapshot\s*\(/g) ?? [];
  assert.equal(hwCalls.length, 1, `expected tick() to call hardwareSnapshot() once, found ${hwCalls.length}`);
});
