import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { createNativeControl, drafterProgress } from '../server/native-control.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { finishJob } from './helpers/native-fixture.mjs';

function makeLoadedMetrics(requestCount = 200, sampleCount = 60) {
  const time = 1700000000;
  const series = (base, step) => Array.from({ length: sampleCount }, (_, i) => Number((base + i * step).toFixed(2)));
  return {
    time,
    engine: { model: 'qwen3.8-flash-next-iq2_xs', max_context: 32768, expert_slots: 48, experts: 64, expert_cache_mib: 8192 },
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

function makePackagedFixture({ onUpdate, appUpdater = null } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-progress-coalesce-'));
  const controlDir = join(root, 'control');
  const installDir = join(root, 'install');
  const dataDir = join(root, 'data');
  const modelsDir = join(root, 'models');
  for (const dir of [join(controlDir, 'serve'), join(controlDir, 'tools'), installDir, dataDir, modelsDir]) {
    mkdirSync(dir, { recursive: true });
  }
  writeFileSync(join(controlDir, 'serve/server.py'), `${NATIVE_FIELDS.map(f => f.id).join('\n')}\n/v1/responses\n`);
  writeFileSync(join(controlDir, 'tools/strata_mcp.py'), 'fixture');
  writeFileSync(join(dataDir, 'native-host.json'), JSON.stringify({ installDir }));
  const cfgPath = join(installDir, 'strata-iq2_xs.json');
  writeFileSync(cfgPath, JSON.stringify({ model: 'iq2_xs', gpu: 0, args: ['--max-context', '32768'] }));

  const catalog = {
    families: [{
      family: 'qwen',
      title: 'Qwen3.8-Flash-Next',
      about: 'Fixture '.repeat(50),
      images: true,
      sizes: [{ id: 'iq2_xs', model: 'IQ2_XS', download_gb: 68, ram_needed_gb: 48, about: 'Compact', on_this_pc: 'fits', installed: true }],
    }],
    contexts: [32768],
    recommendation: { family: 'qwen', model: 'IQ2_XS', context: 32768 },
  };
  let metrics = makeLoadedMetrics(200, 60);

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
    if (args.some(a => String(a).endsWith('strata_mcp.py'))) {
      child.stdin = {
        write(line) {
          const msg = JSON.parse(line);
          if (!msg.id) return;
          let result;
          if (msg.method === 'initialize') result = { protocolVersion: '2024-11-05' };
          else if (msg.method === 'tools/list') result = { tools: ['strata_models', 'strata_status'].map(name => ({ name })) };
          else if (msg.params.name === 'strata_models') result = { structuredContent: catalog };
          else result = { structuredContent: { installed: { models: [] }, hardware: { ram_gb: 64, gpus: [{ index: 0, name: 'RTX 4090', vram_gb: 24 }] }, running: [], summary: 'ok' } };
          queueMicrotask(() => child.stdout.emit('data', Buffer.from(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result })}\n`)));
        },
      };
    }
    return child;
  };

  let controlVersion = '0.1.74';
  const control = {
    control: { dir: controlDir, python: process.execPath, cli: join(controlDir, 'cli.py') },
    get version() { return controlVersion; },
    async installedModels() {
      return {
        install_dir: installDir,
        models: [{ id: 'iq2_xs', name: 'Qwen iq2_xs', source_config: cfgPath, context_tokens: 32768, backend: 'cuda', component_status: 'present' }],
      };
    },
    async engine() {
      return { usable: true, backend: 'cuda', engine: { version: '0.1.74', platform: 'linux', backend: 'cuda', root: controlDir } };
    },
    async saveProfile() {},
    async start() {},
    async stop() {},
    async status() { return { state: 'ready' }; },
    reload() { controlVersion = '0.1.75'; return true; },
    async update(opts) {
      if (onUpdate) return onUpdate(opts);
      return { results: [{ component: 'engine', status: 'up_to_date' }] };
    },
  };

  const fetcher = async (url) => {
    if (url.includes('/metrics')) return Response.json(metrics);
    if (url.endsWith('/mcp')) return Response.json({ tools: 1, servers: [{ name: 'files', status: 'ready', tools: [{ name: 'read_file' }] }] });
    if (url.endsWith('/v1/models')) return Response.json({ data: [{ id: 'iq2_xs', max_context: 32768 }] });
    return Response.json({ status: 'ok' });
  };

  const frames = [];
  const native = createNativeControl({
    directory: dataDir,
    modelsDirectory: () => modelsDir,
    control,
    appUpdater,
    spawnProcess,
    fetcher,
    changed: value => frames.push({ at: performance.now(), rev: value.rev, bytes: Buffer.byteLength(JSON.stringify(value), 'utf8'), value }),
    telemetryChanged: () => {},
  });

  return {
    root,
    controlDir,
    dataDir,
    control,
    native,
    frames,
    setMetrics(next) { metrics = next; },
    async cleanup() {
      await native.close();
      rmSync(root, { recursive: true, force: true });
    },
  };
}

test('500-event Control onEvent burst with one loaded model blocks < 50 ms, emits < 10 SSE frames, reduces bytes >= 95%, and runs zero sync fs calls', async () => {
  let releaseUpdate;
  let triggerBurst;
  const burstReady = new Promise(r => { triggerBurst = r; });
  const fx = makePackagedFixture({
    async onUpdate({ onEvent }) {
      triggerBurst(onEvent);
      await new Promise(r => { releaseUpdate = r; });
      return { results: [{ component: 'engine', status: 'up_to_date' }] };
    },
  });

  try {
    await fx.native.refresh(true);
    const loadJob = fx.native.operation('load', { model: 'iq2_xs', gpus: [0] });
    const loaded = await finishJob(fx.native, loadJob.id);
    assert.equal(loaded.state, 'done', loaded.error);
    await fx.native.poll();
    assert.equal(fx.native.state().instances[0].metrics.requests.length, 200);
    assert.equal(fx.native.state().instances[0].metrics.history.tok_s.length, 60);

    // Measure single full snapshot size to compute unthrottled 500-frame baseline bytes
    const singleFrameBytes = Buffer.byteLength(JSON.stringify(fx.native.state()), 'utf8');

    const updateJob = fx.native.operation('update-engine', { stopModel: true });
    const onEvent = await burstReady;
    // Wait > 150ms so leading edge fires on first event of burst
    await new Promise(r => setTimeout(r, 170));

    fx.frames.length = 0;
    let syncFsCalls = 0;
    const origStatSync = fs.statSync;
    const origWriteFileSync = fs.writeFileSync;
    const origRenameSync = fs.renameSync;
    const origRmSync = fs.rmSync;
    const origReadFileSync = fs.readFileSync;
    fs.statSync = function (...args) { syncFsCalls++; return origStatSync.apply(this, args); };
    fs.writeFileSync = function (...args) { syncFsCalls++; return origWriteFileSync.apply(this, args); };
    fs.renameSync = function (...args) { syncFsCalls++; return origRenameSync.apply(this, args); };
    fs.rmSync = function (...args) { syncFsCalls++; return origRmSync.apply(this, args); };
    fs.readFileSync = function (...args) { syncFsCalls++; return origReadFileSync.apply(this, args); };
    syncBuiltinESMExports();

    let burstMs = 0;
    try {
      const start = performance.now();
      for (let i = 1; i <= 500; i++) {
        onEvent({ event: 'progress', label: 'strata-engine.tar.zst', percent: Number((i / 5).toFixed(1)) });
      }
      burstMs = performance.now() - start;
      // Wait for trailing coalesced frame inside the instrumented window too
      await new Promise(r => setTimeout(r, 180));
    } finally {
      fs.statSync = origStatSync;
      fs.writeFileSync = origWriteFileSync;
      fs.renameSync = origRenameSync;
      fs.rmSync = origRmSync;
      fs.readFileSync = origReadFileSync;
      syncBuiltinESMExports();
    }

    const totalBytes = fx.frames.reduce((sum, f) => sum + f.bytes, 0);
    const unthrottledBytes = singleFrameBytes * 500;

    assert.ok(burstMs < 50, `500-event burst blocked event loop for ${burstMs.toFixed(2)} ms (expected < 50 ms)`);
    assert.ok(fx.frames.length > 0 && fx.frames.length < 10, `expected 1..9 coalesced SSE frames, got ${fx.frames.length}`);
    assert.equal(syncFsCalls, 0, `expected 0 synchronous fs calls during progress burst, got ${syncFsCalls}`);
    assert.ok(totalBytes <= unthrottledBytes * 0.05, `expected >= 95% SSE byte reduction (sent ${totalBytes} B vs ${unthrottledBytes} B unthrottled)`);
    assert.equal(fx.frames.at(-1).value.jobs.find(j => j.id === updateJob.id).summary, 'Downloading: 100%', 'trailing frame must deliver latest progress');

    releaseUpdate();
    const done = await finishJob(fx.native, updateJob.id);
    assert.equal(done.state, 'done', done.error);
  } finally {
    await fx.cleanup();
  }
});

test('500-event burst of unchanged appUpdater percentage ticks emits at most 1 SSE frame and triggers zero disk writes', async () => {
  let startDownloadBurst;
  const downloadReady = new Promise(r => { startDownloadBurst = r; });
  let releaseDownload;
  const appUpdater = {
    async check() { return { available: true, version: '0.2.29' }; },
    async download({ onProgress }) {
      startDownloadBurst(onProgress);
      await new Promise(r => { releaseDownload = r; });
    },
    async apply() {},
  };
  const fx = makePackagedFixture({ appUpdater });
  try {
    await fx.native.refresh(true);
    const job = fx.native.operation('update-strata', { seamless: true });
    const onProgress = await downloadReady;
    // Let initial tick settle to 50%
    onProgress({ downloaded: 500, total: 1000 });
    await new Promise(r => setTimeout(r, 180));

    fx.frames.length = 0;
    let syncWrites = 0;
    let asyncWrites = 0;
    const origSync = fs.writeFileSync;
    const origAsync = fs.promises.writeFile;
    fs.writeFileSync = function (p, ...args) {
      if (String(p).includes('native-jobs.json')) syncWrites++;
      return origSync.call(this, p, ...args);
    };
    fs.promises.writeFile = function (p, ...args) {
      if (String(p).includes('native-jobs.json')) asyncWrites++;
      return origAsync.call(this, p, ...args);
    };
    syncBuiltinESMExports();
    try {
      // 500 ticks that all round to 50%
      for (let i = 0; i < 500; i++) {
        onProgress({ downloaded: 500 + (i % 4) * 0.01, total: 1000 });
      }
      await new Promise(r => setTimeout(r, 180));
    } finally {
      fs.writeFileSync = origSync;
      fs.promises.writeFile = origAsync;
      syncBuiltinESMExports();
    }

    assert.ok(fx.frames.length <= 1, `expected <= 1 SSE frame for unchanged percentage ticks, got ${fx.frames.length}`);
    assert.equal(syncWrites, 0, 'expected 0 sync disk writes');
    assert.equal(asyncWrites, 0, 'expected 0 async disk writes for unchanged percentage ticks');

    releaseDownload();
    const done = await finishJob(fx.native, job.id);
    assert.equal(done.state, 'done', done.error);
  } finally {
    await fx.cleanup();
  }
});

test('job start, appUpdateFrom, and terminal transitions emit immediately and persist durably on close()', async () => {
  const prevVersion = process.env.STRATA_APP_VERSION;
  process.env.STRATA_APP_VERSION = '0.2.28';
  let releaseApply;
  let applyEntered;
  const applyReady = new Promise(r => { applyEntered = r; });
  const appUpdater = {
    async check() { return { available: true, version: '0.2.29' }; },
    async download({ onProgress }) {
      // Schedule a pending throttled progress update right before moving to apply
      onProgress({ downloaded: 10, total: 100 });
      onProgress({ downloaded: 20, total: 100 });
    },
    async apply() {
      applyEntered();
      await new Promise(r => { releaseApply = r; });
    },
  };
  const fx = makePackagedFixture({ appUpdater });
  try {
    await fx.native.refresh(true);
    fx.frames.length = 0;

    const t0 = performance.now();
    const job = fx.native.operation('update-strata', { seamless: true });
    // Job start must emit immediately (synchronously inside begin())
    assert.ok(fx.frames.length >= 1, 'job start must emit immediately');
    assert.equal(fx.frames[0].value.jobs.find(j => j.id === job.id).state, 'running');
    assert.ok(fx.frames[0].at - t0 < 50, 'job start must not wait for throttle window');

    // Wait until apply() is entered (immediately after appUpdateFrom is set and emitted)
    await applyReady;
    const appUpdateFrame = fx.frames.find(f => f.value.jobs.find(j => j.id === job.id)?.appUpdateFrom === '0.2.28');
    assert.ok(appUpdateFrame, 'appUpdateFrom must emit immediately without waiting for throttle window');

    // Close host while app update is applying -> close() must synchronously flush appUpdateFrom record to native-jobs.json
    await fx.native.close();
    const saved = JSON.parse(readFileSync(join(fx.dataDir, 'native-jobs.json'), 'utf8'));
    const persisted = saved.find(j => j.id === job.id);
    assert.ok(persisted, 'job must be persisted in native-jobs.json on close()');
    assert.equal(persisted.appUpdateFrom, '0.2.28');
    assert.equal(persisted.appUpdateTo, '0.2.29');
    assert.equal(persisted.state, 'running', 'app update job stays running across installer shutdown');
    releaseApply?.();
  } finally {
    if (prevVersion === undefined) delete process.env.STRATA_APP_VERSION;
    else process.env.STRATA_APP_VERSION = prevVersion;
    rmSync(fx.root, { recursive: true, force: true });
  }
});

test('instance projection cache isolates internal state, hides secrets, refreshes on updates, and avoids redundant structuredClone', async () => {
  const fx = makePackagedFixture();
  try {
    await fx.native.refresh(true);
    const loadJob = fx.native.operation('load', { model: 'iq2_xs', gpus: [0] });
    const loaded = await finishJob(fx.native, loadJob.id);
    assert.equal(loaded.state, 'done', loaded.error);
    await fx.native.poll();

    // Warm projection cache
    const snap1 = fx.native.state();
    assert.equal(snap1.instances.length, 1);
    assert.equal('key' in snap1.instances[0], false, 'secret key must never leak');
    assert.equal('configPath' in snap1.instances[0], false, 'private configPath must never leak');

    // Mutate returned snapshot top-level and nested fields
    snap1.instances[0].label = 'MUTATED';
    snap1.instances[0].status = 'error';

    // Subsequent state() must NOT see the top-level mutation and must NOT invoke structuredClone
    const origClone = globalThis.structuredClone;
    let cloneCalls = 0;
    globalThis.structuredClone = function (...args) {
      cloneCalls++;
      return origClone.apply(this, args);
    };
    let snap2;
    try {
      snap2 = fx.native.state();
    } finally {
      globalThis.structuredClone = origClone;
    }
    assert.equal(cloneCalls, 0, 'cached instance projection must avoid structuredClone when unchanged');
    assert.notEqual(snap2.instances[0].label, 'MUTATED');
    assert.equal(snap2.instances[0].status, 'ready');

    // Mutate nested metrics on returned snapshot, then trigger a real metrics update via poll()
    snap2.instances[0].metrics.live.tok_s = -999;
    fx.setMetrics({ ...makeLoadedMetrics(200, 60), live: { ...makeLoadedMetrics(200, 60).live, tok_s: 77.7 } });
    await fx.native.poll();

    const snap3 = fx.native.state();
    assert.equal(snap3.instances[0].metrics.live.tok_s, 77.7, 'projection must refresh when metrics update');
    assert.equal(snap3.instances[0].metrics.requests.length, 200);
    assert.equal(snap3.instances[0].metrics.history.tok_s.length, 60);
  } finally {
    await fx.cleanup();
  }
});

test('drafterProgress skips no-op progress updates', () => {
  let emits = 0;
  const job = { state: 'running', summary: '', details: undefined };
  const onEvent = drafterProgress(job, () => { emits++; });
  onEvent({ event: 'progress', step: 'Downloading dflash2', done: 1e8, total: 1e9 });
  onEvent({ event: 'progress', step: 'Downloading dflash2', done: 1e8 + 100, total: 1e9 }); // rounds to same 0.10 of 1.00 GB
  assert.equal(emits, 1, 'identical formatted drafter progress must not re-emit');
  onEvent({ event: 'progress', step: 'Downloading dflash2', done: 2e8, total: 1e9 });
  assert.equal(emits, 2);
});

test('sourceMeta caches statSync for 30s and resets on switchControl()', async () => {
  const fx = makePackagedFixture({
    async onUpdate() {
      return { results: [{ component: 'strata-control', status: 'updated' }] };
    },
  });
  try {
    await fx.native.refresh(true);
    // Warm sourceMeta cache
    assert.equal(fx.native.state().capabilities.responses, true);

    let statCalls = 0;
    const origStatSync = fs.statSync;
    fs.statSync = function (p, ...args) {
      if (String(p).endsWith('server.py')) statCalls++;
      return origStatSync.call(this, p, ...args);
    };
    syncBuiltinESMExports();
    try {
      for (let i = 0; i < 20; i++) fx.native.state();
      assert.equal(statCalls, 0, 'sourceMeta must not call statSync within 30s TTL');

      // Remove /v1/responses from server.py and trigger switchControl via update-strata
      writeFileSync(join(fx.controlDir, 'serve/server.py'), `${NATIVE_FIELDS.map(f => f.id).join('\n')}\n`);
      const job = fx.native.operation('update-strata');
      const done = await finishJob(fx.native, job.id);
      assert.equal(done.state, 'done', done.error);
      assert.ok(statCalls >= 1, 'switchControl must invalidate sourceMeta cache');
      assert.equal(fx.native.state().capabilities.responses, false, 'sourceMeta must reflect updated server.py after switchControl');
    } finally {
      fs.statSync = origStatSync;
      syncBuiltinESMExports();
    }
  } finally {
    await fx.cleanup();
  }
});
