import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { diffRun, measureFolder, sameBytes } from '../server/timeskip.mjs';
import { copyProject, createForkTimeskip } from '../server/timeskip-fork.mjs';

/** Measure event-loop tick count and peak stall (ms) for a 5 ms timer while `fn()` runs. */
async function measureEventLoopLag(fn) {
  let ticks = 0;
  let maxGapMs = 0;
  let last = performance.now();
  const timer = setInterval(() => {
    const now = performance.now();
    const gap = now - last;
    if (gap > maxGapMs) maxGapMs = gap;
    last = now;
    ticks += 1;
  }, 5);
  try {
    const result = await fn();
    // Allow one final timer tick to record any trailing gap
    await new Promise(r => setTimeout(r, 10));
    return { result, ticks, maxLagMs: Math.max(0, maxGapMs - 5) };
  } finally {
    clearInterval(timer);
  }
}

test('5 ms timer continues ticking with low lag during copyProject, diffRun, and forkTs.apply on a multi-hundred-file fixture', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-lag-'));
  try {
    const ws = join(dir, 'ws');
    const tsDir = join(dir, 'ts');
    const runId = 'lagrun01';
    const runDir = join(tsDir, runId);
    const dirA = join(runDir, 'A');
    const dirB = join(runDir, 'B');
    mkdirSync(ws, { recursive: true });

    // Create 320 files (~6.4 MB total) across nested subdirectories
    const payload = Buffer.alloc(20 * 1024, 65);
    for (let i = 0; i < 320; i++) {
      const sub = join(ws, `pkg-${i % 16}`);
      mkdirSync(sub, { recursive: true });
      writeFileSync(join(sub, `file-${i}.txt`), payload);
    }

    // 1. copyProject
    const copyRes = await measureEventLoopLag(() => copyProject(ws, dirA));
    assert.ok(copyRes.ticks >= 1, 'timer ticked during copyProject');
    assert.ok(copyRes.maxLagMs < 100, `copyProject event-loop lag too high: ${copyRes.maxLagMs.toFixed(1)} ms`);

    // Copy A -> B and mutate 40 files in B + add 10 new files
    await copyProject(dirA, dirB);
    const updatedPayload = Buffer.alloc(20 * 1024, 66);
    for (let i = 0; i < 40; i++) {
      writeFileSync(join(dirB, `pkg-${i % 16}`, `file-${i}.txt`), updatedPayload);
    }
    for (let i = 0; i < 10; i++) {
      writeFileSync(join(dirB, `pkg-0`, `added-${i}.txt`), 'brand new file\n');
    }

    // 2. diffRun
    const record = {
      checkpoints: [
        { id: 'cp-a', label: 'baseline', path: dirA },
        { id: 'cp-b', label: 'b', path: dirB },
      ],
      selected_checkpoint: 'cp-b',
      attempts: [],
    };
    const diffRes = await measureEventLoopLag(() => diffRun(record));
    assert.equal(diffRes.result.files.length, 50);
    assert.ok(diffRes.ticks >= 1, 'timer ticked during diffRun');
    assert.ok(diffRes.maxLagMs < 100, `diffRun event-loop lag too high: ${diffRes.maxLagMs.toFixed(1)} ms`);

    // 3. forkTs.apply
    writeFileSync(join(runDir, 'run.json'), JSON.stringify({
      id: runId,
      kind: 'fork',
      phase: 'completed',
      workspace: ws,
      prompt: 'update files',
      startedAt: Date.now() / 1000 - 30,
      finishedAt: Date.now() / 1000 - 5,
      a: { state: 'done', root: dirA },
      b: { state: 'done', root: dirB },
    }));
    const forkTs = createForkTimeskip({ agent: {}, dir: tsDir });
    const applyRes = await measureEventLoopLag(() => forkTs.apply({ id: runId, which: 'b' }));
    assert.deepEqual(applyRes.result, { applied: 'b', files: 50 });
    assert.ok(applyRes.ticks >= 1, 'timer ticked during forkTs.apply');
    assert.ok(applyRes.maxLagMs < 100, `forkTs.apply event-loop lag too high: ${applyRes.maxLagMs.toFixed(1)} ms`);
    assert.equal(existsSync(join(ws, 'pkg-0', 'added-0.txt')), true);

    // Restore cleans up added files and restores modified files
    const restored = await forkTs.apply({ id: runId, restore: true });
    assert.deepEqual(restored, { restored: true });
    assert.equal(existsSync(join(ws, 'pkg-0', 'added-0.txt')), false);
    assert.equal(readFileSync(join(ws, 'pkg-0', 'file-0.txt'))[0], 65);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('concurrent forkTs.apply calls for the same run ID serialize cleanly without corrupting rollback or workspace', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-lock-'));
  try {
    const ws = join(dir, 'ws');
    const tsDir = join(dir, 'ts');
    const runId = 'lockrun1';
    const runDir = join(tsDir, runId);
    const dirA = join(runDir, 'A');
    const dirB = join(runDir, 'B');
    mkdirSync(ws, { recursive: true });
    mkdirSync(dirA, { recursive: true });
    mkdirSync(dirB, { recursive: true });

    for (let i = 0; i < 40; i++) {
      writeFileSync(join(ws, `f${i}.txt`), `orig-${i}`);
      writeFileSync(join(dirA, `f${i}.txt`), `a-${i}`);
      writeFileSync(join(dirB, `f${i}.txt`), `b-${i}`);
    }
    writeFileSync(join(dirB, 'extra.txt'), 'created-by-b');
    writeFileSync(join(runDir, 'run.json'), JSON.stringify({
      id: runId,
      kind: 'fork',
      phase: 'completed',
      workspace: ws,
      prompt: 'test lock',
      startedAt: Date.now() / 1000 - 20,
      finishedAt: Date.now() / 1000 - 5,
      a: { state: 'done', root: dirA },
      b: { state: 'done', root: dirB },
    }));

    const forkTs = createForkTimeskip({ agent: {}, dir: tsDir });
    const [r1, r2] = await Promise.allSettled([
      forkTs.apply({ id: runId, which: 'b' }),
      forkTs.apply({ id: runId, which: 'a' }),
    ]);

    const fulfilled = [r1, r2].filter(r => r.status === 'fulfilled');
    const rejected = [r1, r2].filter(r => r.status === 'rejected');
    assert.equal(fulfilled.length, 1, 'exactly one concurrent apply succeeds');
    assert.equal(rejected.length, 1, 'second concurrent apply rejects');
    assert.match(rejected[0].reason.message, /already in your files/);

    // Rollback and workspace are completely intact and restorable
    assert.equal(readFileSync(join(ws, 'f0.txt'), 'utf8'), 'b-0');
    assert.equal(readFileSync(join(ws, 'extra.txt'), 'utf8'), 'created-by-b');
    assert.deepEqual(await forkTs.apply({ id: runId, restore: true }), { restored: true });
    assert.equal(readFileSync(join(ws, 'f0.txt'), 'utf8'), 'orig-0');
    assert.equal(existsSync(join(ws, 'extra.txt')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('forkTs.start returns initial snapshot immediately before workspace-to-A copy runs', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-start-'));
  try {
    const ws = join(dir, 'ws');
    const tsDir = join(dir, 'ts');
    mkdirSync(ws, { recursive: true });
    for (let i = 0; i < 60; i++) {
      writeFileSync(join(ws, `f${i}.txt`), 'x'.repeat(1024));
    }

    let planCalled = false;
    const fakeAgent = {
      async planCommand() {
        planCalled = true;
        throw new Error('stop after copy');
      },
      async stop() {},
      forget() {},
    };
    const forkTs = createForkTimeskip({ agent: fakeAgent, dir: tsDir });
    const snap = forkTs.start({ prompt: 'test immediate return', workspace: ws, choice: { instanceId: 'i' } });

    assert.equal(snap.phase, 'queued', 'start() returns immediately in queued phase');
    assert.equal(existsSync(join(tsDir, snap.id, 'A', 'f0.txt')), false, 'workspace-to-A copy has not run synchronously during start()');
    assert.equal(planCalled, false);

    // Wait for background runFlow to finish
    for (let i = 0; i < 100; i++) {
      const s = await forkTs.status(snap.id);
      if (s.phase === 'failed') break;
      await new Promise(r => setTimeout(r, 20));
    }
    assert.equal(planCalled, true, 'copyProject ran in background and reached planCommand');
    assert.equal(existsSync(join(tsDir, snap.id, 'A', 'f0.txt')), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('sameBytes compares large files in chunks and pre-checks size', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-same-'));
  try {
    const a = join(dir, 'a.bin');
    const b = join(dir, 'b.bin');
    const bufA = Buffer.alloc(200 * 1024, 1);
    const bufB = Buffer.alloc(200 * 1024, 1);
    writeFileSync(a, bufA);
    writeFileSync(b, bufB);
    assert.equal(await sameBytes(a, b), true, 'identical >64KB files match');

    // Flip only the very last byte (in the final chunk)
    bufB[bufB.length - 1] = 2;
    writeFileSync(b, bufB);
    assert.equal(await sameBytes(a, b), false, 'difference in final chunk is detected');

    // Different size
    writeFileSync(b, Buffer.alloc(200 * 1024 + 1, 1));
    assert.equal(await sameBytes(a, b), false, 'size mismatch returns false');

    // Respects maxBytes cap
    writeFileSync(b, bufA);
    assert.equal(await sameBytes(a, b, { maxBytes: 100 * 1024 }), false, 'files over maxBytes are treated as changed');
    assert.equal(await sameBytes(a, b, { maxBytes: null }), true, 'null maxBytes allows arbitrary size');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('no synchronous fs calls remain in timeskip.mjs or timeskip-fork.mjs', async () => {
  const tsSrc = readFileSync(new URL('../server/timeskip.mjs', import.meta.url), 'utf8');
  const forkSrc = readFileSync(new URL('../server/timeskip-fork.mjs', import.meta.url), 'utf8');
  const forbidden = /\b(?:cpSync|rmSync|readdirSync|statSync|readFileSync|writeFileSync|mkdirSync|renameSync|realpathSync|existsSync)\b/;
  assert.doesNotMatch(tsSrc, forbidden, 'timeskip.mjs has no sync fs calls');
  assert.doesNotMatch(forkSrc, forbidden, 'timeskip-fork.mjs has no sync fs calls');

  // Sanity check measureFolder still works asynchronously
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-meas-'));
  try {
    writeFileSync(join(dir, 'a.txt'), 'hello');
    const m = await measureFolder(dir);
    assert.deepEqual(m, { files: 1, bytes: 5, tooBig: false });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('put the original back restores a nested .index.json of the person and leaves no rollback index in the folder', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ts-index-'));
  try {
    const ws = join(dir, 'ws'), tsDir = join(dir, 'ts'), runId = 'abcdef0123456789abcdef0123456789';
    const runDir = join(tsDir, runId), dirA = join(runDir, 'A'), dirB = join(runDir, 'B');
    for (const d of [ws, dirA, dirB]) mkdirSync(join(d, 'sub'), { recursive: true });
    writeFileSync(join(ws, 'sub', '.index.json'), 'the person\'s own file');
    writeFileSync(join(ws, 'top.txt'), 'original');
    for (const d of [dirA, dirB]) { writeFileSync(join(d, 'sub', '.index.json'), 'changed by B'); writeFileSync(join(d, 'top.txt'), 'changed'); }
    writeFileSync(join(runDir, 'run.json'), JSON.stringify({
      id: runId, kind: 'fork', phase: 'completed', workspace: ws, prompt: 'p',
      startedAt: Date.now() / 1000 - 30, finishedAt: Date.now() / 1000 - 5,
      a: { state: 'done', root: dirA }, b: { state: 'done', root: dirB },
    }));
    const forkTs = createForkTimeskip({ agent: {}, dir: tsDir });
    assert.deepEqual(await forkTs.apply({ id: runId, which: 'b' }), { applied: 'b', files: 2 });
    assert.equal(readFileSync(join(ws, 'sub', '.index.json'), 'utf8'), 'changed by B');
    assert.deepEqual(await forkTs.apply({ id: runId, restore: true }), { restored: true });
    assert.equal(readFileSync(join(ws, 'top.txt'), 'utf8'), 'original');
    assert.equal(readFileSync(join(ws, 'sub', '.index.json'), 'utf8'), 'the person\'s own file');
    assert.equal(existsSync(join(ws, '.index.json')), false, 'the rollback index is not copied into the folder');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
