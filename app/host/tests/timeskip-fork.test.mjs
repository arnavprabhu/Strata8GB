// Time-skip v2: plan, lever, A all the way, B forked at the lever with an improvement plan, compare, keep.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, readFileSync, existsSync, lstatSync, realpathSync, symlinkSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { isViewStep, stepObjective } from '../server/agent/plan.mjs';
import { UNATTENDED, createForkTimeskip, leverPrompt, parseLever, defaultLever, improvementPrompt, copyProject } from '../server/timeskip-fork.mjs';

const HARNESS = process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

test('the lever answer is read strictly; a bad answer gets a fixed rule with its reason said plainly', () => {
  assert.deepEqual(parseLever('Sure! {"step": 3, "why": "The shape is set here."} done', 5), { step: 3, why: 'The shape is set here.' });
  assert.equal(parseLever('{"step": 1, "why": "x"}', 5), null, 'never step 1');
  assert.equal(parseLever('{"step": 9, "why": "x"}', 5), null);
  assert.equal(parseLever('no json', 5), null);
  assert.equal(parseLever('{"step": 2}', 5).why.length > 5, true);
  const steps = ['Look around', 'Write the page', 'Add controls', 'Check it'].map(text => ({ text }));
  const d = defaultLever(steps);
  assert.deepEqual([d.step, d.defaulted], [3, true]); assert.match(d.why, /default rule/);
  assert.ok(defaultLever([{ text: 'a' }, { text: 'b' }, { text: 'c' }]).step >= 2);
  assert.match(leverPrompt('make x', steps), /ONE biggest lever/); assert.match(leverPrompt('make x', steps), /"step"/);
  const ip = improvementPrompt({ request: 'make x', steps, lever: { step: 3, why: 'shape' }, doneSummaries: ['1. Look around: done.'] });
  assert.match(ip, /IMPROVEMENT PLAN/); assert.match(ip, /Steps 1 to 2 are done/); assert.match(ip, /shape/); assert.match(ip, /\.timeskip\/context\.md/);
});

test('copyProject leaves out dependency and VCS folders', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cp-'));
  try {
    const from = join(dir, 'p'); mkdirSync(join(from, 'node_modules'), { recursive: true }); mkdirSync(join(from, 'src'), { recursive: true }); mkdirSync(join(from, '.git'));
    writeFileSync(join(from, 'node_modules', 'x.js'), 'x'); writeFileSync(join(from, 'src', 'a.txt'), 'a'); writeFileSync(join(from, '.git', 'h'), 'h');
    await copyProject(from, join(dir, 'c'));
    assert.ok(existsSync(join(dir, 'c', 'src', 'a.txt'))); assert.ok(!existsSync(join(dir, 'c', 'node_modules'))); assert.ok(!existsSync(join(dir, 'c', '.git')));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

async function rig(t, slots, opts = {}) {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-'));
  const project = join(dir, 'project'); mkdirSync(project); writeFileSync(join(project, 'keep.txt'), 'original');
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  const events = [];
  const ts = createForkTimeskip({ agent: bridge, dir: join(dir, 'ts'), notify: (type, data) => events.push(data), ...opts });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return { ts, events, project, dir, worker };
}
const until = async (fn, ms = 90_000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { const v = await fn(); if (v) return v; await new Promise(r => setTimeout(r, 100)); } throw new Error('timed out'); };

test('plan -> lever (with its why) -> A runs every step -> B forks after step 1 with an improvement plan -> A and B are compared, and Keep B changes the folder', { skip }, async (t) => {
  const r = await rig(t, 2);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  assert.ok(['queued', 'checkpointing'].includes(run.phase), 'a run starts at once and does not wait for the work');
  const done = await until(async () => { const s = await r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; });
  assert.equal(done.phase, 'completed', done.error);
  assert.equal(done.plan.steps.length, 3);
  assert.deepEqual([done.lever.step, done.lever.total, done.lever.defaulted], [2, 3, false]); assert.match(done.lever.why, /layout/);
  assert.deepEqual([done.a.state, done.a.step, done.a.total], ['done', 3, 3]);
  assert.equal(done.b.state, 'done'); assert.equal(done.b.plan.length, 2);
  assert.equal(done.needsUserReview, true);
  assert.match(done.activity.text, /^Both versions are ready/); assert.equal(done.b.note ?? null, null, 'no stale warning when B finished');
  assert.deepEqual(done.labels, { original: 'A', updated: 'B' });
  // events told the story in order
  const phases = r.events.map(e => e.phase);
  assert.ok(phases.indexOf('checkpointing') < phases.indexOf('generating') && phases.indexOf('generating') < phases.indexOf('completed'));
  assert.ok(r.events.some(e => e.lever && e.lever.step === 2), 'the lever and its reason were sent');
  assert.ok(r.events.some(e => e.a?.line && / — /.test(e.a.line)) && r.events.some(e => e.b?.line && / — /.test(e.b.line)), "A's and B's progress were sent");
  assert.ok(r.events.some(e => /^B, /.test(e.activity?.text ?? '')), 'the activity line names B');
  // B was copied from A at the fork and got the context attachment; the project is untouched
  assert.ok(existsSync(join(r.dir, 'ts', run.id, 'B', '.timeskip', 'context.md')));
  assert.match(readFileSync(join(r.dir, 'ts', run.id, 'B', '.timeskip', 'context.md'), 'utf8'), /Why this step: The layout/);
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
  // the compare is A against B
  const found = await r.ts.files(run.id);
  assert.ok(Array.isArray(found.files));
  // keep B, then put the original back
  const kept = await r.ts.apply({ id: run.id, which: 'b' });
  assert.equal(kept.applied, 'b');
  await assert.rejects(() => r.ts.apply({ id: run.id, which: 'a' }), /already in your files/);
  assert.deepEqual(await r.ts.apply({ id: run.id, restore: true }), { restored: true });
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
});

test('with one model slot B waits for A, says so, and still finishes', { skip }, async (t) => {
  const r = await rig(t, 1);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 1 });
  const done = await until(async () => { const s = await r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; });
  assert.equal(done.phase, 'completed', done.error);
  assert.ok(r.events.some(e => e.b?.waiting === true), 'B was shown as waiting');
  assert.ok(r.events.some(e => /B waited for A/.test(e.activity?.text ?? '')));
  assert.equal(done.b.state, 'done');
});

test('Stop ends both agents, removes the copies and leaves the folder alone', { skip }, async (t) => {
  const r = await rig(t, 2);
  const run = r.ts.start({ prompt: 'SCRIPT:planreply', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  await until(async () => (await r.ts.status(run.id)).a.state === 'running');
  assert.equal(await r.ts.stop(run.id), true);
  assert.equal((await r.ts.status(run.id)).phase, 'cancelled');
  assert.ok(!existsSync(join(r.dir, 'ts', run.id)));
  assert.equal(readFileSync(join(r.project, 'keep.txt'), 'utf8'), 'original');
  assert.equal(await r.ts.files(run.id), null);
});

test('a step about looking at the page in a browser is recognised, carries the no-hang rule, and the unattended note forbids windows', () => {
  assert.ok(isViewStep('Open goku.html in a browser to confirm rendering')); assert.ok(isViewStep('Preview the page in a window')); assert.ok(!isViewStep('Write the HTML file')); assert.ok(!isViewStep('Count the voxels'));
  const plan = { title: 'T', steps: [{ text: 'Write it' }, { text: 'Open it in a browser to check', detail: '' }] };
  assert.match(stepObjective(plan, 1), /Never wait for a program to close/); assert.match(stepObjective(plan, 1), /Start-Process/); assert.ok(!/Start-Process/.test(stepObjective(plan, 0)));
  assert.match(UNATTENDED, /Never open a visible window/);
});

test('a step that never finishes is stopped after the time limit and left as it is with a plain note; the version still completes', { skip }, async (t) => {
  const r = await rig(t, 2, { stepTimeoutMs: 4000 });
  const run = r.ts.start({ prompt: 'SCRIPT:planslow', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  const done = await until(async () => { const s = await r.ts.status(run.id); return ['completed', 'failed'].includes(s.phase) ? s : null; }, 150_000);
  assert.equal(done.phase, 'completed', done.error);
  assert.ok(r.events.some(e => /step 2 took too long and was left as it is/.test(e.activity?.text ?? '')), 'the person was told which step was left');
  assert.equal(done.a.state, 'done');
});

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function createMockForkRig(t, overrides = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-mock-'));
  const project = join(dir, 'project');
  mkdirSync(project, { recursive: true });
  writeFileSync(join(project, 'keep.txt'), 'original');

  const unhandled = [];
  const onUnhandled = reason => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);

  const plans = new Map();
  const trace = [];
  const stoppedChats = [];
  const forgottenChats = [];
  const events = [];

  const makeSteps = (prefix, count) => Array.from({ length: count }, (_, i) => ({
    id: `${prefix}-${i + 1}`,
    text: `${prefix} step ${i + 1}`,
    detail: '',
    state: 'pending',
  }));

  const agent = {
    async planCommand(opts) {
      trace.push(`planCommand:${opts.chatId}`);
      if (overrides.planCommand) {
        const handled = await overrides.planCommand(opts, { plans, makeSteps, trace });
        if (handled === true) return;
      }
      const isB = opts.chatId.endsWith(':B');
      plans.set(opts.chatId, {
        id: isB ? 'plan-b' : 'plan-a',
        title: isB ? 'Plan B' : 'Plan A',
        steps: makeSteps(isB ? 'B' : 'A', isB ? 2 : 3),
      });
    },
    planState(chatId) { return plans.get(chatId) ?? null; },
    setPlanBriefing() {},
    planControl() {},
    reopenPlan() {},
    resetSession() {},
    skipStep(chatId, at) {
      const p = plans.get(chatId);
      if (p?.steps[at]) p.steps[at].state = 'skipped';
    },
    async runTurn(opts) {
      trace.push(`runTurn:${opts.chatId}`);
      if (overrides.runTurn) return overrides.runTurn(opts, { trace });
      opts.onFrame?.({ type: 'delta', text: '{"step": 2, "why": "The first result exists here."}' });
    },
    async planGoal(opts) {
      trace.push(`planGoal:${opts.chatId}`);
      if (overrides.planGoal) return overrides.planGoal(opts, { plans, trace });
      const p = plans.get(opts.chatId);
      const next = p?.steps.findIndex(s => s.state !== 'done' && s.state !== 'skipped') ?? -1;
      if (next >= 0) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: next + 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
      }
    },
    async stop(chatId, opts) {
      stoppedChats.push({ chatId, opts });
      trace.push(`stop:${chatId}`);
      if (overrides.stop) return overrides.stop(chatId, opts, { trace });
      return { stopped: true };
    },
    forget(chatId) {
      forgottenChats.push(chatId);
      trace.push(`forget:${chatId}`);
    },
  };

  const tsDir = join(dir, 'ts');
  const ts = createForkTimeskip({
    agent,
    dir: tsDir,
    notify: (_type, data) => {
      events.push(data);
      trace.push(`phase:${data.phase}`);
    },
  });

  t.after(() => {
    process.off('unhandledRejection', onUnhandled);
    try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
  });

  return { ts, tsDir, project, dir, agent, plans, trace, stoppedChats, forgottenChats, events, unhandled };
}

test('mid-run branch B rejection while branch A is running never emits unhandledRejection and reports B failure cleanly', async (t) => {
  const aStep2Gate = deferred();
  const bRejected = deferred();
  let aStepCount = 0;

  const r = createMockForkRig(t, {
    async planCommand(opts) {
      if (opts.chatId.endsWith(':B')) {
        bRejected.resolve();
        throw new Error('branch B boom');
      }
      return false;
    },
    async planGoal(opts, { plans }) {
      const p = plans.get(opts.chatId);
      const next = p.steps.findIndex(s => s.state !== 'done');
      if (opts.chatId.endsWith(':A')) {
        aStepCount += 1;
        if (aStepCount === 2) await aStep2Gate.promise;
      }
      p.steps[next].state = 'done';
      opts.onFrame?.({ type: 'plan-step', index: next + 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
    },
  });

  const run = r.ts.start({ prompt: 'test mid-run b rejection', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  await bRejected.promise;
  // Let the event loop turn several times while branch A is still running so any unguarded rejection would surface.
  await new Promise(res => setTimeout(res, 40));
  aStep2Gate.resolve();

  const done = await until(async () => {
    const s = await r.ts.status(run.id);
    return ['completed', 'failed'].includes(s.phase) ? s : null;
  }, 5000);
  await until(() => r.forgottenChats.includes(`ts:${run.id}:B`), 5000);

  assert.equal(r.unhandled.length, 0, 'no unhandledRejection should be emitted');
  assert.equal(done.phase, 'completed');
  assert.equal(done.a.state, 'done');
  assert.equal(done.b.state, 'failed');
  assert.match(done.b.note ?? '', /B stopped: branch B boom/);
});

test('branch A failure after forking stops bChat and awaits branch B settlement before failed phase and agent.forget', async (t) => {
  const bEnteredGoal = deferred();
  const bUnwind = deferred();
  let bGoalCalls = 0;
  let aStepCount = 0;

  const r = createMockForkRig(t, {
    async planGoal(opts, { plans, trace }) {
      const p = plans.get(opts.chatId);
      const next = p.steps.findIndex(s => s.state !== 'done');
      if (opts.chatId.endsWith(':B')) {
        bGoalCalls += 1;
        bEnteredGoal.resolve();
        await bUnwind.promise;
        trace.push('b:settled');
        return;
      }
      aStepCount += 1;
      if (aStepCount === 1) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
        return;
      }
      // Wait until B is actively running its step, then fail A.
      await bEnteredGoal.promise;
      throw new Error('branch A step 2 failed');
    },
    async stop(chatId) {
      if (chatId.endsWith(':B')) {
        // Simulate asynchronous unwind after stop is requested.
        setTimeout(() => bUnwind.resolve(), 25);
      }
      return { stopped: true };
    },
  });

  const run = r.ts.start({ prompt: 'test a failure after fork', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  const done = await until(async () => {
    const s = await r.ts.status(run.id);
    return ['completed', 'failed'].includes(s.phase) ? s : null;
  }, 5000);
  await until(() => r.forgottenChats.includes(`ts:${run.id}:B`), 5000);

  const bChat = `ts:${run.id}:B`;
  assert.equal(r.unhandled.length, 0, 'no unhandledRejection should be emitted');
  assert.equal(done.phase, 'failed');
  assert.match(done.error ?? '', /branch A step 2 failed/);
  assert.equal(bGoalCalls, 1, 'branch B must not start another step after abort');
  assert.ok(r.stoppedChats.some(s => s.chatId === bChat), 'agent.stop(bChat) must be called');

  const stopIdx = r.trace.indexOf(`stop:${bChat}`);
  const bSettledIdx = r.trace.indexOf('b:settled');
  const failedPhaseIdx = r.trace.indexOf('phase:failed');
  const forgetBIdx = r.trace.indexOf(`forget:${bChat}`);
  assert.ok(stopIdx >= 0 && bSettledIdx > stopIdx, 'bChat stop must trigger branch B settlement');
  assert.ok(failedPhaseIdx > bSettledIdx, 'branch B must settle before run enters failed phase');
  assert.ok(forgetBIdx > bSettledIdx, 'branch B must settle before agent.forget(bChat)');
});

test('branch A failure skips agent.stop(bChat) and preserves branch B state when branch B already settled', async (t) => {
  const bFinished = deferred();
  let aStepCount = 0;

  const r = createMockForkRig(t, {
    async planGoal(opts, { plans }) {
      const p = plans.get(opts.chatId);
      const next = p.steps.findIndex(s => s.state !== 'done');
      if (opts.chatId.endsWith(':B')) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: next + 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
        if (next === p.steps.length - 1) setTimeout(() => bFinished.resolve(), 15);
        return;
      }
      aStepCount += 1;
      if (aStepCount === 1) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
        return;
      }
      await bFinished.promise;
      throw new Error('branch A failed after B done');
    },
  });

  const run = r.ts.start({ prompt: 'test a failure after b settled', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  const done = await until(async () => {
    const s = await r.ts.status(run.id);
    return ['completed', 'failed'].includes(s.phase) ? s : null;
  }, 5000);
  await until(() => r.forgottenChats.includes(`ts:${run.id}:B`), 5000);

  const bChat = `ts:${run.id}:B`;
  assert.equal(r.unhandled.length, 0);
  assert.equal(done.phase, 'failed');
  assert.equal(done.b.state, 'done', 'already-completed branch B state must not be overwritten');
  assert.equal(r.stoppedChats.some(s => s.chatId === bChat), false, 'agent.stop(bChat) should be skipped when B already settled');
});

test('branch A failure still awaits branch B settlement if agent.stop(bChat) rejects', async (t) => {
  const bEnteredGoal = deferred();
  const bUnwind = deferred();
  let aStepCount = 0;

  const r = createMockForkRig(t, {
    async planGoal(opts, { plans, trace }) {
      const p = plans.get(opts.chatId);
      const next = p.steps.findIndex(s => s.state !== 'done');
      if (opts.chatId.endsWith(':B')) {
        bEnteredGoal.resolve();
        await bUnwind.promise;
        trace.push('b:settled');
        return;
      }
      aStepCount += 1;
      if (aStepCount === 1) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
        return;
      }
      await bEnteredGoal.promise;
      throw new Error('branch A failed');
    },
    async stop(chatId) {
      if (chatId.endsWith(':B')) {
        setTimeout(() => bUnwind.resolve(), 25);
        throw new Error('stop rpc timeout');
      }
      return { stopped: true };
    },
  });

  const run = r.ts.start({ prompt: 'test stop error during cleanup', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  const done = await until(async () => {
    const s = await r.ts.status(run.id);
    return ['completed', 'failed'].includes(s.phase) ? s : null;
  }, 5000);
  await until(() => r.forgottenChats.includes(`ts:${run.id}:B`), 5000);

  const bChat = `ts:${run.id}:B`;
  assert.equal(r.unhandled.length, 0);
  assert.equal(done.phase, 'failed');
  const bSettledIdx = r.trace.indexOf('b:settled');
  const forgetBIdx = r.trace.indexOf(`forget:${bChat}`);
  assert.ok(bSettledIdx >= 0 && forgetBIdx > bSettledIdx, 'branch B must settle before agent.forget even when agent.stop rejects');
});

test('active stop(id) after forking awaits branch B settlement before agent.forget and run directory removal', async (t) => {
  const bEnteredGoal = deferred();
  const aStep2Blocked = deferred();
  const bUnwind = deferred();
  let aStepCount = 0;
  let bDirExistedAtSettlement = false;

  const r = createMockForkRig(t, {
    async planGoal(opts, { plans, trace }) {
      const p = plans.get(opts.chatId);
      const next = p.steps.findIndex(s => s.state !== 'done');
      if (opts.chatId.endsWith(':B')) {
        bEnteredGoal.resolve();
        await bUnwind.promise;
        bDirExistedAtSettlement = existsSync(opts.workspacePath);
        trace.push('b:settled');
        throw new Error('B cancelled');
      }
      aStepCount += 1;
      if (aStepCount === 1) {
        p.steps[next].state = 'done';
        opts.onFrame?.({ type: 'plan-step', index: 1, total: p.steps.length, text: p.steps[next].text, line: p.steps[next].text, state: 'done', summary: 'ok' });
        return;
      }
      await aStep2Blocked.promise;
    },
    async stop(chatId) {
      if (chatId.endsWith(':A')) aStep2Blocked.resolve();
      if (chatId.endsWith(':B')) {
        // Resolve stop RPC immediately while B's turn still takes a few ms to unwind, exercising finally's await bDone.
        setTimeout(() => bUnwind.resolve(), 30);
      }
      return { stopped: true };
    },
  });

  const run = r.ts.start({ prompt: 'test active stop after fork', workspace: r.project, choice: { instanceId: 'i' }, slots: 2 });
  await bEnteredGoal.promise;

  const stopped = await r.ts.stop(run.id);
  const bChat = `ts:${run.id}:B`;
  assert.equal(stopped, true);
  assert.equal(r.unhandled.length, 0, 'no unhandledRejection should be emitted on stop');
  assert.equal((await r.ts.status(run.id)).phase, 'cancelled');
  assert.equal(bDirExistedAtSettlement, true, 'run directory must still exist until branch B settles');
  assert.equal(existsSync(join(r.tsDir, run.id)), false, 'run directory must be removed after stop resolves');
  const bSettledIdx = r.trace.indexOf('b:settled');
  const forgetBIdx = r.trace.indexOf(`forget:${bChat}`);
  assert.ok(bSettledIdx >= 0 && forgetBIdx > bSettledIdx, 'branch B must settle before agent.forget(bChat)');
});

function trySymlink(t, target, linkPath, type) {
  try {
    symlinkSync(target, linkPath, type);
    return true;
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return false;
    }
    throw err;
  }
}

function seedCompletedForkRun({ tsDir, runId, workspace, aFiles = {}, bFiles = null }) {
  const runDir = join(tsDir, runId);
  const aRoot = join(runDir, 'A');
  mkdirSync(aRoot, { recursive: true });
  for (const [rel, content] of Object.entries(aFiles)) {
    const full = join(aRoot, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, content);
  }
  let bMeta = null;
  if (bFiles) {
    const bRoot = join(runDir, 'B');
    mkdirSync(bRoot, { recursive: true });
    for (const [rel, content] of Object.entries(bFiles)) {
      const full = join(bRoot, rel);
      mkdirSync(dirname(full), { recursive: true });
      writeFileSync(full, content);
    }
    bMeta = { state: 'done', root: bRoot };
  }
  const nowSec = Math.floor(Date.now() / 1000);
  writeFileSync(join(runDir, 'run.json'), JSON.stringify({
    id: runId,
    kind: 'fork',
    phase: 'completed',
    workspace,
    prompt: 'test containment',
    startedAt: nowSec - 10,
    finishedAt: nowSec,
    decision: null,
    error: null,
    plan: { id: 'p1', title: 'P', steps: [{ id: 's1', text: 'step 1' }, { id: 's2', text: 'step 2' }] },
    lever: null,
    a: { state: 'done', root: aRoot },
    b: bMeta,
    activity: null,
  }));
  return runDir;
}

test('copyProject skips symlinks resolving outside source and broken symlinks while keeping in-root symlinks contained', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cp-symlink-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const outside = join(dir, 'outside');
  const from = join(dir, 'from');
  const to = join(dir, 'to');
  mkdirSync(outside, { recursive: true });
  mkdirSync(join(from, 'src'), { recursive: true });
  const outsideFile = join(outside, 'secret.txt');
  const insideFile = join(from, 'src', 'a.txt');
  writeFileSync(outsideFile, 'OUTSIDE_SECRET');
  writeFileSync(insideFile, 'INSIDE_DATA');

  if (!trySymlink(t, outsideFile, join(from, 'outside-link.txt'), 'file')) return;
  if (!trySymlink(t, join(outside, 'missing.txt'), join(from, 'broken-link.txt'), 'file')) return;
  if (!trySymlink(t, insideFile, join(from, 'inside-abs-link.txt'), 'file')) return;
  if (!trySymlink(t, join('src', 'a.txt'), join(from, 'inside-rel-link.txt'), 'file')) return;

  await copyProject(from, to);

  assert.equal(readFileSync(join(to, 'src', 'a.txt'), 'utf8'), 'INSIDE_DATA');
  assert.throws(() => lstatSync(join(to, 'outside-link.txt')), { code: 'ENOENT' }, 'outside symlink must be skipped');
  assert.throws(() => lstatSync(join(to, 'broken-link.txt')), { code: 'ENOENT' }, 'broken symlink must be skipped');

  const expectedRealInside = realpathSync(join(to, 'src', 'a.txt'));
  assert.ok(lstatSync(join(to, 'inside-abs-link.txt')).isSymbolicLink());
  assert.equal(realpathSync(join(to, 'inside-abs-link.txt')), expectedRealInside, 'in-root absolute symlink must be rewritten inside destination');
  assert.ok(lstatSync(join(to, 'inside-rel-link.txt')).isSymbolicLink());
  assert.equal(realpathSync(join(to, 'inside-rel-link.txt')), expectedRealInside);
});

test('apply rejects file symlinks, directory symlinks, newly created files under symlinked directories, and broken symlinks without partial writes', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-contain-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const outside = join(dir, 'outside');
  const outsideDir = join(outside, 'canary-dir');
  mkdirSync(outsideDir, { recursive: true });
  const canaryFile = join(outside, 'canary-file.txt');
  const canaryNestedExisting = join(outsideDir, 'existing.txt');
  writeFileSync(canaryFile, 'ORIGINAL_OUTSIDE_FILE_CANARY');
  writeFileSync(canaryNestedExisting, 'ORIGINAL_OUTSIDE_DIR_CANARY');

  // Case 1: file symlink pointing outside workspace
  {
    const workspace = join(dir, 'ws-file');
    const tsDir = join(dir, 'ts-file');
    mkdirSync(workspace, { recursive: true });
    writeFileSync(join(workspace, 'normal.txt'), 'original-normal');
    if (!trySymlink(t, canaryFile, join(workspace, 'link.txt'), 'file')) return;
    seedCompletedForkRun({
      tsDir,
      runId: 'run-file-link',
      workspace,
      aFiles: { 'normal.txt': 'modified-normal', 'link.txt': 'INERT_CANARY_OVERWRITE_FILE' },
    });
    const ts = createForkTimeskip({ agent: {}, dir: tsDir });
    await assert.rejects(() => ts.apply({ id: 'run-file-link', which: 'a', restore: false }), /symlink/i);
    assert.equal(readFileSync(canaryFile, 'utf8'), 'ORIGINAL_OUTSIDE_FILE_CANARY');
    assert.equal(readFileSync(join(workspace, 'normal.txt'), 'utf8'), 'original-normal', 'no partial writes on rejected apply');
    assert.equal(existsSync(join(tsDir, 'run-file-link', 'rollback')), false, 'no rollback directory left behind');
  }

  // Case 2: directory symlink pointing outside workspace (existing file + newly created nested file)
  {
    const workspace = join(dir, 'ws-dir');
    const tsDir = join(dir, 'ts-dir');
    mkdirSync(workspace, { recursive: true });
    writeFileSync(join(workspace, 'normal.txt'), 'original-normal');
    if (!trySymlink(t, outsideDir, join(workspace, 'linked_dir'), 'dir')) return;
    seedCompletedForkRun({
      tsDir,
      runId: 'run-dir-link',
      workspace,
      aFiles: {
        'normal.txt': 'modified-normal',
        'linked_dir/existing.txt': 'OVERWRITE_EXISTING',
        'linked_dir/sub/nested.txt': 'INERT_CANARY_OVERWRITE_DIR',
      },
    });
    const ts = createForkTimeskip({ agent: {}, dir: tsDir });
    await assert.rejects(() => ts.apply({ id: 'run-dir-link', which: 'a', restore: false }), /symlink/i);
    assert.equal(readFileSync(canaryNestedExisting, 'utf8'), 'ORIGINAL_OUTSIDE_DIR_CANARY');
    assert.equal(existsSync(join(outsideDir, 'sub', 'nested.txt')), false, 'newly created file under symlinked dir must be blocked');
    assert.equal(readFileSync(join(workspace, 'normal.txt'), 'utf8'), 'original-normal', 'no partial writes on rejected apply');
  }

  // Case 3: broken symlink pointing outside workspace
  {
    const workspace = join(dir, 'ws-broken');
    const tsDir = join(dir, 'ts-broken');
    mkdirSync(workspace, { recursive: true });
    writeFileSync(join(workspace, 'normal.txt'), 'original-normal');
    const missingOutside = join(outside, 'does-not-exist.txt');
    if (!trySymlink(t, missingOutside, join(workspace, 'broken.txt'), 'file')) return;
    seedCompletedForkRun({
      tsDir,
      runId: 'run-broken-link',
      workspace,
      aFiles: { 'normal.txt': 'modified-normal', 'broken.txt': 'CREATE_THROUGH_BROKEN_SYMLINK' },
    });
    const ts = createForkTimeskip({ agent: {}, dir: tsDir });
    await assert.rejects(() => ts.apply({ id: 'run-broken-link', which: 'a', restore: false }), /symlink/i);
    assert.equal(existsSync(missingOutside), false, 'broken symlink target must not be created');
    assert.equal(readFileSync(join(workspace, 'normal.txt'), 'utf8'), 'original-normal');
  }
});

test('apply and restore succeed for nested non-existent subdirectories under a valid workspace without false rejections', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-nested-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workspace = join(dir, 'workspace');
  const tsDir = join(dir, 'ts');
  mkdirSync(workspace, { recursive: true });
  writeFileSync(join(workspace, 'keep.txt'), 'original');

  seedCompletedForkRun({
    tsDir,
    runId: 'run-nested',
    workspace,
    aFiles: {
      'keep.txt': 'updated',
      'newdir/deep/created.txt': 'hello nested',
    },
  });

  const ts = createForkTimeskip({ agent: {}, dir: tsDir });
  const applied = await ts.apply({ id: 'run-nested', which: 'a', restore: false });
  assert.equal(applied.applied, 'a');
  assert.equal(applied.files, 2);
  assert.equal(readFileSync(join(workspace, 'keep.txt'), 'utf8'), 'updated');
  assert.equal(readFileSync(join(workspace, 'newdir', 'deep', 'created.txt'), 'utf8'), 'hello nested');

  const restored = await ts.apply({ id: 'run-nested', which: 'a', restore: true });
  assert.deepEqual(restored, { restored: true });
  assert.equal(readFileSync(join(workspace, 'keep.txt'), 'utf8'), 'original');
  assert.equal(existsSync(join(workspace, 'newdir', 'deep', 'created.txt')), false);
});

test('apply restore rejects symlink escapes during rollback copy and index.created cleanup without modifying external canaries', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-restore-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const outside = join(dir, 'outside');
  const outsideDir = join(outside, 'canary-dir');
  const workspace = join(dir, 'workspace');
  const tsDir = join(dir, 'ts');
  mkdirSync(outsideDir, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  const canaryFile = join(outside, 'canary-file.txt');
  const outsideCreated = join(outsideDir, 'created.txt');
  writeFileSync(canaryFile, 'ORIGINAL_OUTSIDE_FILE_CANARY');
  writeFileSync(outsideCreated, 'OUTSIDE_CREATED_CANARY');
  writeFileSync(join(workspace, 'keep.txt'), 'original');

  seedCompletedForkRun({
    tsDir,
    runId: 'run-restore',
    workspace,
    aFiles: {
      'keep.txt': 'updated',
      'sub/created.txt': 'created-in-ws',
    },
  });

  const ts = createForkTimeskip({ agent: {}, dir: tsDir });
  await ts.apply({ id: 'run-restore', which: 'a', restore: false });
  assert.equal(readFileSync(join(workspace, 'keep.txt'), 'utf8'), 'updated');
  assert.equal(readFileSync(join(workspace, 'sub', 'created.txt'), 'utf8'), 'created-in-ws');

  // Case 1: workspace/keep.txt replaced by symlink to external canary before restore
  rmSync(join(workspace, 'keep.txt'));
  if (!trySymlink(t, canaryFile, join(workspace, 'keep.txt'), 'file')) return;
  await assert.rejects(() => ts.apply({ id: 'run-restore', which: 'a', restore: true }), /symlink/i);
  assert.equal(readFileSync(canaryFile, 'utf8'), 'ORIGINAL_OUTSIDE_FILE_CANARY', 'external canary must not be overwritten during restore');
  assert.equal(existsSync(join(workspace, 'sub', 'created.txt')), true, 'created file must not be deleted when restore aborts');

  // Case 2: workspace/sub replaced by directory symlink to external dir before restore
  rmSync(join(workspace, 'keep.txt'));
  writeFileSync(join(workspace, 'keep.txt'), 'updated');
  rmSync(join(workspace, 'sub'), { recursive: true, force: true });
  if (!trySymlink(t, outsideDir, join(workspace, 'sub'), 'dir')) return;
  await assert.rejects(() => ts.apply({ id: 'run-restore', which: 'a', restore: true }), /symlink/i);
  assert.equal(readFileSync(outsideCreated, 'utf8'), 'OUTSIDE_CREATED_CANARY', 'external file must not be deleted via symlinked directory');
  assert.equal(readFileSync(join(workspace, 'keep.txt'), 'utf8'), 'updated', 'restore must abort before mutating keep.txt');

  // Case 3: tampered rollback/.index.json containing path traversal
  rmSync(join(workspace, 'sub'));
  writeFileSync(join(tsDir, 'run-restore', 'rollback', '.index.json'), JSON.stringify({ created: ['../outside/canary-file.txt'] }));
  await assert.rejects(() => ts.apply({ id: 'run-restore', which: 'a', restore: true }), /escapes/i);
  assert.equal(readFileSync(canaryFile, 'utf8'), 'ORIGINAL_OUTSIDE_FILE_CANARY', 'external canary must not be deleted via path traversal');
  assert.equal(readFileSync(join(workspace, 'keep.txt'), 'utf8'), 'updated');
});

test('POST /api/timeskip/apply returns HTTP 400 and leaves external canary files unchanged when workspace contains symlinks', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsf-http-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const outside = join(dir, 'outside');
  const outsideDir = join(outside, 'canary-dir');
  const forkDir = join(home, 'data', 'timeskip-fork');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });
  mkdirSync(outsideDir, { recursive: true });
  mkdirSync(forkDir, { recursive: true });

  const canaryFile = join(outside, 'canary-file.txt');
  writeFileSync(canaryFile, 'ORIGINAL_OUTSIDE_FILE_CANARY');
  if (!trySymlink(t, canaryFile, join(workspace, 'link.txt'), 'file')) return;
  if (!trySymlink(t, outsideDir, join(workspace, 'linked_dir'), 'dir')) return;

  const runId = 'deadbeef99887766';
  seedCompletedForkRun({
    tsDir: forkDir,
    runId,
    workspace,
    aFiles: {
      'link.txt': 'INERT_CANARY_OVERWRITE_FILE',
      'linked_dir/nested.txt': 'INERT_CANARY_OVERWRITE_DIR',
    },
  });

  const hostDir = resolve(import.meta.dirname, '..');
  const port = await new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_WORKSPACE: workspace,
    USERPROFILE: user,
    HOME: user,
    STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: join(home, 'components'),
  };
  const child = spawn(process.execPath, [join(hostDir, 'server', 'index.mjs')], { cwd: hostDir, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = '';
  child.stdout.on('data', d => { log += d; });
  child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode !== null) return;
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
    else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`${base}/api/workspaces`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-400)}`);
    await new Promise(r => setTimeout(r, 200));
  }

  const res = await fetch(`${base}/api/timeskip/apply`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ id: runId, which: 'a', restore: false }),
  });
  assert.equal(res.status, 400);
  const body = await res.text();
  assert.match(body, /symlink/i);
  assert.equal(readFileSync(canaryFile, 'utf8'), 'ORIGINAL_OUTSIDE_FILE_CANARY');
  assert.equal(existsSync(join(outsideDir, 'nested.txt')), false);
});
