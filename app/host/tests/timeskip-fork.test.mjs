// Time-skip v2: plan, lever, A all the way, B forked at the lever with an improvement plan, compare, keep.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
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
