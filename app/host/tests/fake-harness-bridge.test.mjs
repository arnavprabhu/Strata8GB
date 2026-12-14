/**
 * Deterministic end-to-end agent-bridge tests backed by tests/helpers/fake-harness.mjs.
 * Runs in CI without STRATA_HARNESS_DIR, a real model, or network access.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));

function fakeHarnessDir(root) {
  const dir = join(root, 'harness');
  mkdirSync(join(dir, 'lib'), { recursive: true });
  mkdirSync(join(dir, 'node_modules'), { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'fake-harness', version: '0.0.0-test', type: 'module' }));
  copyFileSync(new URL('./helpers/fake-harness.mjs', import.meta.url), join(dir, 'lib', 'bin.js'));
  return dir;
}

async function rig(t, extraEnv = {}, bridgeOpts = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-fake-bridge-'));
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });
  const goals = [];
  const bridge = createAgentBridge({
    dataDir: join(root, 'data'),
    localInstances: () => [{ id: 'inst', label: 'Fake', baseUrl: 'http://127.0.0.1:9', modelId: 'fake-model', context: 32768 }],
    connections: () => [],
    env: { ...process.env, STRATA_HARNESS_DIR: fakeHarnessDir(root), ...extraEnv },
    startTimeoutMs: 20_000,
    onGoal: (chatId, goal) => goals.push({ chatId, goal }),
    ...bridgeOpts,
  });
  t.after(async () => {
    await bridge.close();
    try { rmSync(root, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
  });
  const collect = () => {
    const frames = [];
    const onFrame = f => frames.push(f);
    const text = () => frames.filter(f => f.type === 'delta').map(f => f.text).join('');
    return { frames, onFrame, text };
  };
  const until = async (fn, ms = 8000) => {
    const t0 = Date.now();
    while (!fn() && Date.now() - t0 < ms) await sleep(20);
    return fn();
  };
  return { bridge, ws, goals, collect, until };
}

test('fake-harness: tool call and tool result events stream through the bridge as agent-tool frames', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-tool', message: 'SCRIPT:tool', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  const toolFrames = out.frames.filter(f => f.type === 'agent-tool');
  assert.ok(toolFrames.length >= 2, `expected running and finished tool frames, got ${toolFrames.length}`);
  assert.equal(toolFrames[0].tool.state, 'running');
  assert.equal(toolFrames.at(-1).tool.state, 'done');
  assert.equal(out.text(), 'Read README.md successfully. ');
  assert.equal(out.frames.at(-1).type, 'done');
});

test('fake-harness: reasoning-delta chunks stream before final text deltas', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-think', message: 'SCRIPT:thinking', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  const reasoning = out.frames.filter(f => f.type === 'reasoning').map(f => f.text).join('');
  assert.match(reasoning, /Analyzing the workspace state/);
  assert.equal(out.text(), 'Here is the reasoned answer. ');
  assert.equal(out.frames.at(-1).type, 'done');
});

test('fake-harness: stop() cancels an in-flight slow turn cleanly via session/cancel', async t => {
  const r = await rig(t, { FAKE_HARNESS_SLOW_MS: '250' });
  const out = r.collect();
  const running = r.bridge.runTurn({ chatId: 'chat-cancel', message: 'SCRIPT:slow', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  assert.equal(await r.until(() => out.frames.filter(f => f.type === 'delta').length >= 2), true);
  const stopRes = await r.bridge.stop('chat-cancel');
  assert.equal(stopRes.stopped, true);
  await running;
  assert.equal(r.bridge.isRunning('chat-cancel'), false);
  assert.ok(out.text().length < 'alpha bravo charlie delta echo foxtrot golf hotel '.length, 'stopped turn emitted partial text');
});

test('fake-harness: /compact reduces session context and reports before/after summary', async t => {
  const r = await rig(t);
  const first = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-compact', message: 'Hello world', workspacePath: r.ws, mode: 'bypass', onFrame: first.onFrame });
  assert.equal(first.text(), 'Echo: Hello world');

  const compact = r.collect();
  await r.bridge.compactCommand({ chatId: 'chat-compact', onFrame: compact.onFrame });
  assert.match(compact.text(), /summarised|summarized|smaller|%/i);
  assert.equal(compact.frames.at(-1).type, 'done');
});

test('fake-harness: goal lifecycle (create, get, pause, edit, resume, clear) works through bridge RPCs', async t => {
  const r = await rig(t);
  const start = r.collect();
  await r.bridge.goalCommand({ chatId: 'chat-goal', line: 'Ship the test suite', workspacePath: r.ws, mode: 'bypass', onFrame: start.onFrame });
  assert.match(start.text(), /Working on goal: Ship the test suite/);

  const active = await r.bridge.goalState('chat-goal');
  assert.equal(active?.objective, 'Ship the test suite');
  assert.equal(active?.phase, 'active');

  const paused = await r.bridge.goalControl({ chatId: 'chat-goal', action: 'pause' });
  assert.equal(paused.goal?.phase, 'paused');

  const edited = await r.bridge.goalControl({ chatId: 'chat-goal', action: 'edit', text: 'Ship the expanded test suite' });
  assert.equal(edited.goal?.objective, 'Ship the expanded test suite');

  const resumed = r.collect();
  await r.bridge.goalCommand({ chatId: 'chat-goal', line: 'resume', workspacePath: r.ws, mode: 'bypass', onFrame: resumed.onFrame });
  assert.match(resumed.text(), /Resumed goal: Ship the expanded test suite/);

  const cleared = await r.bridge.goalControl({ chatId: 'chat-goal', action: 'clear' });
  assert.equal(cleared.goal, null);
  assert.equal(await r.bridge.goalState('chat-goal'), null);
});

test('fake-harness: gateway error turn ends without hanging the bridge', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-err', message: 'SCRIPT:error', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  assert.equal(r.bridge.isRunning('chat-err'), false);
  assert.ok(out.frames.some(f => f.type === 'done' || f.type === 'error'));
});

test('fake-harness: manual mode holds write tool for approval and runs once approved', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({
    chatId: 'chat-approve',
    message: 'SCRIPT:approval',
    workspacePath: r.ws,
    mode: 'manual',
    onFrame: f => {
      out.onFrame(f);
      if (f.type === 'agent-tool' && f.tool.state === 'proposed') {
        void r.bridge.approve({ chatId: 'chat-approve', callId: f.tool.id, decision: 'approve' });
      }
    },
  });
  const toolStates = out.frames.filter(f => f.type === 'agent-tool').map(f => f.tool.state);
  assert.ok(toolStates.includes('proposed'), `expected proposed state, got ${toolStates}`);
  assert.equal(toolStates.at(-1), 'done');
  assert.equal(out.frames.filter(f => f.type === 'agent-tool').at(-1).tool.approved, true);
  assert.match(out.text(), /Approved and wrote note\.txt/);
  assert.equal(out.frames.find(f => f.type === 'start')?.mode, 'manual');
  assert.equal(out.frames.at(-1).type, 'done');
});

test('fake-harness: manual mode denial blocks tool and settles cleanly', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({
    chatId: 'chat-deny',
    message: 'SCRIPT:approval',
    workspacePath: r.ws,
    mode: 'manual',
    onFrame: f => {
      out.onFrame(f);
      if (f.type === 'agent-tool' && f.tool.state === 'proposed') {
        void r.bridge.approve({ chatId: 'chat-deny', callId: f.tool.id, decision: 'deny' });
      }
    },
  });
  const toolStates = out.frames.filter(f => f.type === 'agent-tool').map(f => f.tool.state);
  assert.ok(toolStates.includes('proposed'));
  assert.equal(toolStates.at(-1), 'denied');
  assert.match(out.text(), /Tool write was denied/);
  assert.equal(out.frames.at(-1).type, 'done');
});

test('fake-harness: plan mode denies without asking and bypass mode runs without asking', async t => {
  const r = await rig(t);
  const planOut = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-modes', message: 'SCRIPT:approval', workspacePath: r.ws, mode: 'plan', onFrame: planOut.onFrame });
  const planStates = planOut.frames.filter(f => f.type === 'agent-tool').map(f => f.tool.state);
  assert.equal(planStates.includes('proposed'), false, 'plan mode never prompts for approval');
  assert.equal(planStates.at(-1), 'denied');
  assert.equal(planOut.frames.find(f => f.type === 'start')?.mode, 'plan');

  const bypassOut = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-modes', message: 'SCRIPT:approval', workspacePath: r.ws, mode: 'bypass', onFrame: bypassOut.onFrame });
  const bypassStates = bypassOut.frames.filter(f => f.type === 'agent-tool').map(f => f.tool.state);
  assert.equal(bypassStates.includes('proposed'), false, 'bypass mode runs without prompting');
  assert.equal(bypassStates.at(-1), 'done');
  assert.match(bypassOut.text(), /Wrote note\.txt directly in bypass mode/);
  assert.equal(bypassOut.frames.find(f => f.type === 'start')?.mode, 'bypass');
});

test('fake-harness: unconfirmed permission projection fails closed instead of running with unknown mode', async t => {
  const r = await rig(t);
  writeFileSync(join(r.ws, '.fake-reject-mode'), '1');
  const out = r.collect();
  await assert.rejects(
    () => r.bridge.runTurn({ chatId: 'chat-mode-fail', message: 'Hello', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame }),
    err => err?.code === 'mode-unavailable' && /could not set this chat to Bypass mode/i.test(err.message),
  );
  assert.equal(out.text(), '');
});

test('fake-harness: large context turn followed by /compact reports context reduction', async t => {
  const r = await rig(t);
  const large = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-ctx', message: 'SCRIPT:large', workspacePath: r.ws, mode: 'bypass', onFrame: large.onFrame });
  assert.match(large.text(), /Processed large context payload/);

  const compact = r.collect();
  await r.bridge.compactCommand({ chatId: 'chat-ctx', onFrame: compact.onFrame });
  assert.match(compact.text(), /summarised|summarized|smaller|%/i);
  assert.equal(compact.frames.at(-1).type, 'done');
});

test('fake-harness: subagent child streams status rows, tokens, and completion back to parent turn', async t => {
  const r = await rig(t);
  const out = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-kids', message: 'SCRIPT:subagent', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  const agentFrames = out.frames.filter(f => f.type === 'agent');
  assert.ok(agentFrames.length >= 2, `expected child agent frames, got ${agentFrames.length}`);
  assert.equal(agentFrames[0].agent.name, 'Helper 1');
  const lastChild = agentFrames.at(-1).agent;
  assert.equal(lastChild.status, 'completed');
  assert.equal(lastChild.description, 'All checks passed.');
  assert.ok(lastChild.tokens >= 150, `expected child token count >= 150, got ${lastChild.tokens}`);
  assert.match(out.text(), /Helper 1 reported all checks passed/);
  assert.equal(out.frames.at(-1).type, 'done');
});

test('fake-harness: watchdog cancels a silent turn with a plain error and subsequent turns recover', async t => {
  const r = await rig(t, {}, { stallMs: 700, stallToolMs: 2000 });
  const stalled = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-wd', message: 'SCRIPT:hang', workspacePath: r.ws, mode: 'bypass', onFrame: stalled.onFrame });
  const err = stalled.frames.find(f => f.type === 'error');
  assert.ok(err, 'watchdog emits an error frame');
  assert.match(err.message, /stopped answering/i);
  assert.equal(r.bridge.isRunning('chat-wd'), false);

  const next = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-wd', message: 'Back online', workspacePath: r.ws, mode: 'bypass', onFrame: next.onFrame });
  assert.equal(next.text(), 'Echo: Back online');
  assert.equal(next.frames.at(-1).type, 'done');
});

test('fake-harness: engineProgress extends watchdog grace period until engine goes quiet', async t => {
  const started = Date.now();
  const r = await rig(t, {}, {
    stallMs: 600,
    stallToolMs: 2000,
    engineGraceMs: 10_000,
    engineProgress: () => (Date.now() - started < 1400 ? `reading:${Date.now()}` : null),
  });
  const out = r.collect();
  await r.bridge.runTurn({ chatId: 'chat-wd-grace', message: 'SCRIPT:hang', workspacePath: r.ws, mode: 'bypass', onFrame: out.onFrame });
  assert.ok(Date.now() - started >= 1400, 'watchdog waited while engineProgress was advancing');
  const err = out.frames.find(f => f.type === 'error');
  assert.ok(err, 'watchdog fired once engineProgress went quiet');
  assert.match(err.message, /stopped answering/i);
});
