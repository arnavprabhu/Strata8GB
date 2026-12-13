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

async function rig(t, extraEnv = {}) {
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
