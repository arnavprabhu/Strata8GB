/**
 * Unit tests for async workspace deliverable tracking (`snapshotAsync`, `sweepAsync`, lazy Buffer decoding,
 * AbortSignal cancellation) and versioned/serialized async skill sync (`materializeSkillsAsync`,
 * `copySkillExtrasAsync`, `createSkillSync`).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DeliverableTracker, FolderClaims } from '../server/agent/deliverables.mjs';
import { SKILLS_REMOVED, copySkillExtrasAsync, createSkillSync, materializeSkills, materializeSkillsAsync, skillFileText } from '../server/skill-files.mjs';

const NL = '\n';
const scratch = prefix => mkdtempSync(join(tmpdir(), prefix));
const cleanup = dir => { try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } };
const put = (file, text) => { mkdirSync(join(file, '..'), { recursive: true }); writeFileSync(file, text); };

test('snapshotAsync and sweepAsync produce identical deliverable results to sync snapshot and sweep on created, changed, binary, excluded, and truncated trees', async () => {
  const dirSync = scratch('strata-dl-sync-');
  const dirAsync = scratch('strata-dl-async-');
  try {
    const setupTree = root => {
      const ws = join(root, 'ws');
      const excluded = join(ws, 'Temp');
      const forbidden = join(ws, 'engine');
      for (const d of [ws, excluded, forbidden, join(ws, 'src'), join(ws, '.git'), join(ws, 'node_modules')]) mkdirSync(d, { recursive: true });
      writeFileSync(join(ws, 'notes.md'), ['one', 'two', 'three', ''].join(NL));
      writeFileSync(join(ws, 'empty.txt'), '');
      writeFileSync(join(ws, 'src', 'keep.js'), 'const a = 1;\nconst b = 2;\n');
      writeFileSync(join(ws, 'raw.bin'), Buffer.from([0, 1, 2, 3, 4]));
      writeFileSync(join(ws, 'fake.txt'), Buffer.from([65, 66, 0, 67])); // NUL byte -> binary
      return { ws, excluded, forbidden };
    };
    const mutateTree = ({ ws, excluded, forbidden }) => {
      writeFileSync(join(ws, 'notes.md'), ['one', 'TWO', 'three', 'four', ''].join(NL));
      writeFileSync(join(ws, 'empty.txt'), 'first line\n');
      writeFileSync(join(ws, 'page.html'), ['<h1>x</h1>', '<p>y</p>', ''].join(NL));
      mkdirSync(join(ws, 'out'), { recursive: true });
      writeFileSync(join(ws, 'out', 'data.csv'), ['a,b', '1,2', ''].join(NL));
      writeFileSync(join(ws, 'pic.png'), Buffer.from([137, 80, 78, 71, 0, 1]));
      writeFileSync(join(ws, 'fake.txt'), 'now plain text\n');
      writeFileSync(join(ws, '.git', 'ignored'), 'x');
      writeFileSync(join(ws, 'node_modules', 'ignored.js'), 'y');
      writeFileSync(join(excluded, 'skip.txt'), 'skip');
      writeFileSync(join(forbidden, 'skip.h'), 'skip');
    };

    const s = setupTree(dirSync);
    const a = setupTree(dirAsync);

    const tSync = new DeliverableTracker(s.ws, { exclude: [s.excluded], forbid: [s.forbidden] });
    const tAsync = new DeliverableTracker(a.ws, { exclude: [a.excluded], forbid: [a.forbidden] });

    tSync.snapshot();
    await tAsync.snapshotAsync();

    // Verify snapshotAsync retains raw Buffers (not line arrays) on unchanged files
    assert.equal(tAsync.before.get('notes.md').lines, undefined);
    assert.ok(Buffer.isBuffer(tAsync.before.get('notes.md').buf));
    assert.equal(tAsync.before.get('raw.bin').buf, null);
    assert.equal(tAsync.before.get('fake.txt').buf, null);
    assert.equal(tAsync.snapshotTruncated, tSync.snapshotTruncated);

    mutateTree(s);
    mutateTree(a);

    const normalize = (d, root) => ({ ...d, abs: d.abs.replace(root, '<ROOT>') });
    // Explicit check on a created and changed file
    const syncCheckHtml = normalize(tSync.check('page.html', { explicit: true }), s.ws);
    const asyncCheckHtml = normalize(tAsync.check('page.html', { explicit: true }), a.ws);
    assert.deepEqual(asyncCheckHtml, syncCheckHtml);

    const syncCheckNotes = normalize(tSync.check('notes.md', { explicit: true }), s.ws);
    const asyncCheckNotes = normalize(tAsync.check('notes.md', { explicit: true }), a.ws);
    assert.deepEqual(asyncCheckNotes, syncCheckNotes);
    assert.deepEqual([asyncCheckNotes.status, asyncCheckNotes.added, asyncCheckNotes.removed, asyncCheckNotes.lines], ['changed', 2, 1, 4]);

    // Sweep remaining script-made and modified files
    const syncSwept = tSync.sweep().map(d => normalize(d, s.ws)).sort((x, y) => x.path.localeCompare(y.path));
    const asyncSwept = (await tAsync.sweepAsync()).map(d => normalize(d, a.ws)).sort((x, y) => x.path.localeCompare(y.path));
    assert.deepEqual(asyncSwept, syncSwept);
    assert.deepEqual(asyncSwept.map(d => d.path), ['empty.txt', 'fake.txt', 'out/data.csv', 'pic.png']);
    assert.deepEqual(asyncSwept.find(d => d.path === 'fake.txt').added, null, 'previous binary file has null added delta');
    assert.deepEqual(asyncSwept.find(d => d.path === 'empty.txt').added, 1);

    // Truncated snapshot parity
    const truncDir = scratch('strata-dl-trunc-');
    try {
      const old = new Date(Date.now() - 3600_000);
      for (const d of ['a', 'b', 'c']) {
        mkdirSync(join(truncDir, d));
        for (let i = 0; i < 15; i++) {
          const p = join(truncDir, d, `f${i}.h`);
          writeFileSync(p, 'line\n');
          utimesSync(p, old, old);
        }
      }
      let syncCalls = 0, asyncCalls = 0;
      const trSync = new DeliverableTracker(truncDir, { now: () => (++syncCalls > 10 ? 1e9 : 0) });
      const trAsync = new DeliverableTracker(truncDir, { now: () => (++asyncCalls > 10 ? 1e9 : 0) });
      trSync.snapshot();
      await trAsync.snapshotAsync();
      assert.equal(trAsync.truncated, true);
      assert.equal(trAsync.snapshotTruncated, trSync.snapshotTruncated);
      trSync.now = () => 0;
      trAsync.now = () => 0;
      assert.deepEqual(await trAsync.sweepAsync(), trSync.sweep());
      writeFileSync(join(truncDir, 'c', 'fresh.txt'), 'ok\n');
      assert.deepEqual((await trAsync.sweepAsync()).map(d => d.path), ['c/fresh.txt']);
    } finally { cleanup(truncDir); }
  } finally { cleanup(dirSync); cleanup(dirAsync); }
});

test('snapshotAsync and sweepAsync preserve FolderClaims overlap and ownership rules', async () => {
  const dir = scratch('strata-dl-claims-');
  try {
    const claims = new FolderClaims();
    const A = new DeliverableTracker(dir, { claims, owner: 'chat-A' });
    const B = new DeliverableTracker(dir, { claims, owner: 'chat-B' });
    await A.snapshotAsync(); claims.begin(dir, 'chat-A');
    await B.snapshotAsync(); claims.begin(dir, 'chat-B');
    writeFileSync(join(dir, 'a.txt'), 'A\n'); A.check('a.txt', { explicit: true });
    writeFileSync(join(dir, 'b.txt'), 'B\n'); B.check('b.txt', { explicit: true });
    writeFileSync(join(dir, 'script.txt'), 'S\n');
    const sweptA = await A.sweepAsync(); claims.end(dir, 'chat-A');
    const sweptB = await B.sweepAsync(); claims.end(dir, 'chat-B');
    assert.deepEqual(sweptA, []);
    assert.deepEqual(sweptB, []);
  } finally { cleanup(dir); }
});

test('snapshotAsync cancels in-flight work and clears buffers on AbortSignal', async () => {
  const dir = scratch('strata-dl-abort-');
  try {
    for (let i = 0; i < 40; i++) writeFileSync(join(dir, `file-${i}.js`), `export const x = ${i};\n`);
    const ac = new AbortController();
    const t = new DeliverableTracker(dir);
    ac.abort();
    await t.snapshotAsync({ signal: ac.signal });
    assert.equal(t.before.size, 0, 'aborted snapshot releases before buffers immediately');
  } finally { cleanup(dir); }
});

test('materializeSkillsAsync and copySkillExtrasAsync preserve ownership, foreign folders, extras limits, and archiving', async () => {
  const dir = scratch('strata-skill-async-');
  try {
    const live = join(dir, 'agent', 'skills-live');
    const wsSkill = join(dir, 'ws', 'skills', 'demo');
    put(join(wsSkill, 'SKILL.md'), '---\nname: demo\ndescription: d\n---\nUse assets/a.txt.');
    put(join(wsSkill, 'assets', 'a.txt'), 'hello');
    put(join(wsSkill, 'node_modules', 'x', 'y.js'), 'skip');
    put(join(wsSkill, '.hidden', 'z.txt'), 'skip');
    try { symlinkSync(join(wsSkill, 'assets', 'a.txt'), join(wsSkill, 'link.txt')); } catch { /* ignore */ }

    // Foreign user folder in skills-live must never be overwritten or removed
    put(join(live, 'mine', 'SKILL.md'), '---\nname: mine\ndescription: user\n---\nUser instructions.');
    const list = [
      { id: 'ws-demo', name: 'Demo', description: 'd', body: 'Use assets/a.txt.', enabled: true },
      { id: 'my-mine', name: 'Mine', description: 'app', body: 'App instructions.', enabled: true },
      { id: 'my-off', name: 'Off', description: 'off', body: 'Hidden.', enabled: false },
    ];
    const kept = await materializeSkillsAsync(live, list, new Map([['ws-demo', wsSkill]]));
    assert.deepEqual(kept.sort(), ['demo', 'mine-2', 'off']);
    assert.match(readFileSync(join(live, 'mine', 'SKILL.md'), 'utf8'), /User instructions/);
    assert.match(readFileSync(join(live, 'mine-2', 'SKILL.md'), 'utf8'), /App instructions/);
    assert.match(readFileSync(join(live, 'off', 'SKILL.md'), 'utf8'), /disable-model-invocation: true/);
    assert.equal(readFileSync(join(live, 'demo', 'assets', 'a.txt'), 'utf8'), 'hello');
    assert.equal(existsSync(join(live, 'demo', 'node_modules')), false);
    assert.equal(existsSync(join(live, 'demo', '.hidden')), false);
    assert.equal(existsSync(join(live, 'demo', 'link.txt')), false);

    // Unchanged extra file is not rewritten; removed extra file is pruned
    const beforeMtime = statSync(join(live, 'demo', 'assets', 'a.txt')).mtimeMs;
    await copySkillExtrasAsync(wsSkill, join(live, 'demo'));
    assert.equal(statSync(join(live, 'demo', 'assets', 'a.txt')).mtimeMs, beforeMtime);
    rmSync(join(wsSkill, 'assets', 'a.txt'));
    await copySkillExtrasAsync(wsSkill, join(live, 'demo'));
    assert.equal(existsSync(join(live, 'demo', 'assets', 'a.txt')), false);

    // Removing an owned skill archives it to skills-removed while preserving foreign folder
    await materializeSkillsAsync(live, [list[0]], new Map([['ws-demo', wsSkill]]));
    assert.equal(existsSync(join(live, 'off')), false);
    assert.equal(existsSync(join(live, 'mine-2')), false);
    assert.equal(existsSync(join(live, 'mine', 'SKILL.md')), true);
    const archived = readdirSync(join(dir, 'agent', SKILLS_REMOVED));
    assert.equal(archived.length, 2);

    // Parity check with sync materializeSkills on a clean folder
    const liveSync = join(dir, 'sync-live');
    const liveAsync = join(dir, 'async-live');
    const simpleList = [
      { id: 'alpha', name: 'Alpha', description: 'a', body: 'Body A', enabled: true },
      { id: 'beta', name: 'Beta', description: 'b', body: 'Body B', enabled: false },
    ];
    assert.deepEqual(await materializeSkillsAsync(liveAsync, simpleList), materializeSkills(liveSync, simpleList));
    assert.equal(readFileSync(join(liveAsync, 'alpha', 'SKILL.md'), 'utf8'), readFileSync(join(liveSync, 'alpha', 'SKILL.md'), 'utf8'));
    assert.equal(readFileSync(join(liveAsync, 'beta', 'SKILL.md'), 'utf8'), readFileSync(join(liveSync, 'beta', 'SKILL.md'), 'utf8'));
    assert.equal(readFileSync(join(liveAsync, '.strata-skills.json'), 'utf8'), readFileSync(join(liveSync, '.strata-skills.json'), 'utf8'));
  } finally { cleanup(dir); }
});

test('createSkillSync skips unchanged calls with zero filesystem work, re-materializes on workspace or version change, and serializes overlapping calls', async () => {
  let version = 1;
  let skillsList = [
    { id: 'global', name: 'Global', description: 'g', body: 'Always on.', enabled: true, onlyIn: null },
    { id: 'scoped', name: 'Scoped', description: 's', body: 'Only in ws-2.', enabled: true, onlyIn: 'ws-2' },
  ];
  const calls = [];
  let inFlightNow = 0;
  let maxConcurrent = 0;
  let releaseFirst;
  const firstBlocked = new Promise(r => { releaseFirst = r; });

  const { sync } = createSkillSync({
    root: '/virtual/skills-live',
    getSkills: () => skillsList,
    getVersion: () => version,
    materialize: async (root, scoped) => {
      inFlightNow += 1;
      maxConcurrent = Math.max(maxConcurrent, inFlightNow);
      calls.push({ root, scoped: scoped.map(s => ({ id: s.id, enabled: s.enabled, body: s.body })) });
      if (calls.length === 1) await firstBlocked;
      inFlightNow -= 1;
    },
  });

  // Start first sync, then trigger overlapping unchanged sync and version-bumped sync
  const p1 = sync('root');
  const p2 = sync('root'); // same version & workspace while in flight -> coalesced once p1 completes
  releaseFirst();
  await Promise.all([p1, p2]);
  assert.equal(calls.length, 1, 'overlapping unchanged sync runs materialize once');
  assert.equal(maxConcurrent, 1, 'overlapping sync calls are serialized');
  assert.equal(calls[0].scoped.find(s => s.id === 'scoped').enabled, false, 'ws-2 skill hidden in root');

  // Repeated unchanged call triggers zero materialize / filesystem calls
  const t0 = performance.now();
  await sync('root');
  const elapsed = performance.now() - t0;
  assert.equal(calls.length, 1, 'unchanged call triggers zero filesystem calls');
  assert.ok(elapsed < 5, `no-op sync was fast (${elapsed.toFixed(3)} ms)`);

  // Workspace change triggers re-materialization
  await sync('ws-2');
  assert.equal(calls.length, 2, 'switching workspace triggers re-materialization');
  assert.equal(calls[1].scoped.find(s => s.id === 'scoped').enabled, true, 'ws-2 skill enabled in ws-2');

  // Unchanged call in new workspace triggers zero calls
  await sync('ws-2');
  assert.equal(calls.length, 2);

  // Skill mutation (version increment) triggers re-materialization
  skillsList = skillsList.map(s => (s.id === 'global' ? { ...s, body: 'Updated.' } : s));
  version += 1;
  await sync('ws-2');
  assert.equal(calls.length, 3, 'mutating skills triggers re-materialization');
  assert.equal(calls[2].scoped.find(s => s.id === 'global').body, 'Updated.');
});
