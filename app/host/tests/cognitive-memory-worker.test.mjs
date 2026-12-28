import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { monitorEventLoopDelay } from 'node:perf_hooks';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

import { createCognitiveMemoryManager, createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { createCognitiveMemoryToolExecutor, resolveKnownWorkspacePath } from '../server/cognitive-memory-tools.mjs';

const execFileAsync = promisify(execFile);
const MODULE_PATH = fileURLToPath(new URL('../server/cognitive-memory.mjs', import.meta.url));

function cleanup(dir) {
  try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* ignore */ }
}

function normalizeMemory(mem) {
  if (!mem) return mem;
  const { id, createdAt, updatedAt, ...rest } = mem;
  assert.match(id, /^mem_[0-9a-f]{12}$/);
  assert.equal(typeof createdAt, 'string');
  assert.equal(typeof updatedAt, 'string');
  return rest;
}

function normalizeFirstTurn(res) {
  return {
    block: res.block,
    memories: res.memories.map(({ id, ...rest }) => {
      assert.match(id, /^mem_[0-9a-f]{12}$/);
      return rest;
    }),
  };
}

test('worker-thread createCognitiveMemoryManager matches createCognitiveMemoryStore across all operations and errors', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-parity-'));
  const wsA = join(root, 'ws-a');
  const wsB = join(root, 'ws-b');
  mkdirSync(wsA, { recursive: true });
  mkdirSync(wsB, { recursive: true });

  const fileA = join(wsA, 'errors.mjs');
  const fileB = join(wsA, 'cache.mjs');
  writeFileSync(fileA, 'export const ERR_STRATA_KV_MISS = "miss";\n');
  writeFileSync(fileB, 'export class TtlLruCache {}\n');

  const syncStore = createCognitiveMemoryStore({ dataDir: join(root, 'data-sync') });
  const workerMgr = createCognitiveMemoryManager({ dataDir: join(root, 'data-worker') });

  try {
    // 1. Error parity on empty content
    assert.throws(
      () => syncStore.remember({ title: 'Empty', content: '   ', workspacePath: wsA }),
      { name: 'Error', message: 'Memory content cannot be empty.' },
    );
    await assert.rejects(
      () => workerMgr.remember({ title: 'Empty', content: '   ', workspacePath: wsA }),
      { name: 'Error', message: 'Memory content cannot be empty.' },
    );

    // 2. remember() create + update/dedup parity
    const inputs = [
      {
        title: 'Error code prefix',
        content: 'All KV store errors must use ERR_STRATA_KV_ prefix.',
        kind: 'convention',
        scope: 'workspace',
        workspacePath: wsA,
        tags: ['errors', 'kv'],
        citedFiles: ['errors.mjs'],
        source: 'user',
      },
      {
        title: 'Error code prefix',
        content: 'All KV store errors must use ERR_STRATA_KV_ prefix consistently.',
        kind: 'convention',
        scope: 'workspace',
        workspacePath: wsA,
        tags: ['errors', 'kv'],
        citedFiles: ['errors.mjs'],
        source: 'tool',
      },
      {
        title: 'Cache eviction architecture',
        content: 'TtlLruCache evicts stale entries lazily on read.',
        kind: 'architecture',
        scope: 'workspace',
        workspacePath: wsA,
        tags: ['cache', 'lru'],
        citedFiles: ['cache.mjs'],
        source: 'tool',
      },
      {
        title: 'Global preference',
        content: 'Prefer concise diffs with focused tests.',
        kind: 'preference',
        scope: 'global',
        tags: ['style'],
        source: 'user',
      },
      {
        title: 'Workspace B decision',
        content: 'Workspace B uses strict JSON schema validation.',
        kind: 'decision',
        scope: 'workspace',
        workspacePath: wsB,
        source: 'user',
      },
    ];

    const syncSaved = [];
    const workerSaved = [];
    for (const input of inputs) {
      const s = syncStore.remember(input);
      const w = await workerMgr.remember(input);
      assert.equal(w.action, s.action);
      assert.deepEqual(normalizeMemory(w.memory), normalizeMemory(s.memory));
      syncSaved.push(s);
      workerSaved.push(w);
      // Keep each remember call in a distinct millisecond so list() ordering is deterministic across the two stores.
      await new Promise(resolve => setTimeout(resolve, 2));
    }

    // 3. recall() parity (query, standing, kind filter)
    const recallQueries = [
      { query: 'ERR_STRATA_KV_ error prefix', workspacePath: wsA, limit: 6, touch: true },
      { query: '', workspacePath: wsA, limit: 6, touch: false },
      { query: 'cache eviction', workspacePath: wsA, kind: 'architecture', limit: 6, touch: false },
    ];
    for (const q of recallQueries) {
      const s = syncStore.recall(q);
      const w = await workerMgr.recall(q);
      assert.deepEqual(w.map(normalizeMemory), s.map(normalizeMemory));
    }

    // 4. recallForFirstTurn() parity
    const sFirst = syncStore.recallForFirstTurn({ message: 'How should KV errors be named?', workspacePath: wsA });
    const wFirst = await workerMgr.recallForFirstTurn({ message: 'How should KV errors be named?', workspacePath: wsA });
    assert.deepEqual(normalizeFirstTurn(wFirst), normalizeFirstTurn(sFirst));

    // 5. Modify and delete cited files -> list() & recallForFirstTurn() staleness parity
    writeFileSync(fileA, 'export const ERR_STRATA_KV_MISS = "updated";\n');
    const futureSec = Math.floor((Date.now() + 5000) / 1000);
    utimesSync(fileA, futureSec, futureSec);
    rmSync(fileB);

    const listParams = [
      { workspacePath: wsA, limit: 50 },
      { workspacePath: wsA, includeAllWorkspaces: true, limit: 50 },
      { workspacePath: wsA, limit: 2 },
    ];
    for (const p of listParams) {
      const s = syncStore.list(p);
      const w = await workerMgr.list(p);
      assert.deepEqual(w.map(normalizeMemory), s.map(normalizeMemory));
    }

    const sFirstStale = syncStore.recallForFirstTurn({ message: 'Check KV cache', workspacePath: wsA });
    const wFirstStale = await workerMgr.recallForFirstTurn({ message: 'Check KV cache', workspacePath: wsA });
    assert.deepEqual(normalizeFirstTurn(wFirstStale), normalizeFirstTurn(sFirstStale));

    // 6. consolidateTurn() parity (explicit convention + multi-step bugfix)
    const turnPayload = {
      userMessage: 'Remember our project convention: always validate bearer tokens with timingSafeEqual.',
      assistantAnswer: 'Fixed token validation in errors.mjs and verified all tests pass.',
      tools: [
        { name: 'read', state: 'done', preview: 'errors.mjs' },
        { name: 'edit', state: 'done', preview: 'errors.mjs' },
        { name: 'bash', state: 'done', preview: 'npm test' },
        { name: 'bash', state: 'done', preview: 'npm run typecheck' },
      ],
      workspacePath: wsA,
    };
    const sCons = syncStore.consolidateTurn(turnPayload);
    const wCons = await workerMgr.consolidateTurn(turnPayload);
    assert.deepEqual(wCons.map(normalizeMemory), sCons.map(normalizeMemory));

    // 7. forget() parity (by id, missing id, by query)
    const sForgetMissing = syncStore.forget({ id: 'mem_000000000000' });
    const wForgetMissing = await workerMgr.forget({ id: 'mem_000000000000' });
    assert.deepEqual(wForgetMissing, sForgetMissing);

    const sForgetById = syncStore.forget({ id: syncSaved[2].memory.id });
    const wForgetById = await workerMgr.forget({ id: workerSaved[2].memory.id });
    assert.equal(wForgetById.removed, sForgetById.removed);
    assert.equal(wForgetById.ids.length, 1);

    const sForgetByQuery = syncStore.forget({ query: 'timingSafeEqual', workspacePath: wsA });
    const wForgetByQuery = await workerMgr.forget({ query: 'timingSafeEqual', workspacePath: wsA });
    assert.equal(wForgetByQuery.removed, sForgetByQuery.removed);
    assert.equal(wForgetByQuery.ids.length, 1);

    // 8. forgetWorkspace() parity
    const sForgetWs = syncStore.forgetWorkspace(wsA);
    const wForgetWs = await workerMgr.forgetWorkspace(wsA);
    assert.deepEqual(wForgetWs, sForgetWs);
    assert.ok(wForgetWs.removed >= 1);

    // Global and workspace B memories remain intact
    const sRemaining = syncStore.list({ workspacePath: wsB, includeAllWorkspaces: true, limit: 50 });
    const wRemaining = await workerMgr.list({ workspacePath: wsB, includeAllWorkspaces: true, limit: 50 });
    assert.deepEqual(wRemaining.map(normalizeMemory), sRemaining.map(normalizeMemory));
  } finally {
    syncStore.close();
    await workerMgr.close();
    cleanup(root);
  }
});

test('worker lifecycle: lazy spawn, unref idle exit, crash recovery, and idempotent close', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-lifecycle-'));
  const dataDir = join(root, 'data');
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });

  const mgr = createCognitiveMemoryManager({ dataDir });
  try {
    // 1. Lazy spawn: no worker until first call
    assert.equal(mgr._getWorker(), null, 'worker must not spawn until first operation');

    const saved = await mgr.remember({
      title: 'Lifecycle note',
      content: 'Persisted across worker restarts.',
      kind: 'fact',
      scope: 'workspace',
      workspacePath: ws,
    });
    assert.equal(saved.action, 'created');

    const firstWorker = mgr._getWorker();
    assert.ok(firstWorker, 'worker should be active after first call');

    // 2. Unexpected worker termination rejects in-flight call and allows clean respawn
    const inFlight = mgr.list({ workspacePath: ws, limit: 50 });
    const rejectionCheck = assert.rejects(
      () => inFlight,
      /Cognitive memory worker exited unexpectedly/,
    );
    const keepAlive = setTimeout(() => {}, 60_000);
    try {
      await firstWorker.terminate();
      await rejectionCheck;
    } finally {
      clearTimeout(keepAlive);
    }
    assert.equal(mgr._getWorker(), null, 'worker reference must be cleared after exit');

    // Next call spawns a fresh worker and reads persisted data
    const listed = await mgr.list({ workspacePath: ws, limit: 50 });
    assert.equal(listed.length, 1);
    assert.equal(listed[0].title, 'Lifecycle note');
    const secondWorker = mgr._getWorker();
    assert.ok(secondWorker && secondWorker !== firstWorker, 'a fresh worker should be spawned after crash');

    // 3. close() is idempotent
    await mgr.close();
    await mgr.close();
    assert.equal(mgr._getWorker(), null);

    // 4. unref() idle exit: child process that does NOT call close() must exit cleanly on its own
    const scriptPath = join(root, 'idle-exit.mjs');
    writeFileSync(scriptPath, [
      `import { pathToFileURL } from 'node:url';`,
      `const mod = await import(pathToFileURL(${JSON.stringify(MODULE_PATH)}).href);`,
      `const mgr = mod.createCognitiveMemoryManager({ dataDir: ${JSON.stringify(dataDir)} });`,
      `const items = await mgr.list({ workspacePath: ${JSON.stringify(ws)}, limit: 10 });`,
      `if (items.length !== 1) process.exit(2);`,
      `process.stdout.write('idle-exit-ok');`,
    ].join('\n'));
    const { stdout } = await execFileAsync(process.execPath, [scriptPath], {
      timeout: 10_000,
    });
    assert.equal(stdout, 'idle-exit-ok');
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('createCognitiveMemoryToolExecutor works with async createCognitiveMemoryManager', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-tools-'));
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });

  const mgr = createCognitiveMemoryManager({ dataDir: join(root, 'data') });
  const executeTool = createCognitiveMemoryToolExecutor({
    resolveKnownWorkspace: (wsId, wsPath, extraRoots = []) =>
      resolveKnownWorkspacePath(wsId, wsPath, { defaultWorkspace: ws, workspaces: [{ id: 'w1', path: ws }], extraRoots }),
    cognitiveMemoryStore: mgr,
    workspaceIndexManager: null,
    defaultWorkspace: ws,
  });

  try {
    const saved = await executeTool('memory_remember', {
      title: 'Async tool test',
      content: 'Always await cognitiveMemoryStore methods.',
      kind: 'convention',
    }, ws);
    assert.match(saved.text, /^Saved memory \[mem_[0-9a-f]{12}\] \(convention, workspace\): Async tool test$/);

    const recalled = await executeTool('memory_recall', { query: 'await cognitiveMemoryStore' }, ws);
    assert.match(recalled.text, /Async tool test/);

    const listed = await executeTool('memory_list', { limit: 10 }, ws);
    assert.match(listed.text, /Async tool test/);

    const forgotten = await executeTool('memory_forget', { query: 'Async tool test' }, ws);
    assert.match(forgotten.text, /^Removed memory mem_[0-9a-f]{12}\.$/);
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('regression guard: 1000-memory worker operations keep main-thread event loop responsive', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-el-'));
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });

  // Create 20 cited files (32KB each) and seed 1000 memories (500 workspace + 500 global)
  const citedFiles = [];
  for (let i = 0; i < 20; i++) {
    const name = `file_${i}.mjs`;
    writeFileSync(join(ws, name), `// cited file ${i}\n${'export const x = 1;\n'.repeat(1500)}`);
    citedFiles.push(name);
  }

  const seedStore = createCognitiveMemoryStore({ dataDir: join(root, 'data') });
  for (let i = 0; i < 500; i++) {
    seedStore.remember({
      title: `Workspace rule ${i}`,
      content: `Workspace convention ${i} for ERR_STRATA_KV_${i} cache eviction and WAL checkpoints.`,
      kind: i % 5 === 0 ? 'convention' : 'fact',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: [citedFiles[i % citedFiles.length]],
      source: 'tool',
    });
    seedStore.remember({
      title: `Global note ${i}`,
      content: `Global architectural decision ${i} covering authentication tokens and sqlite indexing.`,
      kind: i % 7 === 0 ? 'preference' : 'architecture',
      scope: 'global',
      source: 'tool',
    });
  }
  seedStore.close();

  // Touch mtimes on all cited files so list(limit=200) must re-read and SHA-256 hash them
  const futureSec = Math.floor((Date.now() + 10_000) / 1000);
  for (const name of citedFiles) {
    utimesSync(join(ws, name), futureSec, futureSec);
  }

  const mgr = createCognitiveMemoryManager({ dataDir: join(root, 'data') });
  try {
    // Warm worker spawn so startup overhead is separated from steady-state operations
    await mgr.list({ workspacePath: ws, limit: 1 });

    const hist = monitorEventLoopDelay({ resolution: 1 });
    hist.enable();

    const firstTurn = await mgr.recallForFirstTurn({
      message: 'What is our ERR_STRATA_KV_42 cache convention?',
      workspacePath: ws,
    });
    assert.ok(firstTurn.memories.length > 0);

    const recalled = await mgr.recall({
      query: 'ERR_STRATA_KV_100 WAL checkpoints',
      workspacePath: ws,
      limit: 10,
    });
    assert.ok(recalled.length > 0);

    const remembered = await mgr.remember({
      title: 'Fresh benchmark note',
      content: 'Unique content for worker-thread event-loop non-blocking guard.',
      kind: 'decision',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: [citedFiles[0], citedFiles[1]],
    });
    assert.equal(remembered.action, 'created');

    const listed = await mgr.list({ workspacePath: ws, limit: 200 });
    assert.equal(listed.length, 200);

    hist.disable();
    const maxDelayMs = hist.max / 1e6;
    assert.ok(maxDelayMs < 50, `expected main-thread event loop max delay < 50ms, got ${maxDelayMs.toFixed(2)}ms`);
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('createCognitiveMemoryToolExecutor + worker enforce workspace containment and blockedFolders for cited_files', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-cite-boundary-'));
  const ws = join(root, 'ws');
  const blockedDir = join(ws, 'blocked');
  const outsideDir = join(root, 'outside');
  mkdirSync(blockedDir, { recursive: true });
  mkdirSync(outsideDir, { recursive: true });

  const inWorkspaceFile = join(ws, 'in-workspace.txt');
  const outsideRelCanary = join(root, 'canary-outside.txt');
  const outsideAbsCanary = join(outsideDir, 'outside-abs-canary.txt');
  const blockedCanary = join(blockedDir, 'blocked-canary.txt');
  writeFileSync(inWorkspaceFile, 'in-workspace-initial\n');
  writeFileSync(outsideRelCanary, 'outside-rel-initial\n');
  writeFileSync(outsideAbsCanary, 'outside-abs-initial\n');
  writeFileSync(blockedCanary, 'blocked-initial\n');

  const linkOutside = join(ws, 'link-outside.txt');
  let symlinksSupported = true;
  try {
    symlinkSync(outsideAbsCanary, linkOutside);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksSupported = false;
    } else {
      throw err;
    }
  }

  const mgr = createCognitiveMemoryManager({ dataDir: join(root, 'data') });
  const executeTool = createCognitiveMemoryToolExecutor({
    resolveKnownWorkspace: (wsId, wsPath, extraRoots = []) =>
      resolveKnownWorkspacePath(wsId, wsPath, { defaultWorkspace: ws, workspaces: [{ id: 'w1', path: ws }], extraRoots }),
    cognitiveMemoryStore: mgr,
    workspaceIndexManager: null,
    getBlockedFolders: () => [{ shown: blockedDir, forms: [blockedDir] }],
    defaultWorkspace: ws,
  });

  try {
    const citedInputs = [
      'in-workspace.txt',
      '../canary-outside.txt',
      outsideAbsCanary,
      ...(symlinksSupported ? ['link-outside.txt'] : []),
      blockedCanary,
    ];
    const saved = await executeTool('memory_remember', {
      title: 'Citation boundary check',
      content: 'Verify citation boundary enforcement.',
      kind: 'fact',
      scope: 'workspace',
      cited_files: citedInputs,
    }, ws);
    assert.match(saved.text, /^Saved memory \[mem_[0-9a-f]{12}\]/);

    // Inspect persisted citations in SQLite: outside & blocked paths must have null mtimeMs/size/hash
    const db = new DatabaseSync(mgr.dbPath, { readOnly: true });
    let citations;
    try {
      const row = db.prepare('SELECT citations_json FROM memories WHERE title = ?').get('Citation boundary check');
      citations = JSON.parse(row.citations_json);
    } finally {
      db.close();
    }
    const byPath = new Map(citations.map(c => [c.path, c]));
    assert.notEqual(byPath.get('in-workspace.txt').hash, null);
    for (const disallowed of citedInputs.slice(1)) {
      assert.equal(byPath.get(disallowed).mtimeMs, null, `mtimeMs should be null for ${disallowed}`);
      assert.equal(byPath.get(disallowed).size, null, `size should be null for ${disallowed}`);
      assert.equal(byPath.get(disallowed).hash, null, `hash should be null for ${disallowed}`);
    }

    // Mutate outsideRelCanary and blockedCanary, delete outsideAbsCanary, then recall
    const futureSec = Math.floor((Date.now() + 5000) / 1000);
    writeFileSync(outsideRelCanary, 'outside-rel-mutated\n');
    utimesSync(outsideRelCanary, futureSec, futureSec);
    writeFileSync(blockedCanary, 'blocked-mutated\n');
    utimesSync(blockedCanary, futureSec, futureSec);
    rmSync(outsideAbsCanary);

    const recalled = await executeTool('memory_recall', { query: 'citation boundary enforcement' }, ws);
    assert.match(recalled.text, /Citation boundary check/);
    assert.ok(!recalled.text.includes('(modified)'), `unexpected (modified) in: ${recalled.text}`);
    assert.ok(!recalled.text.includes('(deleted)'), `unexpected (deleted) in: ${recalled.text}`);

    // Mutate legitimate in-workspace file and confirm staleness still reports for it
    writeFileSync(inWorkspaceFile, 'in-workspace-mutated\n');
    utimesSync(inWorkspaceFile, futureSec + 2, futureSec + 2);
    const recalledAfterEdit = await executeTool('memory_recall', { query: 'citation boundary enforcement' }, ws);
    assert.ok(recalledAfterEdit.text.includes('in-workspace.txt (modified)'));
    assert.ok(!recalledAfterEdit.text.includes('canary-outside'));
    assert.ok(!recalledAfterEdit.text.includes('outside-abs-canary'));
    assert.ok(!recalledAfterEdit.text.includes('link-outside'));
    assert.ok(!recalledAfterEdit.text.includes('blocked-canary'));
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('close() guards reject concurrent and late calls without spawning a worker, handle close timeout without unhandled rejection, and allow fresh manager reopen', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-close-guard-'));
  const dataDir = join(root, 'data');
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });

  const unhandled = [];
  const onUnhandled = reason => unhandled.push(reason);
  process.on('unhandledRejection', onUnhandled);

  const mgr = createCognitiveMemoryManager({ dataDir, closeTimeoutMs: 0 });
  let freshMgr = null;

  try {
    const saved = await mgr.remember({
      title: 'Close guard persistence',
      content: 'Must survive bounded worker teardown and reopen cleanly.',
      kind: 'fact',
      scope: 'workspace',
      workspacePath: ws,
    });
    assert.equal(saved.action, 'created');
    assert.ok(mgr._getWorker(), 'worker should be active after remember');

    // Queue an in-flight operation ahead of close() with closeTimeoutMs: 0 so the close RPC times out
    const inFlight = mgr.list({ workspacePath: ws, limit: 50 });
    const inFlightSettled = inFlight.then(
      () => ({ ok: true }),
      err => ({ ok: false, err }),
    );

    const closeP1 = mgr.close();
    const closeP2 = mgr.close();
    assert.equal(mgr._getWorker(), null, 'worker reference must be cleared immediately when close starts');

    // Concurrent calls during close() must reject immediately without spawning a replacement worker
    await assert.rejects(
      () => mgr.remember({ title: 'During close', content: 'Should fail', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recall({ query: 'Close guard', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.list({ workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forget({ id: saved.memory.id }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forgetWorkspace(ws),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recallForFirstTurn({ message: 'Close guard', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.consolidateTurn({ userMessage: 'Remember this', assistantAnswer: 'Done', tools: [], workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    assert.equal(mgr._getWorker(), null, 'concurrent requests during close must never spawn a second worker');

    await Promise.all([closeP1, closeP2]);
    const inFlightOutcome = await inFlightSettled;
    if (!inFlightOutcome.ok) {
      assert.match(inFlightOutcome.err.message, /Cognitive memory worker exited unexpectedly/);
    }

    // Give a tick for any stray unhandled rejections from a timed-out close RPC to surface
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(unhandled, [], 'timed-out close RPC must not emit an unhandled rejection');

    // Subsequent close() remains idempotent
    await mgr.close();
    assert.equal(mgr._getWorker(), null);

    // Late calls after close() must reject without spawning a worker
    await assert.rejects(
      () => mgr.remember({ title: 'After close', content: 'Should fail', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recall({ query: 'Close guard', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.list({ workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forget({ id: saved.memory.id }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forgetWorkspace(ws),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recallForFirstTurn({ message: 'Close guard', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.consolidateTurn({ userMessage: 'Remember this', assistantAnswer: 'Done', tools: [], workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    assert.equal(mgr._getWorker(), null, 'post-close requests must never spawn a worker');

    // A fresh manager must reopen cognitive.db cleanly and see persisted memories
    freshMgr = createCognitiveMemoryManager({ dataDir });
    const reopened = await freshMgr.list({ workspacePath: ws, limit: 50 });
    assert.equal(reopened.length, 1);
    assert.equal(reopened[0].title, 'Close guard persistence');
  } finally {
    process.off('unhandledRejection', onUnhandled);
    await mgr.close();
    if (freshMgr) await freshMgr.close();
    cleanup(root);
  }
});

test('close() before any worker spawn marks manager closed and rejects subsequent calls', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-cm-close-idle-'));
  const dataDir = join(root, 'data');
  const ws = join(root, 'ws');
  mkdirSync(ws, { recursive: true });

  const mgr = createCognitiveMemoryManager({ dataDir });
  try {
    assert.equal(mgr._getWorker(), null);
    await mgr.close();
    await mgr.close();
    assert.equal(mgr._getWorker(), null);

    await assert.rejects(
      () => mgr.remember({ title: 'Idle close', content: 'Should fail', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recall({ query: 'Idle close', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.list({ workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forget({ id: 'mem_000000000000' }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.forgetWorkspace(ws),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.recallForFirstTurn({ message: 'Idle close', workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    await assert.rejects(
      () => mgr.consolidateTurn({ userMessage: 'Remember this', assistantAnswer: 'Done', tools: [], workspacePath: ws }),
      /Cognitive memory manager is closed/,
    );
    assert.equal(mgr._getWorker(), null, 'idle close must prevent any future worker spawn');
  } finally {
    cleanup(root);
  }
});
