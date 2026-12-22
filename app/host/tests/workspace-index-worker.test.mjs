import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import test from 'node:test';

import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import { createWorkspaceIndexCore } from '../server/workspace-index-worker.mjs';

function cleanup(dir) {
  try { rmSync(dir, { recursive: true, force: true }); } catch { /* ignore */ }
}

function createSyntheticWorkspace(root, fileCount) {
  mkdirSync(join(root, 'src'), { recursive: true });
  for (let i = 0; i < fileCount; i++) {
    const sub = join(root, 'src', `mod_${String(Math.floor(i / 50)).padStart(2, '0')}`);
    mkdirSync(sub, { recursive: true });
    const lines = [
      `// Synthetic module ${i} for workspace indexing benchmark and equivalence tests`,
      `export class HandlerService${i} {`,
      `  constructor(config) {`,
      `    this.config = config;`,
      `    this.id = ${i};`,
      `  }`,
      `  computeMetric${i}(items) {`,
      `    let total = 0;`,
      `    for (const item of items) {`,
      `      total += Number(item?.weight ?? 1) * (${(i % 7) + 1});`,
      `    }`,
      `    return { id: this.id, total, tag: 'metric_${i}' };`,
      `  }`,
      `}`,
      `export function runPipeline${i}(payload) {`,
      `  const svc = new HandlerService${i}({ retries: 3 });`,
      `  return svc.computeMetric${i}(payload?.items ?? []);`,
      `}`,
    ];
    writeFileSync(join(sub, `handler_${i}.mjs`), lines.join('\n') + '\n');
  }
}

test('worker-thread searchWorkspace produces identical stats and results to synchronous core', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-equiv-'));
  const ws = join(root, 'repo');
  const secretDir = join(ws, 'private');
  const syncDataDir = join(root, 'data-sync');
  const workerDataDir = join(root, 'data-worker');
  mkdirSync(join(ws, 'src'), { recursive: true });
  mkdirSync(secretDir, { recursive: true });

  // Multi-chunk file to verify deduplication (max 2 chunks per file unless filtered)
  const longLines = [];
  for (let i = 0; i < 160; i++) {
    if (i % 40 === 0) longLines.push(`export function batchProcessor${i}(records) {`);
    else if (i % 40 === 39) longLines.push('}');
    else longLines.push(`  const token_${i} = records.map(r => r.telemetryKey + ${i});`);
  }
  writeFileSync(join(ws, 'src', 'batch.mjs'), longLines.join('\n') + '\n');
  writeFileSync(join(ws, 'src', 'auth.mjs'), [
    'export function verifyBearerToken(headerValue, expectedSecret) {',
    '  return headerValue === `Bearer ${expectedSecret}`;',
    '}',
  ].join('\n') + '\n');
  writeFileSync(join(ws, 'README.md'), '# Architecture\n\nTelemetry batch processing and bearer authentication.\n');
  writeFileSync(join(secretDir, 'keys.txt'), 'SECRET_KEY_VALUE = "do-not-index"\n');

  const syncCore = createWorkspaceIndexCore({ dataDir: syncDataDir });
  const workerMgr = createWorkspaceIndexManager({ dataDir: workerDataDir });
  const blockedFolders = [{ path: secretDir, forms: [secretDir] }];

  try {
    const queries = [
      { workspacePath: ws, query: 'verifyBearerToken', blockedFolders },
      { workspacePath: ws, query: 'telemetryKey batchProcessor', limit: 6, blockedFolders },
      { workspacePath: ws, query: 'telemetryKey', pathFilter: 'batch.mjs', limit: 6, blockedFolders },
      { workspacePath: ws, query: 'bearer authentication', blockedFolders },
      { workspacePath: ws, query: 'SECRET_KEY_VALUE', blockedFolders },
    ];

    for (const q of queries) {
      const expected = syncCore.searchWorkspace(q);
      const actual = await workerMgr.searchWorkspace(q);
      assert.deepEqual(actual, expected, `mismatch for query "${q.query}"`);
    }
  } finally {
    syncCore.close();
    await workerMgr.close();
    cleanup(root);
  }
});

test('error and security parity: empty query, invalid workspacePath, blockedFolders, and missing path', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-err-'));
  const ws = join(root, 'repo');
  const secretDir = join(ws, 'secrets');
  mkdirSync(secretDir, { recursive: true });
  writeFileSync(join(ws, 'index.mjs'), 'export const visibleToken = 42;\n');
  writeFileSync(join(secretDir, 'vault.mjs'), 'export const vaultSecret = "HIDDEN_TOKEN";\n');

  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data') });
  try {
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: ws, query: '   ' }),
      { message: 'Enter a search query for workspace_search.' },
    );

    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: '', query: 'visibleToken' }),
      { message: 'A valid workspace folder is required for workspace_search.' },
    );

    await assert.rejects(
      () => mgr.syncWorkspace('   '),
      { message: 'A valid workspace folder is required for workspace_search.' },
    );

    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: ws, query: 'visibleToken', blockedFolders: [{ path: ws, forms: [ws] }] }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );

    const missing = await mgr.searchWorkspace({ workspacePath: join(root, 'does-not-exist'), query: 'anything' });
    assert.deepEqual(missing, { stats: { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 }, results: [] });

    const blockedSub = await mgr.searchWorkspace({
      workspacePath: ws,
      query: 'HIDDEN_TOKEN',
      blockedFolders: [{ path: secretDir, forms: [secretDir] }],
    });
    assert.equal(blockedSub.results.length, 0, 'blocked subfolder must never be indexed or returned');
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('concurrent sync deduplication, concurrent searches, and removeWorkspace WAL/SHM cleanup', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-conc-'));
  const ws = join(root, 'repo');
  const dataDir = join(root, 'data');
  createSyntheticWorkspace(ws, 40);

  const mgr = createWorkspaceIndexManager({ dataDir, maxOpenDbs: 4 });
  try {
    // Concurrent syncWorkspace calls share one sync pass
    const [s1, s2, s3] = await Promise.all([
      mgr.syncWorkspace(ws),
      mgr.syncWorkspace(ws),
      mgr.syncWorkspace(ws),
    ]);
    assert.equal(s1.indexedFiles, 40);
    assert.equal(s1.updatedFiles, 40);
    assert.deepEqual(s2, s1);
    assert.deepEqual(s3, s1);

    // Concurrent searchWorkspace calls + removeWorkspace serialized cleanly
    const searchP1 = mgr.searchWorkspace({ workspacePath: ws, query: 'computeMetric12' });
    const searchP2 = mgr.searchWorkspace({ workspacePath: ws, query: 'runPipeline25' });
    const removeP = mgr.removeWorkspace(ws);

    const [r1, r2, removed] = await Promise.all([searchP1, searchP2, removeP]);
    assert.equal(r1.results[0]?.file, 'src/mod_00/handler_12.mjs');
    assert.equal(r2.results[0]?.file, 'src/mod_00/handler_25.mjs');
    assert.equal(removed, true);
    assert.equal(mgr._openCount(), 0);

    const wsDbDir = join(dataDir, 'memory', 'workspaces');
    const leftover = existsSync(wsDbDir)
      ? readdirSync(wsDbDir).filter(f => f.endsWith('.db') || f.endsWith('-wal') || f.endsWith('-shm'))
      : [];
    assert.deepEqual(leftover, [], 'removeWorkspace must unlink .db, -wal, and -shm files');
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('worker crash recovery rejects in-flight requests and lazily spawns a fresh worker on next call', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-crash-'));
  const ws = join(root, 'repo');
  createSyntheticWorkspace(ws, 80);

  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data') });
  try {
    // First call spawns worker
    const initial = await mgr.searchWorkspace({ workspacePath: ws, query: 'runPipeline5' });
    assert.equal(initial.results[0]?.file, 'src/mod_00/handler_5.mjs');

    const firstWorker = mgr._getWorker();
    assert.ok(firstWorker, 'worker should be active after first call');

    // Start a forced sync and abruptly terminate the worker to simulate an unexpected crash
    const inFlight = mgr.syncWorkspace(ws, { force: true });
    const rejectionAssertion = assert.rejects(
      () => inFlight,
      /Workspace index worker exited unexpectedly/,
    );
    const keepAlive = setTimeout(() => {}, 60_000);
    try {
      await firstWorker.terminate();
      await rejectionAssertion;
    } finally {
      clearTimeout(keepAlive);
    }
    assert.equal(mgr._openCount(), 0);

    // Next call must lazily spawn a fresh worker and succeed
    const recovered = await mgr.searchWorkspace({ workspacePath: ws, query: 'runPipeline10' });
    assert.equal(recovered.results[0]?.file, 'src/mod_00/handler_10.mjs');
    assert.ok(mgr._getWorker() && mgr._getWorker() !== firstWorker, 'a fresh worker should be spawned after crash');

    // close() is idempotent
    await mgr.close();
    await mgr.close();
    assert.equal(mgr._getWorker(), null);
  } finally {
    await mgr.close();
    cleanup(root);
  }
});

test('regression guard: 500-file cold syncWorkspace keeps main-thread 10ms heartbeat max tick gap under 50ms', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-guard-'));
  const ws = join(root, 'repo');
  createSyntheticWorkspace(ws, 500);

  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data') });
  let maxGap = 0;
  let lastTick = performance.now();
  const timer = setInterval(() => {
    const now = performance.now();
    const gap = now - lastTick;
    if (gap > maxGap) maxGap = gap;
    lastTick = now;
  }, 10);

  try {
    const stats = await mgr.syncWorkspace(ws);
    assert.equal(stats.indexedFiles, 500);
    assert.equal(stats.updatedFiles, 500);
    assert.ok(maxGap < 50, `expected main-thread heartbeat max tick gap < 50ms, got ${maxGap.toFixed(1)}ms`);
  } finally {
    clearInterval(timer);
    await mgr.close();
    cleanup(root);
  }
});

test('regression guard: multi-thousand-chunk search preserves top-6 parity, bounds symbol-boost work, and isolates blocked folders', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-scale-'));
  const ws = join(root, 'repo');
  const blockedDir = join(ws, 'private_vault');
  const syncDataDir = join(root, 'data-sync');
  const workerDataDir = join(root, 'data-worker');
  mkdirSync(blockedDir, { recursive: true });
  writeFileSync(
    join(blockedDir, 'secret_handler.mjs'),
    'export function computeMetricSecret() { return "VAULT_ONLY_TOKEN"; }\n',
  );

  // 300 files x ~11 chunks/file => ~3,300 chunks with shared symbol prefixes
  const fileCount = 300;
  const fns = [
    'computeMetric', 'runPipeline', 'batchProcessor', 'processChunk',
    'handleRequest', 'validateToken', 'formatOutput', 'resolveIndex',
    'dispatchEvent', 'serializePayload',
  ];
  for (let i = 0; i < fileCount; i++) {
    const sub = join(ws, 'src', `pkg_${String(Math.floor(i / 50)).padStart(2, '0')}`);
    mkdirSync(sub, { recursive: true });
    const lines = [`// Multi-chunk synthetic module ${i}`, `export class HandlerService${i} {`];
    for (let f = 0; f < fns.length; f++) {
      lines.push(`  ${fns[f]}${i}(items, ctx) {`);
      lines.push(`    let acc = ${i + f};`);
      for (let k = 0; k < 36; k++) {
        lines.push(`    acc += (items[${k % 8}]?.weight ?? ${k + 1}) * ${(i % 5) + 1}; // line_${f}_${k}`);
      }
      lines.push(`    return { id: ${i}, fn: '${fns[f]}', acc, ctx };`);
      lines.push('  }');
      lines.push('');
    }
    lines.push('}');
    writeFileSync(join(sub, `module_${i}.mjs`), lines.join('\n') + '\n');
  }

  const blockedFolders = [{ path: blockedDir, forms: [blockedDir] }];
  const query = 'computeMetric runPipeline HandlerService batchProcessor processChunk handleRequest validateToken formatOutput';

  const syncCore = createWorkspaceIndexCore({ dataDir: syncDataDir });
  const workerMgr = createWorkspaceIndexManager({ dataDir: workerDataDir });

  try {
    const coreRes = syncCore.searchWorkspace({ workspacePath: ws, query, limit: 6, blockedFolders });
    const workerRes = await workerMgr.searchWorkspace({ workspacePath: ws, query, limit: 6, blockedFolders });

    assert.ok(coreRes.stats.totalChunks >= 3000, `expected >= 3000 chunks, got ${coreRes.stats.totalChunks}`);
    assert.equal(coreRes.results.length, 6);
    assert.deepEqual(workerRes, coreRes, 'worker and core must return identical top-6 results and RRF scores');

    // Bounded symbol-boost work: 8 tokens x <=25 hits x ~11 chunks/file (~2,200 checks),
    // never quadratic O(200 * 3,300 = 660,000).
    const symbolChecks = syncCore._lastSymbolBoostChecks();
    assert.ok(symbolChecks > 0, 'symbol boost must execute for symbol-rich queries');
    assert.ok(
      symbolChecks <= 3500,
      `expected bounded per-path symbol-boost checks <= 3500 on ${coreRes.stats.totalChunks} chunks, got ${symbolChecks}`,
    );

    // Filtered query parity
    const filteredCore = syncCore.searchWorkspace({
      workspacePath: ws,
      query: 'computeMetric12',
      pathFilter: 'module_12.mjs',
      limit: 6,
      blockedFolders,
    });
    const filteredWorker = await workerMgr.searchWorkspace({
      workspacePath: ws,
      query: 'computeMetric12',
      pathFilter: 'module_12.mjs',
      limit: 6,
      blockedFolders,
    });
    assert.deepEqual(filteredWorker, filteredCore);
    assert.equal(filteredCore.results[0]?.file, 'src/pkg_00/module_12.mjs');

    // Blocked folder must return zero results and never leak paths
    for (const r of coreRes.results) {
      assert.ok(!r.file.includes('private_vault'), `blocked path leaked into results: ${r.file}`);
    }
    const secretFiltered = await workerMgr.searchWorkspace({
      workspacePath: ws,
      query: 'VAULT_ONLY_TOKEN computeMetricSecret',
      pathFilter: 'private_vault',
      limit: 6,
      blockedFolders,
    });
    assert.equal(secretFiltered.results.length, 0, 'blocked folder must return zero results');

    // Even if a folder was previously indexed without blockedFolders, querying with blockedFolders must filter it out
    const unblockedCore = syncCore.searchWorkspace({
      workspacePath: ws,
      query: 'VAULT_ONLY_TOKEN',
      pathFilter: 'private_vault',
      limit: 6,
      blockedFolders: [],
    });
    // Force sync without blockedFolders so private_vault enters the DB, then query with blockedFolders
    syncCore.syncWorkspace(ws, { blockedFolders: [], force: true });
    const preIndexedCheck = syncCore.searchWorkspace({
      workspacePath: ws,
      query: 'VAULT_ONLY_TOKEN',
      pathFilter: 'private_vault',
      limit: 6,
      blockedFolders: [],
    });
    assert.equal(preIndexedCheck.results.length, 1);
    assert.ok(unblockedCore.results.length === 0);
    const blockedAfterIndex = syncCore.searchWorkspace({
      workspacePath: ws,
      query: 'VAULT_ONLY_TOKEN',
      pathFilter: 'private_vault',
      limit: 6,
      blockedFolders,
    });
    assert.equal(blockedAfterIndex.results.length, 0, 'blocked folder must be filtered at query time even if pre-indexed');
  } finally {
    syncCore.close();
    await workerMgr.close();
    cleanup(root);
  }
});

test('canonical symlink checks: searchWorkspace and syncWorkspace reject symlinks targeting Blocked Folders', async t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-symblock-'));
  const ws = join(root, 'workspace');
  const validSub = join(ws, 'src');
  const blockedOutside = join(root, 'blocked-outside');
  const blockedInside = join(ws, 'blocked-inside');
  const blockedByLinkTarget = join(root, 'blocked-real-target');
  mkdirSync(validSub, { recursive: true });
  mkdirSync(blockedOutside, { recursive: true });
  mkdirSync(blockedInside, { recursive: true });
  mkdirSync(blockedByLinkTarget, { recursive: true });

  writeFileSync(join(validSub, 'ok.mjs'), 'export const VALID_SYMLINK_SYMBOL = 1;\n');
  writeFileSync(join(blockedOutside, 'secret.mjs'), 'export const INERT_CANARY_BLOCKED_4721 = "secret";\n');
  writeFileSync(join(blockedInside, 'inner.mjs'), 'export const INERT_CANARY_INNER_4722 = "secret";\n');
  writeFileSync(join(blockedByLinkTarget, 'target.mjs'), 'export const INERT_CANARY_REAL_4723 = "secret";\n');

  const linkToOutsideBlocked = join(ws, 'link-to-blocked');
  const linkToInsideBlocked = join(ws, 'link-to-inside-blocked');
  const linkAsBlockedEntry = join(root, 'blocked-alias-link');
  const linkToValidSub = join(ws, 'link-to-valid');
  try {
    symlinkSync(blockedOutside, linkToOutsideBlocked);
    symlinkSync(blockedInside, linkToInsideBlocked);
    symlinkSync(blockedByLinkTarget, linkAsBlockedEntry);
    symlinkSync(validSub, linkToValidSub);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      cleanup(root);
      t.skip('symlink creation requires elevated privileges on this system');
      return;
    }
    cleanup(root);
    throw err;
  }

  const syncCore = createWorkspaceIndexCore({ dataDir: join(root, 'data-sync') });
  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data-worker') });
  const blockedFolders = [
    { path: blockedOutside, forms: [blockedOutside] },
    { path: blockedInside, forms: [blockedInside] },
    { path: linkAsBlockedEntry, forms: [linkAsBlockedEntry] },
  ];

  try {
    // 1. Symlinked workspacePath pointing to an outside Blocked Folder is rejected
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: linkToOutsideBlocked, query: 'INERT_CANARY_BLOCKED_4721', blockedFolders }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );
    await assert.rejects(
      () => mgr.syncWorkspace(linkToOutsideBlocked, { blockedFolders }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );
    assert.throws(
      () => syncCore.searchWorkspace({ workspacePath: linkToOutsideBlocked, query: 'INERT_CANARY_BLOCKED_4721', blockedFolders }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );

    // 2. Symlinked workspacePath pointing to an inside-workspace Blocked Folder is rejected
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: linkToInsideBlocked, query: 'INERT_CANARY_INNER_4722', blockedFolders }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );

    // 3. Real target of a symlinked Blocked Folder entry is also rejected
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: blockedByLinkTarget, query: 'INERT_CANARY_REAL_4723', blockedFolders }),
      { message: 'This folder is blocked in Settings → Tools.' },
    );

    // 4. Searching the workspace root never returns content from blocked or symlinked-blocked folders
    const rootSearch = await mgr.searchWorkspace({ workspacePath: ws, query: 'INERT_CANARY_BLOCKED_4721', blockedFolders });
    assert.ok(
      rootSearch.results.every(r =>
        !r.snippet.includes('INERT_CANARY_BLOCKED_4721')
        && !r.snippet.includes('INERT_CANARY_INNER_4722')
        && !r.file.includes('blocked')
        && !r.file.includes('secret'),
      ),
      `blocked folder content must never be returned: ${JSON.stringify(rootSearch.results)}`,
    );

    // 5. Searching a valid non-blocked symlinked subdirectory still succeeds
    const validRes = await mgr.searchWorkspace({ workspacePath: linkToValidSub, query: 'VALID_SYMLINK_SYMBOL', blockedFolders });
    assert.equal(validRes.results.length, 1);
    assert.equal(validRes.results[0].file, 'ok.mjs');
  } finally {
    syncCore.close();
    await mgr.close();
    cleanup(root);
  }
});

test('snapshot cache hit and invalidation across edits, additions, deletions, and LRU eviction', () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-snap-'));
  const ws = join(root, 'repo');
  const ws2 = join(root, 'repo2');
  const secretDir = join(ws, 'private');
  mkdirSync(join(ws, 'src'), { recursive: true });
  mkdirSync(secretDir, { recursive: true });
  mkdirSync(join(ws2, 'src'), { recursive: true });

  const alphaPath = join(ws, 'src', 'alpha.mjs');
  const betaPath = join(ws, 'src', 'beta.mjs');
  writeFileSync(alphaPath, 'export function alphaOriginal() { return "ALPHA_ORIG_TOKEN"; }\n');
  writeFileSync(join(secretDir, 'hidden.mjs'), 'export const HIDDEN_SNAP_SECRET = 1;\n');
  writeFileSync(join(ws2, 'src', 'other.mjs'), 'export function otherWorkspaceFn() { return 1; }\n');

  const core = createWorkspaceIndexCore({ dataDir: join(root, 'data'), maxOpenDbs: 1 });
  const blockedFolders = [{ path: secretDir, forms: [secretDir] }];

  try {
    // First search builds the snapshot once
    const r1 = core.searchWorkspace({ workspacePath: ws, query: 'alphaOriginal', blockedFolders });
    assert.equal(r1.results[0]?.file, 'src/alpha.mjs');
    assert.equal(core._snapshotBuilds(), 1, 'initial search should build snapshot once');

    // Warm searches (unfiltered, filtered, blocked) reuse the cached snapshot without rebuilding
    const r2 = core.searchWorkspace({ workspacePath: ws, query: 'ALPHA_ORIG_TOKEN' });
    const r3 = core.searchWorkspace({ workspacePath: ws, query: 'alphaOriginal', pathFilter: 'alpha.mjs', blockedFolders });
    const r4 = core.searchWorkspace({ workspacePath: ws, query: 'HIDDEN_SNAP_SECRET', pathFilter: 'private', blockedFolders });
    assert.equal(r2.results[0]?.file, 'src/alpha.mjs');
    assert.equal(r3.results[0]?.file, 'src/alpha.mjs');
    assert.equal(r4.results.length, 0);
    assert.equal(core._snapshotBuilds(), 1, 'warm searches must not rebuild snapshot');

    // Zero-change forced sync keeps snapshot valid
    const noopSync = core.syncWorkspace(ws, { blockedFolders, force: true });
    assert.equal(noopSync.updatedFiles, 0);
    core.searchWorkspace({ workspacePath: ws, query: 'alphaOriginal', blockedFolders });
    assert.equal(core._snapshotBuilds(), 1, 'zero-change sync must not invalidate snapshot');

    // Editing a file invalidates and rebuilds the snapshot
    writeFileSync(alphaPath, 'export function alphaUpdated() { return "ALPHA_NEW_TOKEN_99"; }\n');
    const editSync = core.syncWorkspace(ws, { blockedFolders, force: true });
    assert.equal(editSync.updatedFiles, 1);
    const rEdit = core.searchWorkspace({ workspacePath: ws, query: 'alphaUpdated', blockedFolders });
    assert.equal(rEdit.results[0]?.file, 'src/alpha.mjs');
    assert.ok(rEdit.results[0]?.snippet.includes('ALPHA_NEW_TOKEN_99'));
    assert.equal(core._snapshotBuilds(), 2, 'file edit must invalidate and rebuild snapshot');

    // Adding a file invalidates and rebuilds the snapshot
    writeFileSync(betaPath, 'export function betaAdded() { return "BETA_ADDED_TOKEN"; }\n');
    const addSync = core.syncWorkspace(ws, { blockedFolders, force: true });
    assert.equal(addSync.updatedFiles, 1);
    const rAdd = core.searchWorkspace({ workspacePath: ws, query: 'betaAdded', blockedFolders });
    assert.equal(rAdd.results[0]?.file, 'src/beta.mjs');
    assert.equal(core._snapshotBuilds(), 3, 'file addition must invalidate and rebuild snapshot');

    // Deleting a file invalidates and rebuilds the snapshot
    rmSync(betaPath);
    const delSync = core.syncWorkspace(ws, { blockedFolders, force: true });
    assert.equal(delSync.updatedFiles, 1);
    const rDel = core.searchWorkspace({ workspacePath: ws, query: 'betaAdded BETA_ADDED_TOKEN', blockedFolders });
    assert.ok(rDel.results.every(r => r.file !== 'src/beta.mjs'), 'deleted file must not appear in results');
    assert.equal(core._snapshotBuilds(), 4, 'file deletion must invalidate and rebuild snapshot');

    // LRU eviction (maxOpenDbs: 1) clears cached snapshot for evicted DB
    core.searchWorkspace({ workspacePath: ws2, query: 'otherWorkspaceFn' });
    assert.equal(core._snapshotBuilds(), 5, 'second workspace builds its own snapshot');
    core.searchWorkspace({ workspacePath: ws, query: 'alphaUpdated', blockedFolders });
    assert.equal(core._snapshotBuilds(), 6, 're-opening evicted workspace must rebuild snapshot');
  } finally {
    core.close();
    cleanup(root);
  }
});

test('post-index file symlink replacement pointing into a blocked folder is excluded before hydration', async t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-postlink-'));
  const ws = join(root, 'repo');
  const blockedDir = join(root, 'blocked-target');
  mkdirSync(join(ws, 'src'), { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const targetFile = join(ws, 'src', 'primary.mjs');
  const fallbackFile = join(ws, 'src', 'fallback.mjs');
  const blockedSecret = join(blockedDir, 'secret.mjs');

  writeFileSync(
    targetFile,
    'export function postIndexCanary() {\n  return "POST_INDEX_CANARY_PRIMARY";\n}\n',
  );
  writeFileSync(
    fallbackFile,
    '// Secondary reference to postIndexCanary\nexport const backupHandler = () => "POST_INDEX_CANARY_FALLBACK";\n',
  );
  writeFileSync(blockedSecret, 'export const BLOCKED_FILE_PAYLOAD = "NEVER_LEAK";\n');

  const blockedFolders = [{ path: blockedDir, forms: [blockedDir] }];
  const core = createWorkspaceIndexCore({ dataDir: join(root, 'data-core') });
  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data-worker') });

  try {
    // Index while primary.mjs is a regular file so it enters the DB and cached snapshot
    const beforeCore = core.searchWorkspace({ workspacePath: ws, query: 'postIndexCanary', limit: 1, blockedFolders });
    const beforeWorker = await mgr.searchWorkspace({ workspacePath: ws, query: 'postIndexCanary', limit: 1, blockedFolders });
    assert.equal(beforeCore.results[0]?.file, 'src/primary.mjs');
    assert.equal(beforeWorker.results[0]?.file, 'src/primary.mjs');

    // Replace primary.mjs with a symlink pointing into blockedDir (within SYNC_TTL_MS, no re-sync)
    rmSync(targetFile);
    try {
      symlinkSync(blockedSecret, targetFile);
    } catch (err) {
      if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
        t.skip('symlink creation requires elevated privileges on this system');
        return;
      }
      throw err;
    }

    // Cached search must detect the post-index symlink via canonical realpath check and pull the next candidate
    const afterCore = core.searchWorkspace({ workspacePath: ws, query: 'postIndexCanary', limit: 1, blockedFolders });
    const afterWorker = await mgr.searchWorkspace({ workspacePath: ws, query: 'postIndexCanary', limit: 1, blockedFolders });
    assert.equal(afterCore.results.length, 1);
    assert.equal(afterCore.results[0].file, 'src/fallback.mjs');
    assert.deepEqual(afterWorker.results, afterCore.results);
  } finally {
    core.close();
    await mgr.close();
    cleanup(root);
  }
});

test('cold uncached vs warm cached searchWorkspace return identical results and RRF scores', () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-parity-'));
  const ws = join(root, 'repo');
  const blockedDir = join(ws, 'restricted');
  const dataDir = join(root, 'data');
  mkdirSync(blockedDir, { recursive: true });
  writeFileSync(join(blockedDir, 'vault.mjs'), 'export function computeMetric0() { return "BLOCKED"; }\n');
  createSyntheticWorkspace(ws, 120);

  const blockedFolders = [{ path: blockedDir, forms: [blockedDir] }];
  const warmCore = createWorkspaceIndexCore({ dataDir });

  try {
    // Prime index and snapshot once
    warmCore.syncWorkspace(ws, { blockedFolders, force: true });

    const queries = [
      { workspacePath: ws, query: 'computeMetric15 HandlerService15', limit: 6 },
      { workspacePath: ws, query: 'computeMetric runPipeline', limit: 6, blockedFolders },
      { workspacePath: ws, query: 'computeMetric15', pathFilter: 'handler_15.mjs', limit: 6, blockedFolders },
      { workspacePath: ws, query: 'metric_42 payload retries', pathFilter: 'mod_00', limit: 6, blockedFolders },
      { workspacePath: ws, query: 'BLOCKED vault', blockedFolders },
    ];

    // Warmup snapshot on warmCore
    warmCore.searchWorkspace(queries[0]);
    assert.equal(warmCore._snapshotBuilds(), 1);

    for (const q of queries) {
      const warmRes = warmCore.searchWorkspace(q);
      // Fresh core instance per query guarantees a cold uncached snapshot load
      const coldCore = createWorkspaceIndexCore({ dataDir });
      try {
        const coldRes = coldCore.searchWorkspace(q);
        assert.equal(coldCore._snapshotBuilds(), 1);
        assert.deepEqual(warmRes.results, coldRes.results, `result/score mismatch for query "${q.query}"`);
      } finally {
        coldCore.close();
      }
    }
    assert.equal(warmCore._snapshotBuilds(), 1, 'warm core must reuse snapshot across all queries');
  } finally {
    warmCore.close();
    cleanup(root);
  }
});

test('close() bounds teardown during an active syncWorkspace scan, rejects concurrent calls without spawning a second worker, and preserves WAL recovery', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-close-bound-'));
  const tinyWs = join(root, 'tiny');
  const largeWs = join(root, 'large');
  const dataDir = join(root, 'data');
  mkdirSync(tinyWs, { recursive: true });
  writeFileSync(join(tinyWs, 'boot.mjs'), 'export const workerWarmupToken = 1;\n');
  // Large workspace and short closeTimeoutMs so the cold sync is still running when close() times out
  createSyntheticWorkspace(largeWs, 2000);

  const closeTimeoutMs = 15;
  const mgr = createWorkspaceIndexManager({ dataDir, closeTimeoutMs });
  let freshMgr = null;

  try {
    // Warm up the worker so startup latency does not skew the close timing
    const warmup = await mgr.searchWorkspace({ workspacePath: tinyWs, query: 'workerWarmupToken' });
    assert.equal(warmup.results.length, 1);
    const activeWorker = mgr._getWorker();
    assert.ok(activeWorker, 'worker should be active after warmup');

    // Start a blocking syncWorkspace (FIFO message before close)
    const inFlightSync = mgr.syncWorkspace(largeWs, { force: true });
    const inFlightRejection = assert.rejects(
      () => inFlightSync,
      /Workspace index worker exited unexpectedly/,
    );

    const start = performance.now();
    const closeP1 = mgr.close();
    const closeP2 = mgr.close();
    assert.equal(mgr._getWorker(), null, 'worker reference must be cleared immediately when close starts');

    // Concurrent external operations during close must reject immediately without spawning a replacement worker
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: tinyWs, query: 'workerWarmupToken' }),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.syncWorkspace(tinyWs),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.removeWorkspace(tinyWs),
      /Workspace index manager is closed/,
    );
    assert.equal(mgr._getWorker(), null, 'concurrent requests during close must never spawn a second worker');

    await Promise.all([closeP1, closeP2]);
    const elapsedMs = performance.now() - start;
    assert.ok(
      elapsedMs < 1500,
      `expected bounded close() to settle promptly after ${closeTimeoutMs}ms timeout, took ${elapsedMs.toFixed(1)}ms`,
    );
    await inFlightRejection;

    // Subsequent close() calls remain idempotent and return immediately
    await mgr.close();
    assert.equal(mgr._getWorker(), null);

    // Post-close external operations must still reject cleanly without spawning a worker
    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: tinyWs, query: 'workerWarmupToken' }),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.syncWorkspace(tinyWs),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.removeWorkspace(tinyWs),
      /Workspace index manager is closed/,
    );
    assert.equal(mgr._getWorker(), null, 'post-close requests must never spawn a worker');

    // WAL crash consistency: a fresh manager can safely reopen the same dataDir after forced termination
    freshMgr = createWorkspaceIndexManager({ dataDir });
    const recovered = await freshMgr.searchWorkspace({ workspacePath: tinyWs, query: 'workerWarmupToken' });
    assert.equal(recovered.results[0]?.file, 'boot.mjs');
  } finally {
    await mgr.close();
    if (freshMgr) await freshMgr.close();
    cleanup(root);
  }
});

test('close() before any worker spawn marks manager closed and rejects subsequent calls', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-ws-close-idle-'));
  const ws = join(root, 'repo');
  mkdirSync(ws, { recursive: true });
  writeFileSync(join(ws, 'index.mjs'), 'export const idleCloseToken = 1;\n');

  const mgr = createWorkspaceIndexManager({ dataDir: join(root, 'data') });
  try {
    assert.equal(mgr._getWorker(), null);
    await mgr.close();
    await mgr.close();
    assert.equal(mgr._getWorker(), null);

    await assert.rejects(
      () => mgr.searchWorkspace({ workspacePath: ws, query: 'idleCloseToken' }),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.syncWorkspace(ws),
      /Workspace index manager is closed/,
    );
    await assert.rejects(
      () => mgr.removeWorkspace(ws),
      /Workspace index manager is closed/,
    );
    assert.equal(mgr._getWorker(), null);
  } finally {
    cleanup(root);
  }
});
