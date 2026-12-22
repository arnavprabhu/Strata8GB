import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, statSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { createCognitiveMemoryStore, verifyCitations } from '../server/cognitive-memory.mjs';

const cleanup = dir => {
  try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
};

function makeCountingIo() {
  const counts = { stat: 0, read: 0, hash: 0 };
  const reset = () => { counts.stat = 0; counts.read = 0; counts.hash = 0; };
  const statSyncImpl = (...args) => { counts.stat++; return statSync(...args); };
  const readFileSyncImpl = (...args) => { counts.read++; return readFileSync(...args); };
  const createHashImpl = (...args) => { counts.hash++; return createHash(...args); };
  return { counts, reset, statSyncImpl, readFileSyncImpl, createHashImpl };
}

test('verifyCitations metadata fast-path skips readFileSync and SHA-256 on unchanged files and detects modifications and deletions', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cm-fastpath-'));
  const ws = join(dir, 'ws');
  mkdirSync(ws, { recursive: true });
  const fileA = join(ws, 'a.mjs');
  const fileB = join(ws, 'b.mjs');
  writeFileSync(fileA, 'export const A = 1;\n');
  writeFileSync(fileB, 'export const B = 2;\n');

  try {
    const stA = statSync(fileA);
    const stB = statSync(fileB);
    const hashA = createHash('sha256').update(readFileSync(fileA)).digest('hex').slice(0, 16);
    const hashB = createHash('sha256').update(readFileSync(fileB)).digest('hex').slice(0, 16);
    const citations = [
      { path: 'a.mjs', mtimeMs: Math.round(stA.mtimeMs), size: stA.size, hash: hashA },
      { path: 'b.mjs', mtimeMs: Math.round(stB.mtimeMs), size: stB.size, hash: hashB },
    ];

    // 1. Unchanged files: 0 reads, 0 hashes, 1 stat per file
    const io = makeCountingIo();
    const resUnchanged = verifyCitations(citations, ws, io);
    assert.deepEqual(resUnchanged, { stale: false, staleFiles: [] });
    assert.equal(io.counts.stat, 2);
    assert.equal(io.counts.read, 0, 'unchanged files must execute zero readFileSync calls');
    assert.equal(io.counts.hash, 0, 'unchanged files must execute zero SHA-256 calls');

    // 2. Touching mtime without changing content re-hashes and remains non-stale
    const futureSec = Math.floor((Date.now() + 5000) / 1000);
    utimesSync(fileA, futureSec, futureSec);
    io.reset();
    const resTouched = verifyCitations(citations, ws, io);
    assert.deepEqual(resTouched, { stale: false, staleFiles: [] });
    assert.equal(io.counts.stat, 2);
    assert.equal(io.counts.read, 1, 'only touched file is re-read');
    assert.equal(io.counts.hash, 1, 'only touched file is re-hashed');

    // 3. Modifying file content (same length, different bytes) marks stale (modified)
    writeFileSync(fileA, 'export const A = 9;\n');
    utimesSync(fileA, futureSec + 2, futureSec + 2);
    io.reset();
    const resModified = verifyCitations(citations, ws, io);
    assert.equal(resModified.stale, true);
    assert.deepEqual(resModified.staleFiles, ['a.mjs (modified)']);
    assert.equal(io.counts.read, 1);
    assert.equal(io.counts.hash, 1);

    // 4. Deleting a cited file marks stale (deleted) via single statSync ENOENT without reading/hashing
    rmSync(fileB);
    io.reset();
    const resDeleted = verifyCitations(citations, ws, io);
    assert.equal(resDeleted.stale, true);
    assert.deepEqual(resDeleted.staleFiles, ['a.mjs (modified)', 'b.mjs (deleted)']);
    assert.equal(io.counts.stat, 2);
    assert.equal(io.counts.read, 1, 'deleted file is not read');
    assert.equal(io.counts.hash, 1, 'deleted file is not hashed');

    // 5. Citation that never existed (mtimeMs: null) is not marked deleted
    io.reset();
    const resMissingOrig = verifyCitations([{ path: 'never.mjs', mtimeMs: null, size: null, hash: null }], ws, io);
    assert.deepEqual(resMissingOrig, { stale: false, staleFiles: [] });
    assert.equal(io.counts.stat, 1);
    assert.equal(io.counts.read, 0);
  } finally {
    cleanup(dir);
  }
});

test('remember hashes cited files once, and list/recall/recallForFirstTurn cache file stats and deduplicate Turn 1 hydration', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cm-cache-'));
  const ws = join(dir, 'ws');
  mkdirSync(ws, { recursive: true });
  const file1 = join(ws, 'core.mjs');
  const file2 = join(ws, 'util.mjs');
  writeFileSync(file1, 'export const CORE_VERSION = 1;\n');
  writeFileSync(file2, 'export const UTIL_VERSION = 1;\n');

  const io = makeCountingIo();
  const store = createCognitiveMemoryStore({
    dataDir: dir,
    statSyncImpl: io.statSyncImpl,
    readFileSyncImpl: io.readFileSyncImpl,
    createHashImpl: io.createHashImpl,
  });

  try {
    // 1. remember (create) hashes each cited file once, not twice
    io.reset();
    const m1 = store.remember({
      title: 'Core error convention',
      content: 'All core module errors must use ERR_CORE_ prefix.',
      kind: 'convention',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['core.mjs', 'util.mjs'],
    });
    assert.equal(m1.action, 'created');
    assert.equal(m1.memory.stale, false);
    assert.equal(io.counts.stat, 2, 'remember create stats each file once');
    assert.equal(io.counts.read, 2, 'remember create reads each file once');
    assert.equal(io.counts.hash, 2, 'remember create hashes each file once');

    // 2. remember (update) also hashes each cited file once, not twice
    io.reset();
    const m1Updated = store.remember({
      title: 'Core error convention',
      content: 'All core module errors must use ERR_CORE_ prefix everywhere.',
      kind: 'convention',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['core.mjs', 'util.mjs'],
    });
    assert.equal(m1Updated.action, 'updated');
    assert.equal(m1Updated.memory.stale, false);
    assert.equal(io.counts.stat, 2, 'remember update stats each file once');
    assert.equal(io.counts.read, 2, 'remember update reads each file once');
    assert.equal(io.counts.hash, 2, 'remember update hashes each file once');

    // Add more memories citing the same two files
    store.remember({
      title: 'Architecture cache rule',
      content: 'LRU cache evicts stale entries on read in util.mjs.',
      kind: 'architecture',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['core.mjs', 'util.mjs'],
    });
    store.remember({
      title: 'Database WAL setting',
      content: 'SQLite uses WAL mode and NORMAL synchronous flag.',
      kind: 'decision',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['core.mjs'],
    });

    // 3. list() uses per-call file cache and SQL LIMIT
    io.reset();
    const listedAll = store.list({ workspacePath: ws, limit: 50 });
    assert.equal(listedAll.length, 3);
    assert.equal(io.counts.stat, 2, 'list stats each unique cited file once across all 3 rows');
    assert.equal(io.counts.read, 0, 'list skips reading unchanged files');
    assert.equal(io.counts.hash, 0, 'list skips hashing unchanged files');

    io.reset();
    const listedLimited = store.list({ workspacePath: ws, limit: 2 });
    assert.equal(listedLimited.length, 2, 'workspace-scoped list respects limit');

    // 4. recall() uses prepared FTS5 statement + per-call file cache
    io.reset();
    const recalled = store.recall({ query: 'ERR_CORE_ cache WAL', workspacePath: ws, limit: 6, touch: false });
    assert.ok(recalled.length >= 2);
    assert.ok(io.counts.stat <= 2, `recall stats each unique file at most once (got ${io.counts.stat})`);
    assert.equal(io.counts.read, 0);
    assert.equal(io.counts.hash, 0);

    // 5. recallForFirstTurn() fetches candidates once, deduplicates standing + query overlaps, and caches file stats
    io.reset();
    const turn1 = store.recallForFirstTurn({ message: 'What is our ERR_CORE_ convention?', workspacePath: ws });
    assert.ok(turn1.memories.length >= 2);
    const uniqueIds = new Set(turn1.memories.map(m => m.id));
    assert.equal(uniqueIds.size, turn1.memories.length, 'recallForFirstTurn deduplicates overlapping standing & query IDs');
    assert.ok(io.counts.stat <= 2, `recallForFirstTurn stats each unique file at most once (got ${io.counts.stat})`);
    assert.equal(io.counts.read, 0);
    assert.equal(io.counts.hash, 0);

    // 6. When a shared cited file is modified, list() hashes it at most once across all citing memories
    writeFileSync(file1, 'export const CORE_VERSION = 2; // changed\n');
    io.reset();
    const listedAfterEdit = store.list({ workspacePath: ws, limit: 50 });
    assert.equal(listedAfterEdit.length, 3);
    assert.ok(listedAfterEdit.every(m => m.stale && m.staleFiles.includes('core.mjs (modified)')));
    assert.equal(io.counts.stat, 2, 'still stats each unique file once');
    assert.equal(io.counts.read, 1, 'modified shared file is read only once across 3 memories');
    assert.equal(io.counts.hash, 1, 'modified shared file is hashed only once across 3 memories');
  } finally {
    store.close();
    cleanup(dir);
  }
});

test('snapshotFileCitation and verifyCitations enforce canonical workspace containment and blockedFolders', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-cm-containment-'));
  const ws = join(dir, 'ws');
  const blockedDir = join(ws, 'secrets');
  const outsideDir = join(dir, 'outside');
  mkdirSync(blockedDir, { recursive: true });
  mkdirSync(outsideDir, { recursive: true });

  const inWsFile = join(ws, 'in-workspace.txt');
  const outsideRelFile = join(dir, 'canary-outside.txt');
  const outsideAbsFile = join(outsideDir, 'outside-abs.txt');
  const blockedFile = join(blockedDir, 'blocked-canary.txt');
  const targetInside = join(ws, 'target-inside.txt');
  writeFileSync(inWsFile, 'in-workspace-v1\n');
  writeFileSync(outsideRelFile, 'outside-rel-v1\n');
  writeFileSync(outsideAbsFile, 'outside-abs-v1\n');
  writeFileSync(blockedFile, 'blocked-v1\n');
  writeFileSync(targetInside, 'inside-target-v1\n');

  const linkOutside = join(ws, 'link-outside.txt');
  const linkBlocked = join(ws, 'link-blocked.txt');
  const dynamicLink = join(ws, 'dynamic-link.txt');
  let symlinksSupported = true;
  try {
    symlinkSync(outsideAbsFile, linkOutside);
    symlinkSync(blockedFile, linkBlocked);
    symlinkSync(targetInside, dynamicLink);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksSupported = false;
    } else {
      throw err;
    }
  }

  const io = makeCountingIo();
  const store = createCognitiveMemoryStore({
    dataDir: join(dir, 'data'),
    statSyncImpl: io.statSyncImpl,
    readFileSyncImpl: io.readFileSyncImpl,
    createHashImpl: io.createHashImpl,
  });

  try {
    const blockedFolders = [{ shown: blockedDir, forms: [blockedDir] }];
    const citedInputs = [
      'in-workspace.txt',
      '../canary-outside.txt',
      outsideAbsFile,
      blockedFile,
      'secrets/blocked-canary.txt',
      ...(symlinksSupported ? ['link-outside.txt', 'link-blocked.txt'] : []),
    ];

    // 1. remember() only stats/reads/hashes the single legitimate in-workspace file
    io.reset();
    const saved = store.remember({
      title: 'Containment boundary check',
      content: 'Verify citation containment and blocked folder enforcement.',
      kind: 'fact',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: citedInputs,
      blockedFolders,
    });
    assert.equal(saved.action, 'created');
    assert.equal(io.counts.stat, 1, 'only the allowed in-workspace file may be statSync-ed');
    assert.equal(io.counts.read, 1, 'only the allowed in-workspace file may be readFileSync-ed');
    assert.equal(io.counts.hash, 1, 'only the allowed in-workspace file may be hashed');

    // Inspect persisted citations JSON directly in SQLite
    const db = new DatabaseSync(store.dbPath, { readOnly: true });
    let persistedCitations;
    try {
      const row = db.prepare('SELECT citations_json FROM memories WHERE id = ?').get(saved.memory.id);
      persistedCitations = JSON.parse(row.citations_json);
    } finally {
      db.close();
    }
    const byPath = new Map(persistedCitations.map(c => [c.path, c]));
    assert.notEqual(byPath.get('in-workspace.txt').mtimeMs, null);
    assert.notEqual(byPath.get('in-workspace.txt').size, null);
    assert.notEqual(byPath.get('in-workspace.txt').hash, null);
    for (const disallowed of citedInputs.slice(1)) {
      const entry = byPath.get(disallowed);
      assert.ok(entry, `citation entry should still be recorded for ${disallowed}`);
      assert.equal(entry.mtimeMs, null, `mtimeMs must be null for disallowed path ${disallowed}`);
      assert.equal(entry.size, null, `size must be null for disallowed path ${disallowed}`);
      assert.equal(entry.hash, null, `hash must be null for disallowed path ${disallowed}`);
    }

    // 2. Mutate/delete outside & blocked files and verify recall/list/recallForFirstTurn never touch or report them
    const futureSec = Math.floor((Date.now() + 5000) / 1000);
    writeFileSync(outsideRelFile, 'outside-rel-v2-mutated\n');
    utimesSync(outsideRelFile, futureSec, futureSec);
    writeFileSync(blockedFile, 'blocked-v2-mutated\n');
    utimesSync(blockedFile, futureSec, futureSec);
    rmSync(outsideAbsFile);

    io.reset();
    const recalled = store.recall({ query: 'containment boundary', workspacePath: ws, blockedFolders, touch: false });
    assert.equal(recalled.length, 1);
    assert.equal(recalled[0].stale, false);
    assert.deepEqual(recalled[0].staleFiles, []);
    assert.equal(io.counts.stat, 1, 'recall only stats the single allowed in-workspace file');
    assert.equal(io.counts.read, 0);
    assert.equal(io.counts.hash, 0);

    // 3. Legacy persisted out-of-workspace & blocked citations with non-null mtimeMs/size/hash cannot act as deletion or modification oracles
    const legacyCitations = [
      { path: '../canary-outside.txt', mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' },
      { path: outsideAbsFile, mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' },
      { path: blockedFile, mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' },
      { path: 'secrets/deleted-blocked.txt', mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' },
      ...(symlinksSupported ? [{ path: 'link-outside.txt', mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' }] : []),
    ];
    io.reset();
    const legacyCheck = verifyCitations(legacyCitations, ws, { blockedFolders, ...io });
    assert.deepEqual(legacyCheck, { stale: false, staleFiles: [] });
    assert.equal(io.counts.stat, 0, 'legacy disallowed citations must never be statSync-ed');
    assert.equal(io.counts.read, 0);
    assert.equal(io.counts.hash, 0);

    // 4. Global-scoped memory without workspacePath skips filesystem snapshotting and verification
    io.reset();
    const globalSaved = store.remember({
      title: 'Global note with absolute citation',
      content: 'Global memory must not stat raw absolute paths without a workspace.',
      kind: 'fact',
      scope: 'global',
      workspacePath: '',
      citedFiles: [inWsFile, outsideRelFile],
    });
    assert.equal(globalSaved.action, 'created');
    assert.equal(io.counts.stat, 0, 'global memory without workspacePath must not stat files');
    assert.equal(io.counts.read, 0);
    assert.equal(io.counts.hash, 0);

    io.reset();
    const globalCheck = verifyCitations([{ path: inWsFile, mtimeMs: 123456, size: 10, hash: 'deadbeefdeadbeef' }], '', io);
    assert.deepEqual(globalCheck, { stale: false, staleFiles: [] });
    assert.equal(io.counts.stat, 0);

    // 5. Dynamic symlink retargeting after remember: initially in-workspace, later retargeted outside or into blocked folder
    if (symlinksSupported) {
      io.reset();
      const dynSaved = store.remember({
        title: 'Dynamic symlink check',
        content: 'Tracks a symlink that later moves outside the workspace.',
        kind: 'fact',
        scope: 'workspace',
        workspacePath: ws,
        citedFiles: ['dynamic-link.txt'],
        blockedFolders,
      });
      assert.equal(dynSaved.action, 'created');
      assert.equal(io.counts.stat, 1);

      // Retarget symlink outside workspace
      rmSync(dynamicLink);
      symlinkSync(outsideRelFile, dynamicLink);
      io.reset();
      const afterRetargetOutside = store.list({ workspacePath: ws, blockedFolders });
      const dynAfterOutside = afterRetargetOutside.find(m => m.id === dynSaved.memory.id);
      assert.equal(dynAfterOutside.stale, false);
      assert.deepEqual(dynAfterOutside.staleFiles, []);

      // Retarget symlink into blocked folder
      rmSync(dynamicLink);
      symlinkSync(blockedFile, dynamicLink);
      io.reset();
      const afterRetargetBlocked = store.recallForFirstTurn({ message: 'dynamic symlink check', workspacePath: ws, blockedFolders });
      const dynTurn1 = afterRetargetBlocked.memories.find(m => m.id === dynSaved.memory.id);
      assert.ok(dynTurn1);
      assert.equal(dynTurn1.stale, false);
      assert.ok(!afterRetargetBlocked.block.includes('dynamic-link.txt (modified)'));
      assert.ok(!afterRetargetBlocked.block.includes('dynamic-link.txt (deleted)'));
    }

    // 6. Legitimate in-workspace file still detects modifications and deletions
    writeFileSync(inWsFile, 'in-workspace-v2-modified\n');
    utimesSync(inWsFile, futureSec + 2, futureSec + 2);
    const afterInWsEdit = store.recall({ query: 'containment boundary', workspacePath: ws, blockedFolders, touch: false });
    assert.equal(afterInWsEdit[0].stale, true);
    assert.deepEqual(afterInWsEdit[0].staleFiles, ['in-workspace.txt (modified)']);

    rmSync(inWsFile);
    const afterInWsDelete = store.recall({ query: 'containment boundary', workspacePath: ws, blockedFolders, touch: false });
    assert.equal(afterInWsDelete[0].stale, true);
    assert.deepEqual(afterInWsDelete[0].staleFiles, ['in-workspace.txt (deleted)']);
  } finally {
    store.close();
    cleanup(dir);
  }
});
