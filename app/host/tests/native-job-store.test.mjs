import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { createJobStore } from '../server/native-job-store.mjs';
import { createNativeControl } from '../server/native-control.mjs';

const root = fs.mkdtempSync(join(import.meta.dirname, 'test-data-'));
test.after(() => { assert.equal(join(root, '..'), import.meta.dirname); fs.rmSync(root, { recursive: true, force: true }); });
const fault = () => Object.assign(new Error('simulated Windows open failure'), {code:'UNKNOWN',errno:-4094,syscall:'open'});
function fixture(ioPatch = {}) {
  const directory = fs.mkdtempSync(join(root, 'case-'));
  const path = join(directory, 'native-jobs.json');
  const queue = new Map(), warnings = [];
  let clock = 100000, next = 0;
  const { promises: promisesPatch = {}, ...syncPatch } = ioPatch;
  const store = createJobStore(path, {
    io: { ...fs, ...syncPatch, promises: { ...fs.promises, ...promisesPatch } },
    now: () => clock,
    warn: x => warnings.push(x),
    setTimer(fn, delay) { const handle = { id: ++next, unref() {} }; queue.set(handle, { fn, delay }); return handle; },
    clearTimer(handle) { queue.delete(handle); },
  });
  return {
    store, path, queue, warnings,
    advance(ms) { clock += ms; },
    async retry() {
      const [handle, item] = queue.entries().next().value;
      queue.delete(handle);
      item.fn();
      await store.flush();
      return item.delay;
    },
  };
}

test('unchanged jobs are not repeatedly written', async () => {
  let writes = 0;
  const f = fixture({ promises: { writeFile(...args) { writes++; return fs.promises.writeFile(...args); } } });
  f.store.save([{ id: 'one', state: 'done' }]);
  await f.store.flush();
  f.store.save([{ id: 'one', state: 'done' }]);
  await f.store.flush();
  assert.equal(writes, 1);
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'one', state: 'done' }]);
  f.store.close();
});

test('UNKNOWN open failure preserves the old JSON; retry saves newest state', async () => {
  let blocked = true;
  const f = fixture({ promises: { async writeFile(...args) { if (blocked) throw fault(); return fs.promises.writeFile(...args); } } });
  fs.writeFileSync(f.path, '[{"id":"old"}]');
  assert.doesNotThrow(() => f.store.save([{ id: 'new' }]));
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'old' }]);
  f.store.save([{ id: 'newest' }]);
  blocked = false;
  assert.equal(await f.retry(), 250);
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'newest' }]);
  assert.equal(f.warnings.length, 2);
  assert.match(f.warnings[0], /UNKNOWN.*-4094.*inference continues/);
  assert.match(f.warnings[1], /recovered/);
  assert.equal(f.queue.size, 0);
  f.store.close();
});

test('rename failure preserves old JSON and cleans only the temporary file', async () => {
  const f = fixture({
    promises: { async rename() { throw Object.assign(fault(), { code: 'EPERM', syscall: 'rename' }); } },
    renameSync() { throw Object.assign(fault(), { code: 'EPERM', syscall: 'rename' }); },
  });
  fs.writeFileSync(f.path, '[{"id":"old"}]');
  f.store.save([{ id: 'new' }]);
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'old' }]);
  assert.deepEqual(fs.readdirSync(join(f.path, '..')), ['native-jobs.json']);
  f.store.close();
  assert.equal(f.queue.size, 0);
});

test('persistent failures have bounded retries, cooldown and rate-limited warnings', async () => {
  let writes = 0;
  const f = fixture({
    promises: { async writeFile() { writes++; throw fault(); } },
    writeFileSync() { throw fault(); },
  });
  f.store.save([]);
  await f.store.flush();
  assert.equal(await f.retry(), 250);
  assert.equal(await f.retry(), 1000);
  assert.equal(await f.retry(), 3000);
  assert.equal(writes, 4);
  assert.equal(f.queue.size, 0);
  assert.equal(f.warnings.length, 1);
  f.store.save([{ id: 'later' }]);
  await f.store.flush();
  assert.equal(writes, 4);
  f.advance(30001);
  f.store.save([{ id: 'later' }]);
  await f.store.flush();
  assert.equal(writes, 5);
  f.store.close();
  assert.equal(f.queue.size, 0);
});

test('shutdown flushes the latest pending state synchronously and cancels retries', async () => {
  let blocked = true;
  const f = fixture({
    promises: { async writeFile(...args) { if (blocked) throw fault(); return fs.promises.writeFile(...args); } },
    writeFileSync(...args) { if (blocked) throw fault(); return fs.writeFileSync(...args); },
  });
  f.store.save([{ id: 'one' }]);
  await f.store.flush();
  f.store.save([{ id: 'two' }]);
  blocked = false;
  f.store.close();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'two' }]);
  assert.equal(f.queue.size, 0);
});

test('overlapping save() calls coalesce to a single follow-up write with the latest payload', async () => {
  let writes = 0, releaseFirst;
  const firstStarted = new Promise(resolve => {
    const f = fixture({
      promises: {
        async writeFile(tmp, text, opts) {
          writes++;
          if (writes === 1) {
            resolve(f);
            await new Promise(r => { releaseFirst = r; });
          }
          return fs.promises.writeFile(tmp, text, opts);
        },
      },
    });
    f.store.save([{ id: 'v1' }]);
  });
  const f = await firstStarted;
  for (let i = 2; i <= 50; i++) f.store.save([{ id: `v${i}` }]);
  assert.equal(writes, 1, 'only one write may be in flight at a time');
  releaseFirst();
  await f.store.flush();
  assert.equal(writes, 2, '49 overlapping saves must coalesce into one follow-up write');
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'v50' }]);
  f.store.close();
});

test('close() synchronously flushes newest payload and prevents a stale in-flight async write from overwriting it', async () => {
  let releaseFirst;
  let firstStartedResolve;
  const firstStarted = new Promise(r => { firstStartedResolve = r; });
  const f = fixture({
    promises: {
      async writeFile(tmp, text, opts) {
        firstStartedResolve();
        await new Promise(r => { releaseFirst = r; });
        return fs.promises.writeFile(tmp, text, opts);
      },
    },
  });
  f.store.save([{ id: 'stale' }]);
  await firstStarted;
  f.store.save([{ id: 'final', appUpdateFrom: '0.2.28' }]);
  f.store.close();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'final', appUpdateFrom: '0.2.28' }]);
  releaseFirst();
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'final', appUpdateFrom: '0.2.28' }], 'stale async write must not overwrite synchronous close() flush');
  assert.deepEqual(fs.readdirSync(join(f.path, '..')), ['native-jobs.json'], 'stale temp file must be cleaned up');
});

test('close() and flush() re-flush final state when an older in-flight async rename completes late', async () => {
  let releaseRename;
  let renameStartedResolve;
  const renameStarted = new Promise(r => { renameStartedResolve = r; });
  const f = fixture({
    promises: {
      async rename(from, to) {
        renameStartedResolve();
        await new Promise(r => { releaseRename = r; });
        return fs.promises.rename(from, to);
      },
    },
  });
  f.store.save([{ id: 'job-1', state: 'running' }]);
  await renameStarted;
  f.store.save([{ id: 'job-1', state: 'cancelled' }]);
  f.store.close();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'job-1', state: 'cancelled' }]);
  releaseRename();
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'job-1', state: 'cancelled' }], 'late async rename must not leave stale running state on disk');
  assert.deepEqual(fs.readdirSync(join(f.path, '..')), ['native-jobs.json'], 'no leftover temporary files after late rename reconciliation');
});

test('close() and flush() restore earlier saved state when a reverted newer async rename completes late', async () => {
  let renameCalls = 0;
  let releaseSecondRename;
  let secondRenameStartedResolve;
  const secondRenameStarted = new Promise(r => { secondRenameStartedResolve = r; });
  const f = fixture({
    promises: {
      async rename(from, to) {
        renameCalls++;
        if (renameCalls === 2) {
          secondRenameStartedResolve();
          await new Promise(r => { releaseSecondRename = r; });
        }
        return fs.promises.rename(from, to);
      },
    },
  });
  f.store.save([{ id: 'job-1', state: 'done' }]);
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'job-1', state: 'done' }]);
  f.store.save([{ id: 'job-1', state: 'running' }]);
  await secondRenameStarted;
  f.store.save([{ id: 'job-1', state: 'done' }]);
  f.store.close();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'job-1', state: 'done' }]);
  releaseSecondRename();
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'job-1', state: 'done' }], 'late rename of reverted snapshot must not overwrite earlier saved state');
  assert.deepEqual(fs.readdirSync(join(f.path, '..')), ['native-jobs.json'], 'no leftover temporary files after revert reconciliation');
});

test('real controller polling survives the exact filesystem failure and still publishes state', async () => {
  const directory = fs.mkdtempSync(join(root, 'controller-'));
  const original = fs.promises.writeFile;
  let changes = 0, controller;
  fs.promises.writeFile = async function (path, ...args) {
    if (String(path).startsWith(join(directory, 'native-jobs.json'))) throw fault();
    return original.call(this, path, ...args);
  };
  syncBuiltinESMExports();
  try {
    controller = createNativeControl({ directory, defaultRepo: directory, changed() { changes++; } });
    await assert.doesNotReject(controller.poll());
    assert.equal(changes, 1);
    await new Promise(resolve => setTimeout(resolve, 20));
  } finally {
    fs.promises.writeFile = original;
    syncBuiltinESMExports();
  }
  await new Promise(resolve => setTimeout(resolve, 350));
  assert.deepEqual(JSON.parse(fs.readFileSync(join(directory, 'native-jobs.json'))), []);
  await controller.poll();
  assert.equal(changes, 2);
  await controller.close();
});

test('an unexpected polling callback failure does not leave polling stuck or reject', async () => {
  const directory = fs.mkdtempSync(join(root, 'boundary-'));
  let changes = 0;
  const controller = createNativeControl({ directory, defaultRepo: directory, changed() { if (++changes === 1) throw new Error('simulated callback failure'); } });
  await assert.doesNotReject(controller.poll());
  await assert.doesNotReject(controller.poll());
  assert.equal(changes, 2);
  await controller.close();
});

// A value JSON cannot hold is reported and skipped like a disk failure: save() never throws out of emit() (GUI-1116 review of #5802).
test('a job list JSON cannot hold is reported, the last good file stays, and save does not throw', async () => {
  const f = fixture();
  f.store.save([{ id: 'one', state: 'done' }]);
  await f.store.flush();
  const cyclic = { id: 'two' }; cyclic.self = cyclic;
  assert.doesNotThrow(() => f.store.save([cyclic]));
  assert.doesNotThrow(() => f.store.save([{ id: 'three', size: 1n }]));
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'one', state: 'done' }]);
  assert.equal(f.warnings.filter(w => /could not be turned into JSON/.test(w)).length, 2);
  f.store.save([{ id: 'four', state: 'done' }]);
  await f.store.flush();
  assert.deepEqual(JSON.parse(fs.readFileSync(f.path)), [{ id: 'four', state: 'done' }], 'the next good list is saved');
  f.store.close();
});
