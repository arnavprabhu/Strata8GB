import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { apply, detectExternalChanges, detectExternalChangesAsync, workingBrief } from '../server/agent/plugins/strata-working-memory.mjs';
import { blockedForms } from '../server/agent/blocked-folders.mjs';
import { buildProfile } from '../server/agent/profile.mjs';

const event = (type, seq, data) => ({ type, seq, time: Date.UTC(2026, 10, 19) + seq, data });
const user = text => ({ role: 'user', source: { kind: 'user', rpcId: 'request' }, content: [{ type: 'text', text }] });
const recall = text => ({ ...user(text), source: { kind: 'strata-working-memory' } });
const sample = [
  event('user/message', 1, user('Update the report after approval.')),
  event('tool/call', 2, { callId: 'r1', name: 'read', arguments: '{"file_path":"report.md"}' }),
  event('tool/result', 3, { message: { toolCallId: 'r1', isError: false, content: [{ type: 'text', text: 'private file contents' }] } }),
  event('todo/write', 4, { todos: [{ content: 'Wait for approval', status: 'pending' }] }),
  event('user/message', 5, user('Keep the current heading.')),
  event('user/message', 6, recall('Do not remember this memory.')),
  event('tool/call', 7, { callId: 'j1', name: 'pwsh', arguments: { description: 'Run report checks', command: 'private command text' } }),
  event('turn/end', 8, { reason: { kind: 'aborted' } }),
];

test('the brief uses time-stamped prior work and corrections without replaying the tool data', () => {
  const brief = workingBrief(sample);
  assert.match(brief, /Update the report after approval/);
  assert.match(brief, /Keep the current heading/);
  assert.match(brief, /Open task .*Wait for approval/);
  assert.match(brief, /Last recorded turn .*aborted/);
  assert.match(brief, /Tool call without a recorded result .*Run report checks/);
  assert.match(brief, /Earlier tool outcome .*report\.md.*"seq":3.*2026-11-19/);
  assert.doesNotMatch(brief, /private|Do not remember this memory/);
  assert.equal(workingBrief([sample[0]]), '', 'ordinary conversation has no working brief');
});

test('the brief stays bounded for noisy, multibyte and legacy event logs', () => {
  const work = [];
  for (let n = 0; n < 1200; n++) {
    work.push(event('tool/call', n * 2, { callId: String(n), name: 'edit', arguments: { file_path: '測'.repeat(390) + n } }));
    work.push(event('tool/result', n * 2 + 1, { message: { toolCallId: String(n), isError: n % 2 === 0 } }));
  }
  work.push(event('tool/call', 10_000, { callId: 'legacy', name: 'read', arguments: '[malformed' }));
  const brief = workingBrief([sample[0], sample[3], ...work]);
  assert.match(brief, /Update the report after approval/);
  assert.match(brief, /Wait for approval/);
  assert(Buffer.byteLength(brief, 'utf8') <= 3000);
  assert.match(brief, /"result":"returned"/);
  assert.match(brief, /Earlier tool outcome/);
});

const fileHistory = (...paths) => paths.flatMap((path, i) => [
  event('tool/call', i * 2 + 1, { callId: String(i), name: 'read', arguments: { file_path: path } }),
  event('tool/result', i * 2 + 2, { message: { toolCallId: String(i), isError: false } }),
]);

test('the current request can recall an older file and omit newer unrelated results', () => {
  const files = fileHistory('docs/active spec.md', ...Array.from({ length: 8 }, (_, i) => 'notes/noise-' + i + '.txt'));
  const previous = workingBrief(files);
  const focused = workingBrief(files, [], ['Check @"docs/active spec.md" again.']);
  assert.doesNotMatch(previous, /active spec/);
  assert.match(focused, /Earlier tool outcome .*docs\/active spec\.md/);
  assert.doesNotMatch(focused, /notes\/noise/);
  assert(Buffer.byteLength(focused) < Buffer.byteLength(previous));
});

test('an active task supplies context for a continuation, with ambiguous names left unassigned', () => {
  const files = fileHistory('src/policy.mjs', 'app/main.mjs', 'tests/main.mjs', 'other.txt');
  const checklist = event('todo/write', 20, { todos: [
    { content: 'Later review other.txt', status: 'pending' },
    { content: 'Finish src/policy.mjs', status: 'in_progress' },
  ] });
  const continued = workingBrief([...files, checklist], [], ['Continue.']);
  assert.match(continued, /Earlier tool outcome .*src\/policy\.mjs/);
  assert.doesNotMatch(continued, /Earlier tool outcome .*other\.txt/);
  assert.match(workingBrief(files, [], ['Check main.mjs.']), /Earlier tool outcome .*other\.txt/);
  const explicit = workingBrief([...files, checklist], [], ['Focus on tests/main.mjs instead.']);
  assert.match(explicit, /Earlier tool outcome .*tests\/main\.mjs/);
  assert.doesNotMatch(explicit, /Earlier tool outcome .*src\/policy\.mjs/);
});

test('the plugin only adds a brief to an existing human turn in its own session', async () => {
  let hook;
  const jobs = { list: id => [
    { id: 'job-own', owner: id, status: 'running', label: 'Build reports' },
    { id: 'job-other', owner: 'different-chat', status: 'running', label: 'Foreign work' },
    { id: 'job-done', owner: id, status: 'done', label: 'Finished work' },
  ] };
  apply({ jobs, on: (name, fn) => { assert.equal(name, 'agent/pre-step'); hook = fn; } });
  const request = user('Continue.');
  const input = { agent: { session: { id: 'one-chat', header: {}, log: sample } }, messages: [request], step: 1, signal: new AbortController().signal };
  const allow = messages => async () => ({ kind: 'enter', messages });
  const projected = await hook(input, allow([request]));
  assert.equal(projected.messages.length, 2);
  assert.equal(projected.messages[0].source.kind, 'strata-working-memory');
  assert.equal(projected.messages[1], request);
  assert.match(projected.messages[0].content[0].text, /Active job in this session .*job-own/);
  assert.doesNotMatch(projected.messages[0].content[0].text, /job-other|job-done/);
  assert.deepEqual(await hook({ ...input, step: 2 }, allow([])), { kind: 'enter', messages: [] });
  assert.deepEqual(await hook(input, allow([recall('old')])), { kind: 'enter', messages: [recall('old')] });
  assert.deepEqual(await hook({ ...input, agent: { session: { header: { parentSession: 'parent' }, log: sample } } }, allow([request])), { kind: 'enter', messages: [request] });
});

test('the unchanged default profile mounts the plugin only when explicitly enabled', () => {
  const baseline = buildProfile({});
  assert.deepEqual(baseline, buildProfile({ workingMemory: false }));
  assert.doesNotMatch(baseline.patch, /strata-working-memory/);
  assert.doesNotMatch(baseline.patch, /strata-edit-recovery/);
  assert.match(buildProfile({ workingMemory: true }).patch, /strata-working-memory/);
  assert.match(buildProfile({ workingMemory: true }).patch, /strata-edit-recovery/);
});

const xmlReadResult = (seq, time, filePath, lines) => [
  {
    type: 'tool/call',
    seq: seq * 2 - 1,
    time: time - 1,
    data: { callId: `xml-${seq}`, name: 'read', arguments: JSON.stringify({ file_path: filePath }) },
  },
  {
    type: 'tool/result',
    seq: seq * 2,
    time,
    data: {
      message: {
        toolCallId: `xml-${seq}`,
        isError: false,
        content: [{
          type: 'text',
          text: `<path>${filePath}</path>\n<type>file</type>\n<content>\n${lines.map((line, idx) => `${idx + 1}: ${line}`).join('\n')}\n</content>`,
        }],
      },
    },
  },
];

const metaReadResult = (seq, time, filePath, lines) => [
  {
    type: 'tool/call',
    seq: seq * 2 - 1,
    time: time - 1,
    data: { callId: `meta-${seq}`, name: 'read', arguments: JSON.stringify({ file_path: filePath }) },
  },
  {
    type: 'tool/result',
    seq: seq * 2,
    time,
    data: {
      message: { toolCallId: `meta-${seq}`, isError: false, content: [{ type: 'text', text: 'ok' }] },
      meta: { path: filePath, lines },
    },
  },
];

test('detectExternalChangesAsync matches detectExternalChanges across file states, ordering, and repeated reads', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wm-parity-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const t0 = Date.now() - 10_000;
  const oldSec = Math.floor((t0 - 1000) / 1000);
  const futureSec = Math.floor((Date.now() + 2000) / 1000);

  const repeatedFile = join(dir, 'repeated.mjs');
  const xmlModified = join(dir, 'xml-mod.mjs');
  const unmodified = join(dir, 'unmodified.mjs');
  const deleted = join(dir, 'deleted.mjs');
  const largeFile = join(dir, 'large.txt');
  const subDir = join(dir, 'subdir');
  const unreadablePath = join(unmodified, 'not-a-dir.txt'); // ENOTDIR

  writeFileSync(repeatedFile, 'const v = 2;\nconst keep = true;\n');
  utimesSync(repeatedFile, futureSec, futureSec);

  writeFileSync(xmlModified, 'export const a = 10;\nexport const b = 20;\n');
  utimesSync(xmlModified, futureSec, futureSec);

  writeFileSync(unmodified, 'unchanged\n');
  utimesSync(unmodified, oldSec, oldSec);

  writeFileSync(largeFile, 'x'.repeat(70_000));
  utimesSync(largeFile, futureSec, futureSec);

  mkdirSync(subDir);

  const log = [
    // First read of repeatedFile (superseded later, but establishes first-seen order)
    ...xmlReadResult(1, t0, repeatedFile, ['const v = 0;', 'const keep = true;']),
    // XML read that will be modified
    ...xmlReadResult(2, t0 + 10, xmlModified, ['export const a = 1;', 'export const b = 20;']),
    // Unmodified file
    ...xmlReadResult(3, t0 + 20, unmodified, ['unchanged']),
    // Deleted file (never created on disk -> ENOENT)
    ...metaReadResult(4, t0 + 30, deleted, ['gone']),
    // Large modified file (> 65536 bytes -> no diff summary)
    ...metaReadResult(5, t0 + 40, largeFile, ['small']),
    // Directory (not a file -> skipped)
    ...metaReadResult(6, t0 + 50, subDir, ['dir']),
    // Unreadable non-ENOENT path (ENOTDIR -> ignored, not reported as deleted)
    ...metaReadResult(7, t0 + 60, unreadablePath, ['nope']),
    // Newer read of repeatedFile: should keep first-seen position [0] with newer baseline
    ...xmlReadResult(8, t0 + 70, repeatedFile, ['const v = 1;', 'const keep = true;']),
  ];

  const syncChanges = detectExternalChanges(log);
  const asyncChanges = await detectExternalChangesAsync(log);

  assert.deepEqual(asyncChanges, syncChanges);
  assert.deepEqual(
    asyncChanges.map(change => [change.path, change.status]),
    [
      [repeatedFile, 'modified'],
      [xmlModified, 'modified'],
      [deleted, 'deleted'],
      [largeFile, 'modified'],
    ],
  );
  assert.match(asyncChanges[0].summary, /L1: const v = 2;/);
  assert.match(asyncChanges[1].summary, /L1: export const a = 10;/);
  assert.equal(asyncChanges[2].summary, undefined);
  assert.equal(asyncChanges[3].summary, undefined);
});

test('line extraction is deferred until stat confirms a modified file within the 65536-byte cap', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wm-lazy-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const t0 = Date.now() - 10_000;
  const oldSec = Math.floor((t0 - 1000) / 1000);
  const futureSec = Math.floor((Date.now() + 2000) / 1000);

  const unchanged = join(dir, 'unchanged.txt');
  const large = join(dir, 'large.txt');
  const modified = join(dir, 'modified.txt');
  writeFileSync(unchanged, 'same\n');
  utimesSync(unchanged, oldSec, oldSec);
  writeFileSync(large, 'a'.repeat(70_000));
  utimesSync(large, futureSec, futureSec);
  writeFileSync(modified, 'after\n');
  utimesSync(modified, futureSec, futureSec);

  let unchangedReads = 0;
  let supersededReads = 0;
  let largeReads = 0;
  let modifiedReads = 0;
  const trackedLine = (value, onRead) => ({
    get text() {
      onRead();
      return value;
    },
  });

  const log = [
    ...metaReadResult(1, t0, unchanged, [trackedLine('same', () => unchangedReads++)]),
    ...metaReadResult(2, t0 + 10, modified, [trackedLine('superseded', () => supersededReads++)]),
    ...metaReadResult(3, t0 + 20, large, [trackedLine('small', () => largeReads++)]),
    ...metaReadResult(4, t0 + 30, modified, [trackedLine('before', () => modifiedReads++)]),
  ];

  const changes = await detectExternalChangesAsync(log);
  assert.equal(unchangedReads, 0, 'unmodified file lines should not be extracted');
  assert.equal(supersededReads, 0, 'superseded read lines should not be extracted');
  assert.equal(largeReads, 0, 'large file (>65536 B) lines should not be extracted');
  assert.ok(modifiedReads > 0, 'modified file <=65536 B should extract lines');
  assert.equal(changes.length, 2);
  assert.match(changes[0].summary, /L1: after/);
  assert.equal(changes[1].summary, undefined);

  const syncChanges = detectExternalChanges(log);
  assert.equal(unchangedReads, 0, 'sync path should not extract unmodified file lines');
  assert.equal(supersededReads, 0, 'sync path should not extract superseded read lines');
  assert.equal(largeReads, 0, 'sync path should not extract large file lines');
  assert.deepEqual(syncChanges, changes);
});

test('workingBrief suffix index handles unique paths, ambiguity, quoted spaces, and leading slashes', () => {
  const files = fileHistory(
    '/workspace/src/alpha.mjs',
    '/workspace/app/dup.mjs',
    'workspace/app/dup.mjs',
    'docs/release notes.md',
    ...Array.from({ length: 8 }, (_, i) => `noise/file-${i}.txt`),
  );

  // Leading-slash path matches by full path, relative suffix, and unique basename
  assert.match(workingBrief(files, [], ['Inspect /workspace/src/alpha.mjs']), /Earlier tool outcome .*\/workspace\/src\/alpha\.mjs/);
  assert.match(workingBrief(files, [], ['Inspect src/alpha.mjs']), /Earlier tool outcome .*\/workspace\/src\/alpha\.mjs/);
  assert.match(workingBrief(files, [], ['Inspect alpha.mjs.']), /Earlier tool outcome .*\/workspace\/src\/alpha\.mjs/);

  // Leading-slash vs relative collision: full leading-slash path is unique, shared suffix is ambiguous
  const exactSlash = workingBrief(files, [], ['Open /workspace/app/dup.mjs']);
  assert.match(exactSlash, /Earlier tool outcome .*\/workspace\/app\/dup\.mjs/);
  assert.doesNotMatch(exactSlash, /noise\/file-/);

  const ambiguousSuffix = workingBrief(files, [], ['Open workspace/app/dup.mjs and dup.mjs']);
  assert.match(ambiguousSuffix, /noise\/file-7\.txt/, 'ambiguous suffixes fall back to recent outcomes');

  // Quoted path with spaces matches by full path and by basename
  const quotedFull = workingBrief(files, [], ['Review "docs/release notes.md"']);
  assert.match(quotedFull, /Earlier tool outcome .*docs\/release notes\.md/);
  assert.doesNotMatch(quotedFull, /noise\/file-/);

  const quotedBase = workingBrief(files, [], ["Review 'release notes.md'"]);
  assert.match(quotedBase, /Earlier tool outcome .*docs\/release notes\.md/);
  assert.doesNotMatch(quotedBase, /noise\/file-/);
});

test('detectExternalChangesAsync respects AbortSignal and does not block the event loop', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wm-async-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const t0 = Date.now() - 10_000;
  const futureSec = Math.floor((Date.now() + 2000) / 1000);
  const log = [];
  for (let i = 0; i < 40; i++) {
    const file = join(dir, `file-${i}.txt`);
    writeFileSync(file, `updated-${i}\n`);
    utimesSync(file, futureSec, futureSec);
    log.push(...xmlReadResult(i + 1, t0 + i, file, [`initial-${i}`]));
  }

  // Pre-aborted signal returns [] immediately
  const preAborted = new AbortController();
  preAborted.abort();
  assert.deepEqual(await detectExternalChangesAsync(log, { signal: preAborted.signal }), []);

  // Event-loop responsiveness: a timer callback can run while async disk checks are in flight
  let timerRanBeforeDone = false;
  let done = false;
  const pending = detectExternalChangesAsync(log).then(res => {
    done = true;
    return res;
  });
  await new Promise(resolve => {
    setTimeout(() => {
      if (!done) timerRanBeforeDone = true;
      resolve();
    }, 0);
  });
  const results = await pending;
  assert.equal(results.length, 40);
  assert.equal(timerRanBeforeDone, true, 'timer callback should run while detectExternalChangesAsync awaits disk I/O');

  // Mid-flight abort in apply() returns decision without injecting a working-memory note
  let hook;
  apply({ jobs: { list: () => [] }, on: (_name, fn) => { hook = fn; } });
  const controller = new AbortController();
  const request = user('Continue.');
  const hookPromise = hook(
    { agent: { session: { id: 'chat-abort', header: {}, log } }, messages: [request], step: 1, signal: controller.signal },
    async () => ({ kind: 'enter', messages: [request] }),
  );
  controller.abort();
  const decision = await hookPromise;
  assert.deepEqual(decision, { kind: 'enter', messages: [request] });
});

test('detectExternalChangesAsync enforces blockedFolders, symlinks, and verified read calls identically to sync', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wm-async-sec-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const ws = join(dir, 'workspace');
  const blockedDir = join(dir, 'private');
  mkdirSync(ws, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const secretFile = join(blockedDir, 'secret.txt');
  const allowedFile = join(ws, 'ok.txt');
  const linkFile = join(ws, 'link-secret.txt');
  const linkDir = join(ws, 'link-dir');
  writeFileSync(secretFile, 'SECRET_DATA\n');
  writeFileSync(allowedFile, 'updated\n');
  symlinkSync(secretFile, linkFile);
  symlinkSync(blockedDir, linkDir);

  const t0 = Date.now() - 10_000;
  const futureSec = Math.floor((Date.now() + 2000) / 1000);
  utimesSync(secretFile, futureSec, futureSec);
  utimesSync(allowedFile, futureSec, futureSec);

  const blocked = blockedForms([blockedDir]);
  const log = [
    ...metaReadResult(1, t0, secretFile, ['old']),
    ...metaReadResult(2, t0 + 10, linkFile, ['old']),
    ...metaReadResult(3, t0 + 20, join(linkDir, 'deleted.txt'), ['old']),
    ...xmlReadResult(4, t0 + 30, allowedFile, ['initial']),
    // Orphan tool/result without a read call must be ignored
    {
      type: 'tool/result',
      seq: 99,
      time: t0 + 40,
      data: {
        message: { toolCallId: 'orphan', isError: false, content: [{ type: 'text', text: 'ok' }] },
        meta: { path: allowedFile, lines: ['forged'] },
      },
    },
  ];

  const syncChanges = detectExternalChanges(log, blocked, ws);
  const asyncChanges = await detectExternalChangesAsync(log, { blocked, cwd: ws });
  assert.deepEqual(asyncChanges, syncChanges);
  assert.equal(asyncChanges.length, 1);
  assert.equal(asyncChanges[0].path, allowedFile);
  assert.equal(asyncChanges[0].status, 'modified');
  assert.match(asyncChanges[0].summary, /L1: updated/);
});


const hasHarness = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok;

test('the packaged Harness recalls work across restarts and requires a fresh Read after a stale edit', { skip: !hasHarness, timeout: 360_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-working-memory-'));
  const workspace = join(dir, 'workspace');
  const target = join(workspace, 'target.txt');
  mkdirSync(workspace);
  writeFileSync(target, 'owner=first\nstatus=waiting\n');
  const worker = await startScriptedWorker({ chunkDelayMs: 5 });
  const newBridge = () => createAgentBridge({
    dataDir: join(dir, 'data'),
    localInstances: () => [{ id: 'local', baseUrl: worker.url, modelId: 'scripted-model', context: 32768 }],
    connections: () => [],
    env: { ...process.env, STRATA_AGENT_WORKING_MEMORY: '1' },
  });
  let bridge = newBridge();
  t.after(async () => {
    await bridge.close();
    await worker.close();
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  });
  const run = async message => {
    const frames = [];
    await bridge.runTurn({ chatId: 'workspace-chat', message, workspacePath: workspace, mode: 'bypass', onFrame: frame => frames.push(frame) });
    assert.equal(frames.at(-1)?.type, 'done');
    return frames.filter(frame => frame.type === 'agent-tool').map(frame => frame.tool);
  };
  assert((await run('SCRIPT:read target.txt')).some(tool => tool.name === 'read' && tool.state === 'done'));
  const sessionId = bridge.sessionOf('workspace-chat');
  const pid = bridge.status().runtime.pid;
  await bridge.close();
  writeFileSync(target, 'owner=externally-changed\nstatus=waiting\n');
  bridge = newBridge();

  // The original anchor is deliberately still present. A literal match alone
  // would otherwise accept this edit without observing the new file.
  const edit = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=waiting","new_string":"status=done"}';
  const requestMark = worker.requests.length;
  const firstEdit = await run(edit);
  assert.equal(bridge.sessionOf('workspace-chat'), sessionId);
  assert.notEqual(bridge.status().runtime.pid, pid);
  assert(worker.requests.slice(requestMark).some(request => request.raw.includes('Strata working state') && request.raw.includes('Earlier tool outcome')));
  assert(firstEdit.some(tool => tool.name === 'edit' && tool.state === 'error'));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=waiting\n');

  assert((await run('SCRIPT:read target.txt')).some(tool => tool.name === 'read' && tool.state === 'done'));
  assert((await run(edit)).some(tool => tool.name === 'edit' && tool.state === 'done'));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=done\n');

  const stale = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=waiting","new_string":"status=approved"}';
  const recovered = 'SCRIPT:call edit {"file_path":"target.txt","old_string":"status=done","new_string":"status=approved"}';
  const beforeMiss = worker.requests.length;
  assert((await run(stale)).some(tool => tool.name === 'edit' && tool.state === 'error'));
  assert(worker.requests.slice(beforeMiss).some(request => request.raw.includes('old_string was not found') && request.raw.includes('Use Read on this file now')));
  await bridge.close();
  bridge = newBridge();
  const beforeRetry = worker.requests.length;
  assert((await run(recovered)).some(tool => tool.name === 'edit' && !['done', 'running'].includes(tool.state)));
  assert(worker.requests.slice(beforeRetry).some(request => request.raw.includes('A previous edit could not find its original text')));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=done\n');
  assert((await run('SCRIPT:read target.txt')).some(tool => tool.name === 'read' && tool.state === 'done'));
  assert((await run(recovered)).some(tool => tool.name === 'edit' && tool.state === 'done'));
  assert.equal(readFileSync(target, 'utf8'), 'owner=externally-changed\nstatus=approved\n');
});
