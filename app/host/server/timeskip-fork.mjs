/**
 * Time-skip = /plan + /goal + a smart subagent fork at the step that matters most (notes-split-agent8.md, item 11).
 *
 *   1. The request is dissected into a plan with steps (the same read-only plan turn as /plan), in a COPY of the project folder (A).
 *   2. One short question picks the lever: the single step where stopping, checking the results so far and improving or diverting
 *      matters most for the final result (with its reason; a fixed rule when the answer is unusable).
 *   3. Agent A runs the plan as a goal, step by step, all the way: RESULT A.
 *   4. When A has finished the step before the lever, the host copies A to B and a read-only helper writes an improvement plan from the
 *      plan, A's results so far and the lever's reason. Agent B gets that plan (and .timeskip/context.md as its attachment) and finishes
 *      its own improved path in B: RESULT B. With one model slot B starts when A is done and the person is told so.
 *   5. A and B are compared side by side; the person keeps one (Keep A / Keep B), with a rollback copy.
 * The person's own folder is never touched until Keep.
 */

import { randomUUID } from 'node:crypto';
import { access, copyFile, lstat, mkdir, readdir, readFile, realpath, rename, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { diffRun, runImagePath, isNoisePath, sameBytes, mapWithConcurrency } from './timeskip.mjs';
import { isViewStep } from './agent/plan.mjs';
import { createBlockedFolderMatcher } from './agent/blocked-folders.mjs';

/** The note both agents carry on every step: the work is in a copy, unattended, on whatever machine this is. */
export const UNATTENDED = 'This work runs in a copy of the folder with nobody watching. Never open a visible window and never wait for a program to close. To check a web page use the headless browser tool if you have one; otherwise read the file and say plainly what you could not check. A check that cannot be done here is noted in one sentence and the step is finished.';

const SKIP = new Set(['.git', '.strata', '.timeskip', 'node_modules', '__pycache__']);
const TERMINAL = new Set(['completed', 'failed', 'cancelled', 'interrupted']);
const IO_CONCURRENCY = 12;

async function pathExists(p) {
  try { await access(p); return true; } catch { return false; }
}

function isInsideRoot(root, candidate, { allowRoot = false } = {}) {
  const rel = relative(root, candidate);
  if (rel === '') return allowRoot;
  return rel !== '..' && !rel.startsWith('..' + sep) && !isAbsolute(rel);
}

function normalizeRelativeSegments(rel, label = 'workspace') {
  if (typeof rel !== 'string' || !rel || rel.includes('\0')) {
    throw new Error(`Invalid relative path for ${label}.`);
  }
  if (isAbsolute(rel) || rel.startsWith('/') || rel.startsWith('\\') || /^[a-zA-Z]:/.test(rel)) {
    throw new Error(`Path escapes ${label}: ${rel}`);
  }
  const segments = rel.split(/[/\\]/);
  if (segments.some(seg => !seg || seg === '.' || seg === '..')) {
    throw new Error(`Path escapes ${label}: ${rel}`);
  }
  return segments;
}

async function resolveCanonicalRoot(rootPath, label = 'workspace') {
  let realRoot;
  try {
    realRoot = await realpath(resolve(rootPath));
  } catch (err) {
    throw new Error(`Cannot access ${label} folder: ${err.message}`);
  }
  const st = await lstat(realRoot);
  if (!st.isDirectory()) {
    throw new Error(`The ${label} path is not a directory.`);
  }
  return realRoot;
}

/**
 * Validate that `rel` stays strictly inside `canonicalRoot` without traversing or targeting any symlink.
 * Inspects every ancestor segment and the final path via `lstat` (catching live and broken symlinks)
 * and verifies canonical `realpath` containment for existing segments.
 */
async function assertContainedPath(canonicalRoot, rel, { label = 'workspace', allowNonDirAncestorMissing = false } = {}) {
  const segments = normalizeRelativeSegments(rel, label);
  const target = resolve(canonicalRoot, ...segments);
  if (!isInsideRoot(canonicalRoot, target)) {
    throw new Error(`Path escapes ${label}: ${rel}`);
  }
  let current = canonicalRoot;
  let lastStat = null;
  for (let i = 0; i < segments.length; i++) {
    current = join(current, segments[i]);
    let st;
    try {
      st = await lstat(current);
    } catch (err) {
      if (err && err.code === 'ENOENT') {
        return { path: target, exists: false, lstat: null };
      }
      throw err;
    }
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to access symlink in ${label}: ${rel}`);
    }
    const realCurrent = await realpath(current);
    if (!isInsideRoot(canonicalRoot, realCurrent)) {
      throw new Error(`Path resolves outside ${label}: ${rel}`);
    }
    if (i < segments.length - 1 && !st.isDirectory()) {
      if (allowNonDirAncestorMissing) {
        return { path: target, exists: false, lstat: null };
      }
      throw new Error(`Cannot write under non-directory path in ${label}: ${rel}`);
    }
    lastStat = st;
  }
  return { path: target, exists: true, lstat: lastStat };
}

async function removeTree(target, { maxRetries = 3 } = {}) {
  if (!(await pathExists(target))) return;
  const dirs = [];
  const files = [];
  const queue = [target];
  let idx = 0;
  let active = 0;

  await new Promise((resolveDone) => {
    const pump = () => {
      if (idx >= queue.length && active === 0) {
        resolveDone();
        return;
      }
      while (active < IO_CONCURRENCY && idx < queue.length) {
        const dir = queue[idx++];
        dirs.push(dir);
        active += 1;
        readdir(dir, { withFileTypes: true }).then((entries) => {
          for (const entry of entries) {
            const full = join(dir, entry.name);
            if (entry.isDirectory()) queue.push(full);
            else files.push(full);
          }
        }).catch(() => {}).finally(() => {
          active -= 1;
          pump();
        });
      }
    };
    pump();
  });

  await mapWithConcurrency(files, IO_CONCURRENCY, f => rm(f, { force: true }).catch(() => {}));
  for (let i = dirs.length - 1; i >= 0; i--) {
    await rm(dirs[i], { recursive: true, force: true, maxRetries }).catch(() => {});
  }
}

/** `skip`: names left out at any depth; `skipTop`: names left out only directly under `from` (the rollback's own index). */
async function copyTree(from, to, { skip = null, skipTop = null, skipOutsideSymlinks = false, blockedFolders = [], label = 'workspace' } = {}) {
  const canonicalFrom = await resolveCanonicalRoot(from, 'source');
  const blockedMatcher = Array.isArray(blockedFolders) && blockedFolders.length ? createBlockedFolderMatcher(blockedFolders) : null;
  if (blockedMatcher) {
    const rootBlocked = blockedMatcher(from) ?? blockedMatcher(canonicalFrom, { resolveRealpath: false });
    if (rootBlocked) throw new Error(`Blocked: ${rootBlocked} is in your blocked folders (Settings → Tools).`);
  }
  await mkdir(to, { recursive: true });
  const canonicalTo = await resolveCanonicalRoot(to, label);
  const dirQueue = [{ src: canonicalFrom, rel: '' }];
  const dirRels = [];
  const fileOps = [];
  let dirIdx = 0;
  let active = 0;

  await new Promise((resolveDone, rejectDone) => {
    let failed = null;
    const pump = () => {
      if (failed) {
        if (active === 0) rejectDone(failed);
        return;
      }
      if (dirIdx >= dirQueue.length && active === 0) {
        resolveDone();
        return;
      }
      while (!failed && active < IO_CONCURRENCY && dirIdx < dirQueue.length) {
        const { src, rel } = dirQueue[dirIdx++];
        active += 1;
        (async () => {
          const entries = await readdir(src, { withFileTypes: true });
          for (const entry of entries) {
            if (skip && skip.has(entry.name)) continue;
            if (skipTop && src === canonicalFrom && skipTop.has(entry.name)) continue;
            const srcPath = join(src, entry.name);
            const entryRel = rel ? `${rel}/${entry.name}` : entry.name;
            if (entry.isDirectory()) {
              if (blockedMatcher && blockedMatcher(srcPath, { resolveRealpath: false })) continue;
              dirRels.push(entryRel);
              dirQueue.push({ src: srcPath, rel: entryRel });
            } else if (entry.isSymbolicLink()) {
              let realTarget = null;
              try {
                realTarget = await realpath(srcPath);
              } catch {
                realTarget = null;
              }
              if (blockedMatcher && (blockedMatcher(srcPath, { resolveRealpath: false }) || (realTarget && blockedMatcher(realTarget, { resolveRealpath: false })))) {
                continue;
              }
              if (!realTarget || !isInsideRoot(canonicalFrom, realTarget, { allowRoot: true })) {
                if (skipOutsideSymlinks) continue;
                throw new Error(`Refusing to copy symlink resolving outside source: ${entryRel}`);
              }
              const targetRel = relative(canonicalFrom, realTarget);
              let isDirTarget = false;
              try { isDirTarget = (await stat(realTarget)).isDirectory(); } catch { isDirTarget = false; }
              fileOps.push({ kind: 'symlink', src: srcPath, rel: entryRel, targetRel, isDirTarget });
            } else if (entry.isFile()) {
              if (blockedMatcher && blockedMatcher(srcPath, { resolveRealpath: false })) continue;
              fileOps.push({ kind: 'file', src: srcPath, rel: entryRel });
            }
          }
        })().catch((err) => {
          if (!failed) failed = err;
        }).finally(() => {
          active -= 1;
          pump();
        });
      }
    };
    pump();
  });

  // Pre-validate every destination directory and file/symlink before mutating `to`.
  const validatedDirs = await mapWithConcurrency(dirRels, IO_CONCURRENCY, async (entryRel) => {
    const check = await assertContainedPath(canonicalTo, entryRel, { label });
    return { rel: entryRel, dst: check.path };
  });
  const validatedOps = await mapWithConcurrency(fileOps, IO_CONCURRENCY, async (op) => {
    const check = await assertContainedPath(canonicalTo, op.rel, { label });
    return { ...op, dst: check.path };
  });

  for (const d of validatedDirs) {
    await assertContainedPath(canonicalTo, d.rel, { label });
    await mkdir(d.dst, { recursive: true });
  }

  await mapWithConcurrency(validatedOps, IO_CONCURRENCY, async (op) => {
    const check = await assertContainedPath(canonicalTo, op.rel, { label });
    await mkdir(dirname(check.path), { recursive: true });
    if (op.kind === 'symlink') {
      const dstTarget = resolve(canonicalTo, op.targetRel);
      if (!isInsideRoot(canonicalTo, dstTarget, { allowRoot: true })) {
        throw new Error(`Refusing to create symlink outside ${label}: ${op.rel}`);
      }
      const linkTarget = relative(dirname(check.path), dstTarget) || '.';
      await rm(check.path, { force: true });
      await symlink(linkTarget, check.path, process.platform === 'win32' ? (op.isDirTarget ? 'dir' : 'file') : undefined);
    } else {
      await copyFile(op.src, check.path);
    }
  });
}

/** Copy a project folder for a trial, without dependency/VCS folders or blocked folders. */
export async function copyProject(from, to, { blockedFolders = [] } = {}) {
  await copyTree(from, to, { skip: SKIP, skipOutsideSymlinks: true, blockedFolders, label: 'trial copy' });      // (async readdir / copyFile, #8466)
}

/** The question that picks the lever. */
export function leverPrompt(request, steps) {
  return [
    'Below is a plan for a request. Find the ONE biggest lever in it: the single step where stopping, checking the results so far and improving or changing direction would matter most for the quality of the final result.',
    'Rules: never step 1 (nothing exists yet to check); prefer the step right after the first real result exists and before the expensive or hard-to-undo part; choose exactly one step.',
    '',
    `Request: ${request}`,
    'Plan:',
    ...steps.map((s, i) => `${i + 1}. ${s.text}${s.detail ? ` (${s.detail})` : ''}`),
    '',
    'Answer with only this JSON on one line, no other words: {"step": <number>, "why": "<one short plain sentence: why checking here matters most>"}',
  ].join('\n');
}

/** The model's answer as { step, why }, or null. The step is 1-based and must be inside the plan and not the first. */
export function parseLever(text, total) {
  const m = /\{[^{}]*"step"[^{}]*\}/s.exec(String(text ?? ''));
  if (!m) return null;
  try {
    const j = JSON.parse(m[0]);
    const step = Number(j.step);
    if (!Number.isInteger(step) || step < 2 || step > total) return null;
    const why = String(j.why ?? '').replace(/\s+/g, ' ').trim().slice(0, 220);
    return { step, why: why || 'This is where the results so far are worth checking.' };
  } catch { return null; }
}

/** A fixed rule for the lever when the model's answer cannot be used: the step after the first step that makes something. */
export function defaultLever(steps) {
  const n = steps.length;
  const making = steps.findIndex((s, i) => i >= 1 && /\b(write|create|build|draw|implement|generate|make|design|code|add)\b/i.test(s.text));
  let step = making >= 0 ? Math.min(n, making + 2) : Math.ceil(n / 2) + 1;
  step = Math.max(2, Math.min(n, step));
  return { step, why: 'Chosen by a default rule (the answer from the model could not be used): the first results exist after the step before it.', defaulted: true };
}

/** The improvement plan request for B: what is done, what the lever is, and what to write. */
export function improvementPrompt({ request, steps, lever, doneSummaries }) {
  return [
    'You are improving work that is already in progress in this folder. Read .timeskip/context.md and the files first (you may only look, not change anything).',
    `Original request: ${request}`,
    'Original plan:',
    ...steps.map((s, i) => `${i + 1}. ${s.text}`),
    `Steps 1 to ${lever.step - 1} are done in this folder${doneSummaries.length ? ': ' + doneSummaries.join(' ') : '.'}`,
    `Step ${lever.step} ("${steps[lever.step - 1]?.text}") is the checkpoint, chosen because: ${lever.why}`,
    '',
    'Write an IMPROVEMENT PLAN: the numbered steps that should now finish the work, improving or changing direction wherever the results so far show a better way. 2 to 8 short steps. Put a short heading line before the list.',
  ].join('\n');
}

const stepObjectiveBriefing = ctx => ctx;

const ROLLBACK_MAX_RUNS = 3;
const ROLLBACK_MAX_AGE_MS = 48 * 3600_000;

export function createForkTimeskip({ agent, dir, notify = () => {}, now = Date.now, stepTimeoutMs = 15 * 60_000, rollbackMaxRuns = ROLLBACK_MAX_RUNS, rollbackMaxAgeMs = ROLLBACK_MAX_AGE_MS, getBlockedFolders = () => [] }) {
  const runs = new Map();     // id -> internal run
  const runLocks = new Map(); // id -> Promise chain for apply/restore serialization

  async function withRunLock(id, fn) {
    const key = String(id);
    const prev = runLocks.get(key) ?? Promise.resolve();
    let release;
    const next = new Promise(res => { release = res; });
    const tail = prev.then(() => next);
    runLocks.set(key, tail);
    await prev;
    try {
      return await fn();
    } finally {
      release();
      if (runLocks.get(key) === tail) runLocks.delete(key);
    }
  }

  const pub = r => ({
    id: r.id, kind: 'fork', phase: r.phase, workspace: r.workspace, prompt: r.prompt, startedAt: r.startedAt / 1000, finishedAt: r.finishedAt ? r.finishedAt / 1000 : null,
    attempts: [], checkpoints: [], selectedCheckpoint: null, decision: r.decision ?? null, needsUserReview: r.phase === 'completed' && !!r.b?.root && !r.decision,
    error: r.error, plan: r.plan, lever: r.lever, a: r.a, b: r.b, labels: { original: 'A', updated: 'B' }, activity: r.activity,
  });
  const saveFile = r => join(dir, r.id, 'run.json');
  const persist = r => {
    const payload = JSON.stringify(pub(r));
    const next = (r._persistChain ?? Promise.resolve()).then(async () => {
      if (r._deleted) return;
      try {
        await mkdir(join(dir, r.id), { recursive: true });
        if (r._deleted) return;
        const tmp = saveFile(r) + '.tmp';
        await writeFile(tmp, payload);
        await rename(tmp, saveFile(r));
      } catch { /* memory only */ }
    });
    r._persistChain = next;
    return next;
  };

  async function pruneRollbacks() {
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    const cutoff = now() - rollbackMaxAgeMs;
    const found = [];
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const runDir = join(dir, entry.name);
      const back = join(runDir, 'rollback');
      if (!(await pathExists(back))) continue;
      let mtimeMs = 0;
      try { mtimeMs = (await stat(back)).mtimeMs; } catch { continue; }
      if (mtimeMs <= cutoff) {
        try { await removeTree(back); } catch { /* ignore */ }
        if (!(await pathExists(join(runDir, 'A'))) && !(await pathExists(join(runDir, 'B')))) {
          try { await removeTree(runDir); } catch { /* ignore */ }
          runs.delete(entry.name);
        }
      } else {
        found.push({ id: entry.name, runDir, back, mtimeMs });
      }
    }
    found.sort((a, b) => b.mtimeMs - a.mtimeMs);
    for (const old of found.slice(Math.max(0, rollbackMaxRuns))) {
      try { await removeTree(old.back); } catch { /* ignore */ }
      if (!(await pathExists(join(old.runDir, 'A'))) && !(await pathExists(join(old.runDir, 'B')))) {
        try { await removeTree(old.runDir); } catch { /* ignore */ }
        runs.delete(old.id);
      }
    }
  }

  async function sweepAndReloadOnStartup() {
    try { await mkdir(dir, { recursive: true }); } catch { /* ignore */ }
    let entries;
    try { entries = await readdir(dir, { withFileTypes: true }); } catch { return; }
    const cutoff = now() - rollbackMaxAgeMs;
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      if (runs.has(entry.name)) continue;
      const runDir = join(dir, entry.name);
      const metaFile = join(runDir, 'run.json');
      let parsed = null;
      try {
        parsed = JSON.parse(await readFile(metaFile, 'utf8'));
      } catch { parsed = null; }
      if (!parsed || typeof parsed !== 'object' || parsed.phase !== 'completed' || !parsed.id || !parsed.workspace) {
        // Dead-session in-progress, failed, cancelled, or corrupt run directory: remove orphaned A/ & B/ copies.
        try { await removeTree(runDir); } catch { /* best effort */ }
        continue;
      }
      let tsMs = parsed.finishedAt ? parsed.finishedAt * 1000 : parsed.startedAt ? parsed.startedAt * 1000 : 0;
      if (!tsMs) {
        try { tsMs = (await stat(runDir)).mtimeMs; } catch { tsMs = 0; }
      }
      const [hasA, hasB, hasBack] = await Promise.all([
        pathExists(join(runDir, 'A')),
        pathExists(join(runDir, 'B')),
        pathExists(join(runDir, 'rollback')),
      ]);
      if (tsMs <= cutoff || (!hasA && !hasB && !hasBack)) {
        try { await removeTree(runDir); } catch { /* best effort */ }
        continue;
      }
      if (parsed.decision && (hasA || hasB)) {
        try { await removeTree(join(runDir, 'A')); } catch { /* ignore */ }
        try { await removeTree(join(runDir, 'B')); } catch { /* ignore */ }
      }
      const id = String(parsed.id);
      if (runs.has(id)) continue;
      runs.set(id, {
        id,
        chatId: null,
        prompt: String(parsed.prompt ?? ''),
        workspace: resolve(parsed.workspace),
        phase: 'completed',
        startedAt: Number(parsed.startedAt ?? 0) * 1000,
        finishedAt: parsed.finishedAt ? Number(parsed.finishedAt) * 1000 : tsMs,
        decision: parsed.decision ?? null,
        error: parsed.error ?? null,
        plan: parsed.plan ?? null,
        lever: parsed.lever ?? null,
        a: { ...(parsed.a ?? { state: 'done' }), root: join(runDir, 'A') },
        b: parsed.b ? { ...parsed.b, ...(parsed.b.root ? { root: join(runDir, 'B') } : {}) } : null,
        activity: parsed.activity ?? null,
        stopping: false,
        chats: [],
      });
    }
    await pruneRollbacks();
  }
  const ready = sweepAndReloadOnStartup().catch(() => {});
  let lastSent = new Map();
  const announce = r => {
    persist(r);
    const view = { id: r.id, phase: r.phase, activity: r.activity, plan: r.plan, lever: r.lever, a: r.a, b: r.b };
    const key = JSON.stringify(view);
    if (lastSent.get(r.id) !== key) { lastSent.set(r.id, key); notify('timeskip', JSON.parse(key)); }
  };
  const say = (r, code, text, args = {}) => { r.activity = { code, text, args }; announce(r); };
  // The page's older phase names keep working (queued/checkpointing/generating/checking/completed); the new fields say the rest.
  const setPhase = (r, phase) => { r.phase = phase; announce(r); };

  async function ask(r, chatId, line, ws, choice, thinking, mode = 'plan') {
    let text = '';
    await agent.runTurn({ chatId, message: line, workspacePath: ws, choice, mode, thinking, onFrame: f => { if (f.type === 'delta') text += f.text; } });
    return text;
  }

  /**
   * One plan step in its own session: tried twice if it ends early; stopped when it takes longer than `stepTimeoutMs` (a small model that keeps
   * debugging one step must not hold the whole version for an hour). A step that cannot finish (too long, or a look-in-a-browser step on a machine
   * with no screen) is left as it is with a plain note and the next step goes on; any other step that fails ends the version.
   * Returns 'done' | 'skipped' | 'failed' | 'stopped'.
   */
  async function runOneStep(r, { tag, chat, planId, plan, at, root, choice, thinking, onFrame, shouldStop = () => r.stopping }) {
    let finished = false, timedOut = false;
    for (let attempt = 0; attempt < 2 && !finished && !timedOut && !shouldStop(); attempt++) {
      if (attempt) { agent.reopenPlan(chat); say(r, tag + '-retry', `${tag.toUpperCase()}, trying step ${at + 1} again…`, { step: at + 1 }); }
      agent.resetSession(chat);
      const turn = agent.planGoal({ chatId: chat, planId, once: true, workspacePath: root, mode: 'bypass', choice, thinking, onFrame });
      let timer;
      let raced;
      try {
        raced = await Promise.race([turn.then(() => 'ended'), new Promise(res => { timer = setTimeout(() => res('timeout'), stepTimeoutMs); timer.unref?.(); })]);
      } finally {
        clearTimeout(timer);
      }
      if (raced === 'timeout') { timedOut = true; try { await agent.stop(chat, { waitMs: 15_000 }); } catch { /* ending anyway */ } await turn.catch(() => {}); }
      if (shouldStop()) return 'stopped';
      finished = agent.planState(chat)?.steps[at]?.state === 'done';
    }
    if (shouldStop()) return 'stopped';
    if (finished) return 'done';
    if (timedOut || isViewStep(plan.steps[at].text)) {
      agent.skipStep(chat, at, timedOut ? 'This step took too long, so it was left as it is.' : 'Could not look at the page here; the files were checked instead.');
      say(r, tag + '-skip', timedOut ? `${tag.toUpperCase()}, step ${at + 1} took too long and was left as it is.` : `${tag.toUpperCase()}, step ${at + 1} (viewing the page) was skipped on this machine.`, { step: at + 1 });
      return 'skipped';
    }
    return 'failed';
  }

  async function runFlow(r, { choice, thinking, slots }) {
    const aChat = `ts:${r.id}:A`, bChat = `ts:${r.id}:B`, leverChat = `ts:${r.id}:lever`;
    r.chats = [aChat, bChat, leverChat];
    const stopped = () => r.stopping;
    let bDone = null, bError = null, bSettled = false, bAbort = false;
    const bStopped = () => r.stopping || bAbort;
    const launchB = startFn => {
      bError = null;
      bSettled = false;
      let p;
      try { p = Promise.resolve(startFn()); } catch (e) { p = Promise.reject(e); }
      bDone = p.catch(e => { bError = e; }).finally(() => { bSettled = true; });
      return bDone;
    };
    const settleB = async () => {
      bAbort = true;
      if (bDone && !bSettled) {
        try { await agent.stop?.(bChat, { waitMs: 8000 }); } catch { /* best effort */ }
      }
      if (bDone) await bDone;
    };
    try {
      // Yield to the event loop before starting the workspace copy so start() returns immediately.
      await new Promise(res => setImmediate(res));
      await ready;
      if (stopped()) return;
      // 1. plan
      setPhase(r, 'checkpointing'); say(r, 'planning', 'Planning the work…');
      await copyProject(r.workspace, r.a.root, { blockedFolders: getBlockedFolders() });
      if (stopped()) return;
      await agent.planCommand({ chatId: aChat, line: r.prompt, workspacePath: r.a.root, choice, thinking, mode: 'plan', onFrame: f => { if (f.type === 'status' && f.text) say(r, 'planning', f.text, f.args ?? {}); } });
      if (stopped()) return;
      const plan = agent.planState(aChat);
      if (!plan || plan.steps.length < 2) throw new Error('The assistant could not split this request into steps. Describe the steps you want, or use /goal instead.');
      agent.setPlanBriefing(aChat, UNATTENDED);
      agent.planControl({ chatId: aChat, planId: plan.id, action: 'approve' });
      r.plan = { id: plan.id, title: plan.title, steps: plan.steps.map(s => ({ id: s.id, text: s.text, detail: s.detail })) };
      announce(r);
      // 2. the lever
      say(r, 'choosing-lever', 'Choosing the step that matters most…');
      let lever = null;
      if (plan.steps.length >= 3) {
        try { const said = await ask(r, leverChat, leverPrompt(r.prompt, plan.steps), r.a.root, choice, 'Low'); if (process.env.TS_DEBUG) console.log('lever said:', JSON.stringify(said).slice(0, 300)); lever = parseLever(said, plan.steps.length); } catch (e) { lever = null; if (process.env.TS_DEBUG) console.log('lever failed', e.message); }
        if (stopped()) return;
        lever ??= defaultLever(plan.steps);
      }
      r.lever = lever ? { step: lever.step, total: plan.steps.length, text: plan.steps[lever.step - 1].text, why: lever.why, defaulted: !!lever.defaulted } : null;
      if (!r.lever) { r.b = { state: 'none', note: 'This plan is too short to be worth forking: only A runs.' }; }
      announce(r);

      // 3. A runs all the way; B forks when A has finished the step before the lever
      const doneSummaries = [];
      const startB = async () => {
        r.b.state = 'planning'; r.b.waiting = false; say(r, 'b-planning', 'B: planning the improved path…');
        await agent.planCommand({ chatId: bChat, line: improvementPrompt({ request: r.prompt, steps: plan.steps, lever, doneSummaries }), workspacePath: r.b.root, choice, thinking, mode: 'plan', onFrame: () => {} });
        if (bStopped()) return;
        const bp = agent.planState(bChat);
        if (!bp || bp.steps.length < 2) { r.b.state = 'failed'; r.b.note = 'The improvement plan could not be written, so only A is shown.'; announce(r); return; }
        agent.setPlanBriefing(bChat, UNATTENDED + ' This work continues from a first attempt that is already in this folder; its notes are in .timeskip/context.md (read them first). Improve on it where it is weak instead of starting over.');
        agent.planControl({ chatId: bChat, planId: bp.id, action: 'approve' });
        r.b.plan = bp.steps.map(s => ({ id: s.id, text: s.text }));
        r.b.state = 'running'; r.b.total = bp.steps.length; announce(r);
        for (let at = 0; at < bp.steps.length && !bStopped(); at++) {
          const res = await runOneStep(r, { tag: 'b', chat: bChat, planId: bp.id, plan: bp, at, root: r.b.root, choice, thinking, shouldStop: bStopped,
            onFrame: f => {
              if (bStopped()) return;
              if (f.type === 'error') r.b.note = String(f.message ?? '').slice(0, 240);
              if (f.type === 'goal' && f.goal?.blocked) r.b.note = String(f.goal.blocked).slice(0, 240);
              if (f.type === 'plan-step') { r.b.step = f.index; r.b.total = f.total; r.b.text = f.text; r.b.line = f.line; say(r, 'b-step', `B, ${f.line}`, { step: f.index, steps: f.total }); }
            } });
          if (res === 'stopped') return;
          if (res === 'failed') break;
        }
        if (bStopped()) return;
        const end = agent.planState(bChat);
        r.b.state = end?.steps.every(x => ['done', 'skipped'].includes(x.state)) ? 'done' : 'failed';
        if (r.b.state === 'done') r.b.note = end.steps.some(x => x.state === 'skipped') ? 'A step that could not finish was left as it is.' : null;
        if (r.b.state === 'failed') r.b.note = bStopped() ? 'Stopped.' : 'B did not finish, so only A is shown.';
        announce(r);
      };
      let forked = false;
      const forkNow = async () => {
        if (forked || !r.lever || stopped()) return;
        forked = true;
        await copyProject(r.a.root, r.b.root, { blockedFolders: getBlockedFolders() });
        await mkdir(join(r.b.root, '.timeskip'), { recursive: true });
        await writeFile(join(r.b.root, '.timeskip', 'context.md'), [
          `# Work so far (copied from the first attempt, A)`, '', `Request: ${r.prompt}`, '', 'Plan:', ...plan.steps.map((s, i) => `${i + 1}. ${s.text}`), '',
          `Steps 1 to ${lever.step - 1} are done in this folder.`, ...r.a.summaries.map(s => `- ${s}`), '', `Checkpoint step ${lever.step}: ${plan.steps[lever.step - 1].text}`, `Why this step: ${lever.why}`, ''].join('\n'));
        if (stopped()) return;
        r.b = { ...r.b, root: r.b.root, state: 'waiting', waiting: slots < 2, step: 0, total: 0 };
        doneSummaries.push(...r.a.summaries);
        announce(r);
        if (slots >= 2 && !stopped()) launchB(startB);
      };
      r.b ??= {};
      if (r.lever) { r.b = { state: 'pending', root: join(dir, r.id, 'B'), waiting: slots < 2 }; }
      r.a.state = 'running'; r.a.total = plan.steps.length; setPhase(r, 'generating'); announce(r);
      // Each step is its own turn in its own agent session (the folder carries the work from step to step): a small model window never fills up
      // across a long plan. The fork happens between two steps, so B gets exactly the files of the finished steps.
      for (let at = 0; at < plan.steps.length && !stopped(); at++) {
        const res = await runOneStep(r, { tag: 'a', chat: aChat, planId: plan.id, plan, at, root: r.a.root, choice, thinking,
          onFrame: f => {
            if (f.type === 'error') r.a.note = String(f.message ?? '').slice(0, 240);
            if (f.type === 'goal' && f.goal) r.a.goal = { phase: f.goal.phase, blocked: f.goal.blocked ?? null, round: f.goal.round };
            if (f.type === 'plan-step') {
              r.a.step = f.index; r.a.total = f.total; r.a.text = f.text; r.a.line = f.line;
              if (f.state === 'done') r.a.summaries.push(`${f.index}. ${f.text}${f.summary ? ': ' + f.summary : ''}`);
              say(r, 'a-step', `A, ${f.line}`, { step: f.index, steps: f.total });
            }
          } });
        if (res === 'stopped') return;
        if (res === 'failed') break;
        if (r.lever && at + 1 === r.lever.step - 1) { try { await forkNow(); } catch (e) { r.b = { ...r.b, state: 'failed', note: 'B could not be prepared, so only A is shown.' }; } }
      }
      if (stopped()) return;
      const aEnd = agent.planState(aChat);
      r.a.state = aEnd?.steps.every(x => ['done', 'skipped'].includes(x.state)) ? 'done' : 'failed';
      announce(r);
      if (r.a.state !== 'done') throw new Error('A did not finish the plan' + (r.a.note ? ' (' + r.a.note + ')' : r.a.goal?.blocked ? ' (' + r.a.goal.blocked + ')' : '') + ', so there is nothing to compare. Your files were not changed.');
      if (r.lever && !forked) { await forkNow(); }
      if (r.lever && slots < 2 && r.b.state === 'waiting' && !stopped()) { say(r, 'b-waiting', 'A is done. B starts now (one model slot: B waited for A).'); launchB(startB); }
      if (bDone) {
        await bDone;
        if (bError !== null && !stopped()) {
          r.b.state = 'failed';
          r.b.note = 'B stopped: ' + String(bError?.message ?? bError).slice(0, 160);
        }
      }
      if (stopped()) return;
      setPhase(r, 'checking'); say(r, 'comparing', 'Comparing A and B…');
      r.finishedAt = now();
      r.activity = r.b?.state === 'done' ? { code: 'ready', text: 'Both versions are ready. Compare A and B, then keep the one you like.', args: {} } : { code: 'ready', text: 'The result is ready.' + (r.b?.note ? ' ' + r.b.note : ''), args: {} };
      setPhase(r, 'completed');
    } catch (e) {
      if (stopped()) return;
      await settleB();
      if (stopped()) return;
      r.error = String(e.message ?? e).slice(0, 400); r.finishedAt = now(); r.activity = null; setPhase(r, 'failed');
    } finally {
      await settleB();
      for (const c of r.chats) { try { agent.forget?.(c); } catch { /* best effort */ } }
    }
  }

  return {
    ready,
    /** Start a run; resolves at once with the first snapshot. */
    start({ prompt, workspace, chatId = null, choice, thinking = 'Low', slots = 1 }) {
      const id = randomUUID().replaceAll('-', '');
      const r = { id, chatId, prompt: String(prompt ?? '').trim().slice(0, 4000), workspace: resolve(workspace), phase: 'queued', startedAt: now(), finishedAt: null, error: null, plan: null, lever: null, b: null, activity: { code: 'planning', text: 'Planning the work…', args: {} }, stopping: false,
        a: { state: 'pending', root: join(dir, id, 'A'), step: 0, total: 0, summaries: [] }, chats: [] };
      runs.set(id, r);
      announce(r);
      r.done = runFlow(r, { choice, thinking, slots });
      return pub(r);
    },
    has: async (id) => { await ready; return runs.has(String(id)); },
    status: async (id) => { await ready; const r = runs.get(String(id)); return r ? pub(r) : null; },
    list: async () => { await ready; return [...runs.values()].map(pub); },
    byChat: chatId => [...runs.values()].find(r => r.chatId === chatId && !TERMINAL.has(r.phase))?.id ?? null,
    async stop(id) {
      await ready;
      const r = runs.get(String(id)); if (!r) return false;
      if (TERMINAL.has(r.phase)) return false;
      r.stopping = true;
      await Promise.allSettled((r.chats ?? []).map(c => agent.stop(c, { waitMs: 8000 })));
      r.finishedAt = now(); r.activity = null; r.phase = 'cancelled'; if (r.a) r.a.state = r.a.state === 'done' ? 'done' : 'stopped'; if (r.b?.state && r.b.state !== 'done') r.b.state = 'stopped';
      announce(r);
      try { await r.done; } catch { /* ended */ }
      r._deleted = true;
      try { await r._persistChain; } catch { /* ignore */ }
      try { await removeTree(join(dir, r.id), { maxRetries: 3 }); } catch { /* best effort */ }
      return true;
    },
    /** A against B (or the original against A when there was no fork). */
    async files(id) {
      await ready;
      const r = runs.get(String(id)); if (!r || !TERMINAL.has(r.phase) || r.phase === 'cancelled') return null;
      return diffRun(recordOf(r));
    },
    async image(id, rel, version) {
      await ready;
      const r = runs.get(String(id)); return r ? imageOf(r, rel, version) : null;
    },
    /** Keep A or B: copy what differs into the person's folder, keeping the replaced files for "put the original back". */
    async apply({ id, which = 'b', restore = false }) {
      await ready;
      return withRunLock(id, async () => {
        const r = runs.get(String(id));
        if (!r) throw new Error('No such Time-skip run.');
        const back = join(dir, r.id, 'rollback');
        const canonicalWorkspace = await resolveCanonicalRoot(r.workspace, 'workspace');
        if (restore) {
          if (!(await pathExists(back))) throw new Error('There is nothing to put back.');
          const index = await readIndex(back);
          const createdList = Array.isArray(index?.created) ? index.created : [];
          // Validate every created path before mutating the workspace.
          await mapWithConcurrency(createdList, IO_CONCURRENCY, async (rel) => {
            await assertContainedPath(canonicalWorkspace, rel, { label: 'workspace', allowNonDirAncestorMissing: true });
          });
          await copyTree(back, canonicalWorkspace, { skipTop: new Set(['.index.json']), label: 'workspace' });
          await mapWithConcurrency(createdList, IO_CONCURRENCY, async (rel) => {
            const check = await assertContainedPath(canonicalWorkspace, rel, { label: 'workspace', allowNonDirAncestorMissing: true });
            if (!check.exists) return;
            try { await rm(check.path, { force: true }); } catch { /* gone */ }
          });
          await removeTree(back);
          r.decision = null;
          await persist(r);
          if (!(await pathExists(join(dir, r.id, 'A'))) && !(await pathExists(join(dir, r.id, 'B')))) {
            try { await removeTree(join(dir, r.id)); } catch { /* ignore */ }
          }
          return { restored: true };
        }
        if (r.phase !== 'completed') throw new Error('This run has not finished.');
        if (await pathExists(back)) throw new Error('A result is already in your files. Put the original back first.');
        const from = which === 'a' ? r.a.root : (r.b?.root && r.b.state === 'done' ? r.b.root : null);
        if (!from) throw new Error('B is not available: only A can be kept.');
        if (!(await pathExists(from))) throw new Error('The trial copies for this run are no longer on disk.');
        const canonicalFrom = await resolveCanonicalRoot(from, 'trial copy');
        const rels = (await walk(canonicalFrom)).filter(rel => !isNoisePath(rel));
        // Validate every source and destination path before creating rollback or mutating the workspace.
        const planned = await mapWithConcurrency(rels, IO_CONCURRENCY, async (rel) => {
          const srcCheck = await assertContainedPath(canonicalFrom, rel, { label: 'trial copy' });
          const dstCheck = await assertContainedPath(canonicalWorkspace, rel, { label: 'workspace' });
          return { rel, src: srcCheck.path, dst: dstCheck.path };
        });
        await mkdir(back, { recursive: true });
        const canonicalBack = await resolveCanonicalRoot(back, 'rollback');
        const created = []; let copied = 0;
        await mapWithConcurrency(planned, IO_CONCURRENCY, async ({ rel, src }) => {
          const dstCheck = await assertContainedPath(canonicalWorkspace, rel, { label: 'workspace' });
          const dst = dstCheck.path;
          const dstExists = dstCheck.exists;
          if (dstExists && await sameBytes(src, dst, { maxBytes: null })) return;
          if (dstExists) {
            const backDst = (await assertContainedPath(canonicalBack, rel, { label: 'rollback' })).path;
            await mkdir(dirname(backDst), { recursive: true });
            await copyFile(dst, backDst);
          } else {
            created.push(rel);
          }
          await mkdir(dirname(dst), { recursive: true });
          await copyFile(src, dst);
          copied += 1;
        });
        created.sort();
        await writeFile(join(back, '.index.json'), JSON.stringify({ created }));
        try { await removeTree(join(dir, r.id, 'A')); } catch { /* best effort */ }
        try { await removeTree(join(dir, r.id, 'B')); } catch { /* best effort */ }
        r.decision = which;
        await persist(r);
        await pruneRollbacks();
        return { applied: which, files: copied };
      });
    },
  };

  function recordOf(r) {
    if (r.b?.root && r.b.state === 'done') return { checkpoints: [{ id: 'cp-a', label: 'baseline', path: r.a.root }, { id: 'cp-b', label: 'b', path: r.b.root }], selected_checkpoint: 'cp-b', attempts: [] };
    return { checkpoints: [{ id: 'cp-orig', label: 'baseline', path: r.workspace }], selected_checkpoint: 'cp-orig', attempts: [{ index: 1, path: r.a.root }] };
  }
  function imageOf(r, rel, version) { return runImagePath(recordOf(r), rel, version); }
}

async function walk(root) {
  const out = [];
  const queue = [root];
  let idx = 0;
  let active = 0;
  await new Promise((resolveDone) => {
    const pump = () => {
      if (idx >= queue.length && active === 0) {
        resolveDone();
        return;
      }
      while (active < IO_CONCURRENCY && idx < queue.length) {
        const dir = queue[idx++];
        active += 1;
        readdir(dir, { withFileTypes: true }).then((entries) => {
          for (const e of entries) {
            const full = join(dir, e.name);
            if (e.isDirectory()) {
              if (!SKIP.has(e.name)) queue.push(full);
            } else if (e.isFile()) {
              out.push(relative(root, full).split(sep).join('/'));
            }
          }
        }).catch(() => {}).finally(() => {
          active -= 1;
          pump();
        });
      }
    };
    pump();
  });
  return out;
}

async function readIndex(back) {
  try { return JSON.parse(await readFile(join(back, '.index.json'), 'utf8')); } catch { return { created: [] }; }
}
void stepObjectiveBriefing;
