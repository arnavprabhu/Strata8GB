/**
 * Time-skip, from the App Host.
 *
 * Strata Control owns the job: checkpointing, isolated candidates, the checks and the decision all
 * live in `strata_control/time_skip.py` and are driven through the `strata timeskip` CLI. This
 * module is only the bridge — it starts that command, streams its output, and reads back the durable
 * `run.json` the job writes.
 *
 * Two rules it must not break:
 *
 *   1. **It never decides anything.** Whether a candidate was kept is the job's answer, read from
 *      disk. This module does not compute a status, a score or a progress fraction.
 *   2. **It never reports progress it does not have.** The job's phases are coarse and a check can
 *      take minutes with nothing to say, so the stream carries what the command actually printed and
 *      the UI shows a phase, not a percentage.
 *
 * A run is a job, not a request: it outlives the HTTP call that started it. The endpoint returns the
 * run id immediately and the client follows it with `/api/timeskip/status`.
 */
import { spawn } from 'node:child_process';
import { endTreeThenKill, ownGroup } from './process-tree.mjs';
import { access, open, readdir, readFile, realpath, rm, stat } from 'node:fs/promises';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { timeSkipDir } from './platform-paths.mjs';

const IO_CONCURRENCY = 12;
const COMPARE_CHUNK_BYTES = 64 * 1024;

async function pathExists(p) {
  try { await access(p); return true; } catch { return false; }
}

/** Run async work over `items` with at most `limit` concurrent operations, preserving order. */
export async function mapWithConcurrency(items, limit, fn) {
  if (!items.length) return [];
  const results = new Array(items.length);
  let next = 0;
  const workerCount = Math.max(1, Math.min(limit, items.length));
  const workers = Array.from({ length: workerCount }, async () => {
    while (next < items.length) {
      const idx = next++;
      results[idx] = await fn(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return results;
}

/** Where runs are recorded. Mirrors the CLI's own default resolution. */
function stateDir(env = process.env) {
  return timeSkipDir(env);
}

async function readRun(root, id) {
  const file = join(root, id, 'run.json');
  try {
    return JSON.parse(await readFile(file, 'utf8'));
  } catch {
    // A partially written record is not a run: the job writes atomically, so a parse failure means
    // something else touched the file. Report it as missing rather than as an empty run.
    return null;
  }
}

async function listRuns(root) {
  let entries;
  try { entries = await readdir(root, { withFileTypes: true }); } catch { return []; }
  const dirs = entries.filter(e => e.isDirectory()).map(e => e.name);
  const runs = await mapWithConcurrency(dirs, IO_CONCURRENCY, name => readRun(root, name));
  const out = [];
  for (const run of runs) {
    if (run) out.push(summarise(run));
  }
  return out.sort((a, b) => (b.startedAt ?? 0) - (a.startedAt ?? 0));
}

/**
 * The projection the UI consumes.
 *
 * Everything here is copied from the job's own record. `decision` and `needsUserReview` are the
 * job's answers; `phase` is its current state. There is deliberately no derived `percent`.
 */
function summarise(run) {
  const attempts = run.attempts ?? [];
  const checkpoints = run.checkpoints ?? [];
  return {
    id: run.id,
    phase: run.state,
    workspace: run.workspace,
    prompt: run.prompt,
    startedAt: run.started_at ?? null,
    finishedAt: run.finished_at ?? null,
    attempts: attempts.map((a) => ({
      index: a.index,
      decision: a.decision ?? null,
      reason: a.reason ?? '',
      checks: (a.checks ?? []).map((c) => ({ id: c.id, outcome: c.outcome, kind: c.kind })),
    })),
    checkpoints: checkpoints.map((c) => ({
      id: c.id,
      label: c.label,
      digest: c.digest,
      checks: (c.checks ?? []).map((x) => ({ id: x.id, outcome: x.outcome, kind: x.kind })),
    })),
    selectedCheckpoint: run.selected_checkpoint ?? null,
    decision: run.decision ?? null,
    // `unknown` checks must survive to the UI as unknown; a caller that renders this as a failure
    // or as a pass is the bug this field exists to prevent.
    needsUserReview: Boolean(run.decision?.needs_user_review),
    error: run.error ?? null,
  };
}

const TERMINAL = new Set(['completed', 'cancelled', 'failed', 'interrupted']);
const SKIP_DIRS = new Set(['.git', '.strata', '__pycache__', 'node_modules']);
const MAX_TEXT_BYTES = 200_000;
const MAX_LISTED = 60;
const MAX_WITH_TEXT = 12;

/** Every file under a folder, as relative forward-slash paths. */
async function walkFiles(root) {
  const out = [];
  if (!root || !(await pathExists(root))) return out;
  const queue = [root];
  let idx = 0;
  let active = 0;
  await new Promise((resolveDone) => {
    const pump = () => {
      if (out.length > 5000 || (idx >= queue.length && active === 0)) {
        if (active === 0) resolveDone();
        return;
      }
      while (active < IO_CONCURRENCY && idx < queue.length && out.length <= 5000) {
        const dir = queue[idx++];
        active += 1;
        readdir(dir, { withFileTypes: true }).then((entries) => {
          for (const entry of entries) {
            if (out.length > 5000) break;
            const full = join(dir, entry.name);
            if (entry.isDirectory()) {
              if (!SKIP_DIRS.has(entry.name)) queue.push(full);
            } else if (entry.isFile()) {
              out.push(relative(root, full).split('\\').join('/'));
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
  return out.sort();
}

async function readText(path) {
  try {
    if ((await stat(path)).size > MAX_TEXT_BYTES) return { big: true };
    const buffer = await readFile(path);
    if (buffer.subarray(0, 4096).includes(0)) return { binary: true };
    return { text: buffer.toString('utf8') };
  } catch { return { missing: true }; }
}

/** Whether two files hold the same bytes (a big file that did not change must not be listed as changed). Files over `maxBytes` (default 64 MB) are treated as changed. */
export async function sameBytes(a, b, { maxBytes = 64 * 1024 * 1024 } = {}) {
  let fa = null;
  let fb = null;
  try {
    const [sa, sb] = await Promise.all([stat(a), stat(b)]);
    if (sa.size !== sb.size) return false;
    if (maxBytes !== null && sa.size > maxBytes) return false;
    if (sa.size === 0) return true;
    if (sa.size <= COMPARE_CHUNK_BYTES) {
      const [ba, bb] = await Promise.all([readFile(a), readFile(b)]);
      return ba.equals(bb);
    }
    [fa, fb] = await Promise.all([open(a, 'r'), open(b, 'r')]);
    const bufA = Buffer.allocUnsafe(COMPARE_CHUNK_BYTES);
    const bufB = Buffer.allocUnsafe(COMPARE_CHUNK_BYTES);
    let offset = 0;
    while (offset < sa.size) {
      const toRead = Math.min(COMPARE_CHUNK_BYTES, sa.size - offset);
      const [ra, rb] = await Promise.all([
        fa.read(bufA, 0, toRead, offset),
        fb.read(bufB, 0, toRead, offset),
      ]);
      if (ra.bytesRead !== rb.bytesRead || ra.bytesRead === 0) return false;
      if (!bufA.subarray(0, ra.bytesRead).equals(bufB.subarray(0, rb.bytesRead))) return false;
      offset += ra.bytesRead;
    }
    return true;
  } catch {
    return false;
  } finally {
    await Promise.allSettled([fa?.close(), fb?.close()]);
  }
}

/** What the assistant is told for one revision attempt. It works on a copy, so it is told to stay in it and to say what it did. */
export function timeskipRevisionMessage(request) {
  return [
    'You are improving a copy of the user\'s work. The current folder is that copy: the original is safe and you cannot see it.',
    'Rules:',
    '1. Work only inside the current folder. Never read or write outside it.',
    '2. Make the change the user asked for by creating or editing files here. If the folder is empty, create the file(s) the request needs.',
    '3. Do not delete the user\'s files unless the request says to.',
    '4. Do not run long programs or start servers.',
    '5. When you are done, answer in one or two plain sentences: what you changed.',
    '',
    'The request:',
    String(request).trim(),
  ].join('\n');
}

/**
 * Forget a trial the host drove: its entry, its model choice, and the chat's pointer to it, but only while that pointer is still this trial.
 * A chat can start a second trial before the first ends; the first one's end used to remove the chat's pointer to the second, so the chat's
 * Stop went to the assistant and the running trial went on (#4611).
 * @param {{trials: Map<string, {chatId?: string|null}>, trialByChat: Map<string, string>, choices?: Map<string, unknown>}} maps
 */
export function forgetTrial({ trials, trialByChat, choices }, id) {
  const trial = trials.get(id);
  trials.delete(id);
  choices?.delete(id);
  if (trial?.chatId && trialByChat.get(trial.chatId) === id) trialByChat.delete(trial.chatId);
}

/** End a process and everything it started (the job, the Python it runs, the revision command and its Node). */
function killTree(child) {
  endTreeThenKill(child);          // Windows: taskkill /T. Linux and macOS: the job leads its own process group (startDetached), so the group is ended (#4529 #4570)
}

/** How big a folder is, stopping early once it is clearly too big to copy for a trial. */
export async function measureFolder(root, { maxFiles = 3000, maxBytes = 300 * 1024 * 1024 } = {}) {
  let files = 0, bytes = 0, tooBig = false;
  const dirQueue = [root];
  const fileQueue = [];
  let dirIdx = 0;
  let fileIdx = 0;
  let active = 0;

  await new Promise((resolveDone) => {
    const pump = () => {
      if (tooBig || (dirIdx >= dirQueue.length && fileIdx >= fileQueue.length && active === 0)) {
        if (active === 0) resolveDone();
        return;
      }
      while (!tooBig && active < IO_CONCURRENCY) {
        if (fileIdx < fileQueue.length) {
          const full = fileQueue[fileIdx++];
          active += 1;
          stat(full).then((st) => {
            if (tooBig) return;
            bytes += st.size;
            if (bytes > maxBytes) tooBig = true;
          }).catch(() => {}).finally(() => {
            active -= 1;
            pump();
          });
        } else if (dirIdx < dirQueue.length) {
          const dir = dirQueue[dirIdx++];
          active += 1;
          readdir(dir, { withFileTypes: true }).then((entries) => {
            for (const entry of entries) {
              if (tooBig) break;
              const full = join(dir, entry.name);
              if (entry.isDirectory()) {
                if (!SKIP_DIRS.has(entry.name)) dirQueue.push(full);
              } else if (entry.isFile()) {
                files += 1;
                if (files > maxFiles) { tooBig = true; break; }
                fileQueue.push(full);
              }
            }
          }).catch(() => {}).finally(() => {
            active -= 1;
            pump();
          });
        } else {
          break;
        }
      }
    };
    pump();
  });

  return { files, bytes, tooBig };
}

/**
 * What a run changed, file by file: the saved original against the revision, for the Compare view.
 * Reads the folders the job itself kept; it decides nothing.
 */
/** Pictures the Compare view shows side by side (read as bytes through /api/timeskip/file, never as text). */
export const IMAGE_TYPES = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', svg: 'image/svg+xml', bmp: 'image/bmp' };
const MAX_IMAGE_BYTES = 12 * 1024 * 1024;
export const imageTypeOf = path => IMAGE_TYPES[String(path).split('.').pop().toLowerCase()] ?? null;

/** The two folders a run compares: the saved original and the revision (or the last attempt when the checks kept nothing). */
export function runRoots(record) {
  const baseline = (record.checkpoints ?? []).find(c => c.label === 'baseline');
  const selected = (record.checkpoints ?? []).find(c => c.id === record.selected_checkpoint);
  const attempts = record.attempts ?? [];
  const last = attempts[attempts.length - 1] ?? null;
  const useAttempt = !selected || selected.id === baseline?.id;
  return { baseRoot: baseline?.path ?? null, updatedRoot: (useAttempt ? last?.path : selected?.path) ?? null, useAttempt, last };
}

/** The absolute path of one picture of a run, for one side, or null: not a picture, not inside the run's folder, missing or too big. */
export async function runImagePath(record, relPath, version) {
  if (!imageTypeOf(relPath)) return null;
  const { baseRoot, updatedRoot } = runRoots(record);
  const root = version === 'original' ? baseRoot : version === 'updated' ? updatedRoot : null;
  if (!root) return null;
  const full = resolve(root, ...String(relPath).split('/'));
  const inside = relative(resolve(root), full);
  if (!inside || inside.startsWith('..') || isAbsolute(inside)) return null;
  let realRoot, realFull;
  try {
    [realRoot, realFull] = await Promise.all([realpath(root), realpath(full)]);
  } catch {
    return null;
  }
  const realInside = relative(realRoot, realFull);
  if (!realInside || realInside.startsWith('..') || isAbsolute(realInside)) return null;
  try { const st = await stat(realFull); return st.isFile() && st.size <= MAX_IMAGE_BYTES ? realFull : null; } catch { return null; }
}

/**
 * Files that are the program's own housekeeping, not the person's work: a browser profile, a cache folder, a tool's hidden folder. They are
 * still listed when they changed (never hidden from the person), but last, and without their contents, so the comparison opens on the work
 * that was asked for and not on a cache file.
 */
const NOISE_DIR = /^(?:\.[^.]|__pycache__$|node_modules$|cache$|gpucache$|code cache$|crashpad$|shadercache$)/i;
export const isNoisePath = path => String(path).split('/').slice(0, -1).some(seg => NOISE_DIR.test(seg));
const NOISE_LISTED = 5;

/** Order in the Compare view: the page or document that was made first, other readable work next, pictures, then everything else, then housekeeping. */
function rankOf(entry) {
  if (entry.noise) return 4;
  const ext = String(entry.path).split('.').pop().toLowerCase();
  if (entry.unreadable) return 3;
  if (ext === 'html' || ext === 'htm') return 0;
  if (entry.image) return 2;
  return 1;
}

export async function diffRun(record) {
  // A kept checkpoint is the revision; when nothing was kept (the checks could not decide) the person looks at the last attempt.
  const { baseRoot, updatedRoot, useAttempt, last } = runRoots(record);
  if (!baseRoot || !updatedRoot) return { files: [], applyAttempt: null, more: 0 };
  const [baseFiles, updatedFiles] = await Promise.all([walkFiles(baseRoot), walkFiles(updatedRoot)]);
  const paths = [...new Set([...baseFiles, ...updatedFiles])].sort();
  const entries = await mapWithConcurrency(paths, IO_CONCURRENCY, async (path) => {
    const noise = isNoisePath(path);
    const A = join(baseRoot, path), B = join(updatedRoot, path);
    // Housekeeping is compared as bytes only (never read as text): a browser profile can hold thousands of files.
    if (noise) {
      const [inA, inB] = await Promise.all([pathExists(A), pathExists(B)]);
      let differs = !inA || !inB;
      if (!differs) differs = !(await sameBytes(A, B));
      return differs ? { path, status: !inA ? 'added' : !inB ? 'removed' : 'changed', unreadable: true, noise: true } : null;
    }
    if (imageTypeOf(path)) {
      // A picture is compared as bytes and shown from the file itself, never read as text.
      const [inA, inB] = await Promise.all([pathExists(A), pathExists(B)]);
      const status = !inA ? 'added' : !inB ? 'removed' : null;
      if (!status && await sameBytes(A, B)) return null;
      return { path, status: status ?? 'changed', image: true };
    }
    const [a, b] = await Promise.all([readText(A), readText(B)]);
    const status = a.missing ? 'added' : b.missing ? 'removed' : null;
    const same = !status && a.text !== undefined && a.text === b.text;
    if (same) return null;
    // A file too big to read as text is the same file when its bytes are the same: it must not show up as a change.
    if (!status && (a.big || b.big) && await sameBytes(A, B)) return null;
    if (!status && !a.text && !b.text && !a.big && !b.big) {
      // Both binary: compare bytes via stat size pre-check + chunked read.
      if (await sameBytes(A, B)) return null;
    }
    const entry = { path, status: status ?? 'changed' };
    const textual = (a.text !== undefined || a.missing) && (b.text !== undefined || b.missing);
    if (textual) entry._text = { original: a.text ?? '', updated: b.text ?? '' };
    else entry.unreadable = true;
    return entry;
  });
  const found = entries.filter(Boolean);
  // Only housekeeping changed (a cache, a browser profile): the assistant changed nothing the person asked about.
  if (found.length && found.every(e => e.noise)) return { files: [], applyAttempt: useAttempt ? (last?.index ?? null) : null, more: 0, housekeeping: found.length };
  found.sort((x, y) => rankOf(x) - rankOf(y) || (x.path < y.path ? -1 : x.path > y.path ? 1 : 0));
  const files = [];
  let withText = 0, more = 0, noiseListed = 0;
  for (const entry of found) {
    if (entry.noise && noiseListed >= NOISE_LISTED) { more += 1; continue; }
    if (files.length >= MAX_LISTED) { more += 1; continue; }
    if (entry.noise) noiseListed += 1;
    const { _text, ...rest } = entry;
    if (_text) { if (withText < MAX_WITH_TEXT) { rest.original = _text.original; rest.updated = _text.updated; withText += 1; } else rest.unreadable = true; }
    files.push(rest);
  }
  return { files, applyAttempt: useAttempt ? (last?.index ?? null) : null, more };
}

/**
 * Run one `strata timeskip …` command and collect its result.
 *
 * The command is given a bounded time. A Time-skip run can legitimately take many minutes (each
 * attempt is an agent turn), so the default bound is generous, and exceeding it is reported as a
 * timeout rather than as success.
 */
export function createTimeSkip({ repoRoot, python, pythonArgs = [], timeoutMs = 30 * 60 * 1000, env = process.env } = {}) {
  const cli = join(repoRoot, 'strata.py');

  /** Runs this host started and is still driving. A run that is not terminal and not in here died with its host. */
  const live = new Map();
  /** id -> promise that settles when the job's process has ended. */
  const endedOf = new Map();
  /** Runs the person stopped: their folders are deleted, so the answer to "what became of it" is kept here (until the host restarts). */
  const stopped = new Set();
  const withLive = summary => (summary && !TERMINAL.has(summary.phase) && !live.has(summary.id) ? { ...summary, phase: 'interrupted' } : summary);

  function runCli(args, { signal } = {}) {
    return new Promise((resolve) => {
      const root = stateDir(env);
      const child = spawn(python, [...pythonArgs, cli, ...args, '--output', 'json'], {
        cwd: repoRoot,
        windowsHide: true,
        env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', STRATA_TIMESKIP_DIR: root },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      let stdout = '';
      let stderr = '';
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        try {
          child.kill('SIGTERM');
        } catch {
          /* already gone */
        }
      }, timeoutMs);
      const onAbort = () => {
        try {
          child.kill('SIGTERM');
        } catch {
          /* already gone */
        }
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      child.stdout.on('data', (b) => {
        stdout += b.toString();
      });
      child.stderr.on('data', (b) => {
        stderr += b.toString();
      });
      child.on('error', (e) => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        resolve({ ok: false, code: null, error: `could not start the Time-skip command: ${e.message}` });
      });
      child.on('close', (code) => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        if (timedOut) {
          resolve({ ok: false, code, error: `the Time-skip command did not finish within ${Math.round(timeoutMs / 1000)}s` });
          return;
        }
        // The CLI's machine envelope is one JSON object on stdout; anything else is a defect worth
        // surfacing rather than guessing at.
        let parsed = null;
        try {
          parsed = JSON.parse(stdout.trim().split('\n').filter(Boolean).pop() ?? '');
        } catch {
          parsed = null;
        }
        if (!parsed) {
          resolve({ ok: false, code, error: stderr.trim() || stdout.trim() || `the command exited ${code} with no JSON` });
          return;
        }
        resolve({ ok: Boolean(parsed.ok), code, envelope: parsed, stderr: stderr.trim() });
      });
    });
  }

  return {
    stateDir: () => stateDir(env),

    /** Every recorded run, newest first. */
    list: async () => (await listRuns(stateDir(env))).map(withLive),

    /** One run's durable record, or null. */
    status: async (id) => {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return null;
      if (stopped.has(id)) return { id, phase: 'cancelled', workspace: null, prompt: null, startedAt: null, finishedAt: null, attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null };
      const run = await readRun(stateDir(env), id);
      return run ? withLive(summarise(run)) : null;
    },

    /** The changed files of a run (saved original against the revision), for the Compare view. */
    files: async (id) => {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return null;
      const run = await readRun(stateDir(env), id);
      return run ? await diffRun(run) : null;
    },

    /** One picture of a run (original or updated), for the Compare view: { path, type } or null. */
    image: async (id, relPath, version) => {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return null;
      const run = await readRun(stateDir(env), id);
      const full = run ? await runImagePath(run, relPath, version) : null;
      return full ? { path: full, type: imageTypeOf(relPath) } : null;
    },

    /** Settles when the job's process has ended (immediately for a run this host is not driving). */
    whenEnded: id => endedOf.get(id) ?? Promise.resolve(),

    /**
     * Stop a run and clean up after it: the job and everything it started are ended (the whole process tree), and the run's folder, which
     * holds the copies of the person's files, is deleted. The person's own files were never touched by the run. Afterwards the run reads as
     * cancelled. Returns false for an id that is not a run.
     */
    async stop(id) {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) return false;
      const folder = join(stateDir(env), id);
      if (!live.has(id) && !(await pathExists(folder)) && !stopped.has(id)) return false;
      stopped.add(id);
      const child = live.get(id);
      if (child) killTree(child);
      await Promise.race([endedOf.get(id) ?? Promise.resolve(), new Promise(r => setTimeout(r, 8000))]);
      for (let i = 0; i < 6 && (await pathExists(folder)); i++) {
        try { await rm(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { await new Promise(r => setTimeout(r, 400)); }
      }
      return true;
    },


    /**
     * Start a run. Returns as soon as the job has been *accepted*; the caller follows the run id.
     *
     * Note the deliberate absence of a `reviseCommand` argument: a revision is performed by the
     * Harness through `integrations/harness/revise_once.py`, and letting an HTTP caller supply an
     * arbitrary shell command would hand a remote caller command execution. The path is configured,
     * not requested.
     */
    async start({ workspace, prompt, attempts = 2, reviseCommand = null, trustChecksDigest = null, signal } = {}) {
      if (!workspace || typeof workspace !== 'string') {
        return { ok: false, code: 2, error: 'workspace is required' };
      }
      if (!prompt || typeof prompt !== 'string') {
        return { ok: false, code: 2, error: 'prompt is required' };
      }
      if (trustChecksDigest !== null && trustChecksDigest !== undefined) {
        if (typeof trustChecksDigest !== 'string' || !/^[0-9a-f]{64}$/i.test(trustChecksDigest.trim())) {
          return { ok: false, code: 2, error: 'trustChecksDigest must be a 64-character SHA-256 hex digest' };
        }
      }
      const args = ['timeskip', 'run', '--workspace', workspace, '--prompt', prompt,
        '--attempts', String(Math.max(0, Math.min(10, Number(attempts) || 0)))];
      if (reviseCommand) args.push('--revise-command', reviseCommand);
      if (trustChecksDigest) args.push('--trust-checks-digest', trustChecksDigest.trim().toLowerCase());
      const result = await runCli(args, { signal });
      if (!result.ok) return { ok: false, code: result.code ?? 6, error: result.error ?? result.stderr };
      const run = result.envelope?.run;
      return run ? { ok: true, run: summarise(run) } : { ok: false, code: 6, error: 'the job reported success but wrote no run record' };
    },

    /**
     * Start a run and return as soon as its record exists; the job goes on without the caller waiting.
     * The caller follows the run id with `status`. A command that ends before any record appears is an error, in the command's words.
     */
    async startDetached({ workspace, prompt, attempts = 1, reviseCommand = null, trustChecksDigest = null, extraEnv = {} } = {}) {
      if (!workspace || typeof workspace !== 'string') return { ok: false, code: 2, error: 'workspace is required' };
      if (!prompt || typeof prompt !== 'string') return { ok: false, code: 2, error: 'prompt is required' };
      if (trustChecksDigest !== null && trustChecksDigest !== undefined) {
        if (typeof trustChecksDigest !== 'string' || !/^[0-9a-f]{64}$/i.test(trustChecksDigest.trim())) {
          return { ok: false, code: 2, error: 'trustChecksDigest must be a 64-character SHA-256 hex digest' };
        }
      }
      const root = stateDir(env);
      const before = new Set(await readdir(root).catch(() => []));
      const args = ['timeskip', 'run', '--workspace', workspace, '--prompt', prompt,
        '--attempts', String(Math.max(0, Math.min(10, Number(attempts) || 0))), '--output', 'json'];
      if (reviseCommand) args.push('--revise-command', reviseCommand);
      if (trustChecksDigest) args.push('--trust-checks-digest', trustChecksDigest.trim().toLowerCase());
      const child = spawn(python, [...pythonArgs, cli, ...args], {
        cwd: repoRoot, windowsHide: true, detached: ownGroup(), env: { ...env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', ...extraEnv, STRATA_TIMESKIP_DIR: root }, stdio: ['ignore', 'pipe', 'pipe'],
      });
      let out = '', err = '', closed = null;
      child.stdout.on('data', b => { out += b.toString(); });
      child.stderr.on('data', b => { err += b.toString(); });
      const ended = new Promise(resolve => {
        child.on('error', e => { closed = { code: null, error: `could not start the Time-skip command: ${e.message}` }; resolve(); });
        child.on('close', code => { closed = { code }; resolve(); });
      });
      const deadline = Date.now() + 20_000;
      let id = null;
      while (!id && Date.now() < deadline) {
        const names = await readdir(root).catch(() => []);
        for (const name of names) {
          if (before.has(name)) continue;
          const run = await readRun(root, name);
          if (run && run.prompt === prompt) { id = name; break; }
        }
        if (id || closed) break;
        await new Promise(r => setTimeout(r, 100));
      }
      if (!id) {
        if (!closed) { try { child.kill('SIGTERM'); } catch { /* gone */ } return { ok: false, code: 6, error: 'the Time-skip job did not start in time' }; }
        let message = closed.error ?? '';
        try { const parsed = JSON.parse(out.trim().split('\n').filter(Boolean).pop() ?? ''); message = message || parsed?.error?.message || parsed?.error || ''; } catch { /* not JSON */ }
        return { ok: false, code: closed.code ?? 6, error: String(message || err.trim() || out.trim() || 'the Time-skip command ended without a run').slice(0, 600) };
      }
      live.set(id, child);
      endedOf.set(id, ended);
      // Both maps are keyed by the run id and nothing waits on them once the job has ended: `stop` took the promise
      // before it settled (afterwards `?? Promise.resolve()` answers at once), so the ended run leaves both. The
      // run's own record on disk is what stays, and `list` reads that.
      void ended.then(() => { live.delete(id); endedOf.delete(id); });
      return { ok: true, run: withLive(summarise(await readRun(root, id))) };
    },

    /** Apply the retained result, or preview it. Refuses when the destination changed. */
    async apply({ id, workspace = null, dryRun = false, restore = false, attempt = null, signal } = {}) {
      if (!/^[0-9a-f]{8,64}$/.test(String(id ?? ''))) {
        return { ok: false, code: 2, error: 'a run id is required' };
      }
      const args = ['timeskip', 'apply', id];
      if (workspace) args.push('--workspace', workspace);
      if (dryRun) args.push('--dry-run');
      if (restore) args.push('--restore');
      if (attempt !== null && attempt !== undefined) args.push('--attempt', String(Math.max(1, Math.floor(Number(attempt)) || 1)));
      const result = await runCli(args, { signal });
      if (!result.ok) {
        // Exit 6 is the documented "refused / uncertain" code, which is how a concurrent user edit
        // arrives here. It is a normal outcome, not an internal error.
        return { ok: false, code: result.code ?? 6, conflict: result.code === 6,
                 error: result.error ?? result.stderr };
      }
      return { ok: true, apply: result.envelope?.apply ?? result.envelope?.restore ?? null };
    },
  };
}
