import { randomUUID } from 'node:crypto';
import { readFileSync, realpathSync, statSync } from 'node:fs';
import { readFile, realpath, stat } from 'node:fs/promises';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { parseArguments } from '../events.mjs';
import { blockedFolderIn } from './strata-gate.mjs';

export const name = 'strata-working-memory';
export const inject = ['jobs'];

const HISTORY_EVENTS = 2048;
const MAX_BRIEF_BYTES = 3000;
const EXTERNAL_CHECK_CONCURRENCY = 8;
const FILE_TOOLS = new Set(['read', 'edit', 'write']);
const WORK_TOOLS = new Set([...FILE_TOOLS, 'bash', 'pwsh', 'job_output', 'job_kill']);

const clip = (text, limit) => typeof text === 'string' ? text.slice(0, limit).replace(/\s+/g, ' ').trim() : '';
const at = time => Number.isFinite(time) && Math.abs(time) <= 8.64e15 ? new Date(time).toISOString() : '';
const human = message => message?.source?.kind === 'user' && typeof message.source.rpcId === 'string';
const firstText = message => Array.isArray(message?.content) ? message.content.find(part => part?.type === 'text')?.text : '';

function pathKey(path) {
  const key = path.replace(/^@/u, '').replaceAll('\\', '/').replace(/^\.\//u, '');
  return process.platform === 'win32' ? key.toLowerCase() : key;
}

/** Match paths already observed in this session. A short name shared by
 * different observed paths does not identify evidence for either file. */
function referencedPaths(paths, texts) {
  const matched = new Set();
  if (!paths.length || !texts?.length) return matched;
  const suffixIndex = new Map();
  const indexSuffix = (suffix, path) => {
    if (!suffix) return;
    suffixIndex.set(suffix, suffixIndex.has(suffix) ? null : path);
  };
  for (const path of paths) {
    if (!path) continue;
    indexSuffix(path, path);
    for (let slash = path.indexOf('/'); slash !== -1; slash = path.indexOf('/', slash + 1)) {
      indexSuffix(path.slice(slash + 1), path);
    }
  }
  for (const text of texts) {
    if (typeof text !== 'string') continue;
    for (const match of text.slice(0, 8000).matchAll(/(["'\x60])([^\r\n]+?)\1|[^\s"'\x60<>(){}[\],;!?]+/gu)) {
      const reference = pathKey(match[2] ?? match[0].replace(/[.:]+$/u, ''));
      if (!reference) continue;
      const hit = suffixIndex.get(reference);
      if (hit) matched.add(hit);
    }
  }
  return matched;
}

/** A small view of the current session's durable events. Never carry raw command lines,
 * file contents, model reasoning, or a tool's stdout into the working brief. */
export function workingBrief(log, jobs = [], currentDirections = [], externalChanges = []) {
  if (!Array.isArray(log)) return '';
  const requests = [];
  const calls = new Map();
  const outcomes = new Map();
  let checklist;
  let ended;
  // A long tool run may fill the tail without a new human instruction or
  // checklist. Look those up in the full log without replaying tool payloads.
  for (let index = log.length - 1; index >= 0; index--) {
    const { type, data = {}, seq, time } = log[index];
    if (type === 'user/message' && requests.length < 2 && human(data)) {
      const text = clip(firstText(data), 360);
      if (text) requests.unshift({ text, at: at(time), seq });
    }
    if (type === 'todo/write' && !checklist) {
      checklist = { items: Array.isArray(data.todos) ? data.todos : [], seq, at: at(time) };
    }
    if (type === 'turn/end' && !ended) ended = { status: clip(data.reason?.kind, 32), at: at(time), seq };
    if (requests.length === 2 && checklist && ended) break;
  }
  const items = checklist?.items ?? [];
  const inProgress = items.filter(item => item?.status === 'in_progress');
  const openTasks = [...inProgress, ...items.filter(item => item?.status === 'pending')].slice(0, 4);
  for (let index = Math.max(0, log.length - HISTORY_EVENTS); index < log.length; index++) {
    const event = log[index];
    const data = event.data ?? {};
    switch (event.type) {
      case 'tool/call': {
        if (!WORK_TOOLS.has(data.name) || typeof data.callId !== 'string') break;
        const args = parseArguments(data.arguments);
        const target = FILE_TOOLS.has(data.name) ? args.file_path ?? args.path : args.job_id ?? args.description;
        calls.set(data.callId, { tool: data.name, target: clip(target, 200), seq: event.seq, at: at(event.time) });
        break;
      }
      case 'tool/result': {
        const callId = data.message?.toolCallId;
        const call = calls.get(callId);
        if (!call) break;
        calls.delete(callId);
        const isError = data.message.isError === true;
        const label = FILE_TOOLS.has(call.tool) ? call.tool + ':' + call.target : callId;
        outcomes.delete(label);
        outcomes.set(label, { ...call, result: isError ? 'error' : 'returned', seq: event.seq, at: at(event.time) });
        break;
      }
    }
  }

  if (outcomes.size === 0 && calls.size === 0 && openTasks.length === 0 && jobs.length === 0 && externalChanges.length === 0) return '';
  const recent = [...outcomes.values()].reverse();
  const fileOutcomes = recent.filter(outcome => FILE_TOOLS.has(outcome.tool) && outcome.target);
  const paths = [...new Set(fileOutcomes.map(outcome => pathKey(outcome.target)))];
  const requested = referencedPaths(paths, currentDirections);
  const focus = requested.size ? requested : referencedPaths(paths, inProgress.map(task => task.content));
  const focusedOutcomes = fileOutcomes.filter(outcome => focus.has(pathKey(outcome.target)));
  const rows = [
    'Strata working state from this chat (historical evidence). Use it if the current request continues this work. Follow the current user request first.',
    'Before changing a previously touched file, use read on its current contents. Use new file text to construct edits. Check whether an unfinished action already took effect before retrying it.',
  ];
  const add = (label, value) => {
    const row = '\n' + label + ' ' + JSON.stringify(value);
    if (Buffer.byteLength(rows.join('\n') + row, 'utf8') <= MAX_BRIEF_BYTES) rows.push(row.slice(1));
  };
  for (const change of externalChanges.slice(0, 4)) add('External file change on disk', change);
  for (const request of requests) add('Prior user request', request);
  for (const item of openTasks) {
    add('Open task', { text: clip(item.content, 160), status: item.status, seq: checklist.seq, at: checklist.at });
  }
  for (const outcome of focusedOutcomes.slice(0, 6)) add('Earlier tool outcome', outcome);
  if (ended?.status) add('Last recorded turn', ended);
  for (const job of jobs.slice(-3)) {
    add('Active job in this session', { id: clip(job.id, 64), label: clip(job.label, 120), status: job.status, at: at(job.startedAt) });
  }
  for (const call of [...calls.values()].slice(-3)) add('Tool call without a recorded result', call);
  if (!focusedOutcomes.length) {
    for (const outcome of recent.slice(0, 6)) add('Earlier tool outcome', outcome);
  }

  return rows.join('\n');
}

const XML_READ_HEADER = /<path>([^<\r\n]+)<\/path>\s*<type>file<\/type>\s*<content>\r?\n/u;

function matchesRequestedPath(observedPath, requested, cwd = null) {
  if (typeof requested !== 'string' || !requested.trim()) return false;
  const trimmed = requested.trim().replace(/^@/u, '');
  const observedKey = pathKey(observedPath);
  if (isAbsolute(trimmed)) {
    return observedKey === pathKey(trimmed) || pathKey(resolve(observedPath)) === pathKey(resolve(trimmed));
  }
  if (typeof cwd === 'string' && cwd.trim()) {
    return pathKey(resolve(observedPath)) === pathKey(resolve(cwd.trim(), trimmed));
  }
  return false;
}

function resolveExistingRealpath(filePath) {
  try { return realpathSync.native(filePath); } catch { /* may be deleted */ }
  const tail = [];
  let cur = filePath;
  for (let i = 0; i < 64; i++) {
    const parent = dirname(cur);
    if (parent === cur) return null;
    tail.unshift(cur.slice(parent.length).replace(/^[\\/]+/u, ''));
    cur = parent;
    try {
      const realParent = realpathSync.native(cur);
      return join(realParent, ...tail);
    } catch { /* walk up */ }
  }
  return null;
}

function isBlockedPath(filePath, blocked, cwd = null) {
  if (!Array.isArray(blocked) || !blocked.length) return false;
  if (blockedFolderIn({ name: 'read', arguments: { file_path: filePath } }, blocked, cwd)) return true;
  const real = resolveExistingRealpath(filePath);
  if (real && real !== filePath && blockedFolderIn({ name: 'read', arguments: { file_path: real } }, blocked, cwd)) return true;
  return false;
}

async function resolveExistingRealpathAsync(filePath) {
  try { return await realpath(filePath); } catch { /* may be deleted */ }
  const tail = [];
  let cur = filePath;
  for (let i = 0; i < 64; i++) {
    const parent = dirname(cur);
    if (parent === cur) return null;
    tail.unshift(cur.slice(parent.length).replace(/^[\\/]+/u, ''));
    cur = parent;
    try {
      const realParent = await realpath(cur);
      return join(realParent, ...tail);
    } catch { /* walk up */ }
  }
  return null;
}

async function isBlockedPathAsync(filePath, blocked, cwd = null) {
  if (!Array.isArray(blocked) || !blocked.length) return false;
  if (blockedFolderIn({ name: 'read', arguments: { file_path: filePath } }, blocked, cwd)) return true;
  const real = await resolveExistingRealpathAsync(filePath);
  if (real && real !== filePath && blockedFolderIn({ name: 'read', arguments: { file_path: real } }, blocked, cwd)) return true;
  return false;
}

function extractObservedRef(data, call, cwd = null) {
  if (typeof data?.meta?.path === 'string' && isAbsolute(data.meta.path)) {
    return { path: data.meta.path, metaLines: Array.isArray(data.meta.lines) ? data.meta.lines : null };
  }
  const content = data?.message?.content;
  if (Array.isArray(content)) {
    for (const part of content) {
      if (part?.type !== 'text' || typeof part.text !== 'string' || !part.text.includes('<path>')) continue;
      const m = XML_READ_HEADER.exec(part.text);
      if (!m || !isAbsolute(m[1]) || !matchesRequestedPath(m[1], call?.requested, cwd)) continue;
      const contentStart = m.index + m[0].length;
      const contentEnd = part.text.indexOf('</content>', contentStart);
      if (contentEnd !== -1) {
        return { path: m[1], xmlText: part.text, contentStart, contentEnd };
      }
    }
  }
  return null;
}

function extractObservedLines(entry) {
  if (entry.metaLines) {
    return entry.metaLines.map(l => (typeof l === 'string' ? l : typeof l?.text === 'string' ? l.text : ''));
  }
  if (typeof entry.xmlText === 'string') {
    const numbered = [];
    for (const rawLine of entry.xmlText.slice(entry.contentStart, entry.contentEnd).split(/\r?\n/)) {
      const lm = /^\d+:\s?(.*)$/.exec(rawLine);
      if (lm) numbered.push(lm[1]);
    }
    return numbered.length ? numbered : null;
  }
  return null;
}

function collectObservedEntries(log, cwd = null) {
  const readCalls = new Map();
  const seen = new Map();
  const start = Math.max(0, log.length - HISTORY_EVENTS);
  for (let index = start; index < log.length; index++) {
    const event = log[index];
    if (event?.type !== 'tool/call') continue;
    const data = event.data ?? {};
    if (data.name === 'read' && typeof data.callId === 'string') {
      const args = parseArguments(data.arguments);
      const requested = typeof args.file_path === 'string' ? args.file_path : typeof args.path === 'string' ? args.path : null;
      readCalls.set(data.callId, { requested });
    }
  }
  for (let index = log.length - 1; index >= start; index--) {
    const event = log[index];
    if (event?.type !== 'tool/result') continue;
    const data = event?.data ?? {};
    if (data.message?.isError === true || !Number.isFinite(event.time)) continue;
    const callId = data.message?.toolCallId;
    const call = typeof callId === 'string' ? readCalls.get(callId) : null;
    if (!call) continue;
    const observed = extractObservedRef(data, call, cwd);
    if (!observed) continue;
    const key = pathKey(observed.path);
    const existing = seen.get(key);
    if (existing) {
      // Preserve first-seen order from the forward window while keeping the latest read.
      seen.delete(key);
      seen.set(key, existing);
    } else {
      seen.set(key, { ...observed, time: event.time });
    }
  }
  return [...seen.values()].reverse();
}

function buildDiffSummary(lines, content) {
  const nowLines = content.split(/\r?\n/);
  const diffs = [];
  const max = Math.max(lines.length, nowLines.length);
  for (let i = 0; i < max && diffs.length < 6; i++) {
    if (lines[i] !== nowLines[i]) {
      diffs.push(`L${i + 1}: ${clip(nowLines[i] ?? '(removed)', 90)}`);
    }
  }
  return diffs.join(' | ');
}

function modifiedChange(entry, st, diff) {
  return {
    path: clip(entry.path, 200),
    status: 'modified',
    mtime: at(st.mtimeMs),
    ...(diff ? { summary: clip(diff, 360) } : {}),
  };
}

/** Detect files read earlier in this session whose mtime moved externally between turns. */
export function detectExternalChanges(log, blocked = [], cwd = null) {
  if (!Array.isArray(log)) return [];
  const entries = collectObservedEntries(log, cwd);
  const changes = [];
  for (const entry of entries) {
    try {
      if (isBlockedPath(entry.path, blocked, cwd)) continue;
      let st;
      try {
        st = statSync(entry.path);
      } catch (err) {
        if (err?.code === 'ENOENT') changes.push({ path: clip(entry.path, 200), status: 'deleted' });
        continue;
      }
      if (!st.isFile() || !(st.mtimeMs > entry.time + 50)) continue;
      let diff = '';
      if (st.size <= 65536) {
        const lines = extractObservedLines(entry);
        if (lines?.length) {
          diff = buildDiffSummary(lines, readFileSync(entry.path, 'utf8'));
        }
      }
      changes.push(modifiedChange(entry, st, diff));
    } catch { /* ignore unreadable paths */ }
  }
  return changes;
}

/** Async version of detectExternalChanges using bounded-concurrency fs/promises I/O. */
export async function detectExternalChangesAsync(log, options = {}, cwdArg = null, optsArg = null) {
  let signal;
  let blocked = [];
  let cwd = null;
  if (Array.isArray(options)) {
    blocked = options;
    if (typeof cwdArg === 'string' || cwdArg === null) {
      cwd = cwdArg;
      signal = optsArg?.signal;
    } else {
      signal = cwdArg?.signal;
      cwd = typeof cwdArg?.cwd === 'string' ? cwdArg.cwd : null;
    }
  } else {
    ({ signal, blocked = [], cwd = null } = options ?? {});
  }
  if (signal?.aborted || !Array.isArray(log)) return [];
  const entries = collectObservedEntries(log, cwd);
  if (!entries.length) return [];

  const results = new Array(entries.length);
  let nextIndex = 0;
  const workerCount = Math.min(EXTERNAL_CHECK_CONCURRENCY, entries.length);

  async function worker() {
    while (!signal?.aborted) {
      const index = nextIndex++;
      if (index >= entries.length) return;
      const entry = entries[index];
      try {
        if (await isBlockedPathAsync(entry.path, blocked, cwd)) continue;
        if (signal?.aborted) return;
        let st;
        try {
          st = await stat(entry.path);
        } catch (err) {
          if (err?.code === 'ENOENT') results[index] = { path: clip(entry.path, 200), status: 'deleted' };
          continue;
        }
        if (signal?.aborted) return;
        if (!st.isFile() || !(st.mtimeMs > entry.time + 50)) continue;
        let diff = '';
        if (st.size <= 65536) {
          const lines = extractObservedLines(entry);
          if (lines?.length) {
            const content = await readFile(entry.path, signal ? { encoding: 'utf8', signal } : 'utf8');
            diff = buildDiffSummary(lines, content);
          }
        }
        if (signal?.aborted) return;
        results[index] = modifiedChange(entry, st, diff);
      } catch { /* ignore unreadable paths or abort */ }
    }
  }

  await Promise.all(Array.from({ length: workerCount }, worker));
  if (signal?.aborted) return [];
  return results.filter(Boolean);
}

export function apply(ctx, config = {}) {
  const blocked = Array.isArray(config?.blocked) ? config.blocked : [];
  ctx.on('agent/pre-step', async ({ agent, step, signal }, next) => {
    const decision = await next();
    // Only attach memory to a turn the user is already starting. A memory note
    // never wakes the agent or starts a new model request at the end of a turn.
    if (decision.kind !== 'enter' || signal.aborted || step !== 1) return decision;
    const directions = decision.messages.filter(human);
    if (!directions.length) return decision;
    const session = agent.session;
    // A fork or helper may inherit another session's log. Recalling it here
    // would promote the parent's work to evidence for the child's task.
    if (session.header?.parentSession || session.header?.origin === 'subagent') return decision;
    const jobs = ctx.jobs.list(session.id).filter(job => job.owner === session.id && ['running', 'stopping'].includes(job.status));
    let cwd = null;
    try { cwd = ctx.workingDirectory?.get?.(session) || session.header?.cwd || null; }
    catch { cwd = session.header?.cwd || null; }
    const external = await detectExternalChangesAsync(session.log, { signal, blocked, cwd });
    if (signal.aborted) return decision;
    const text = workingBrief(session.log, jobs, directions.map(firstText), external);
    if (!text) return decision;
    const note = {
      id: randomUUID(),
      role: 'user',
      source: { kind: name, form: 'recall' },
      content: [{ type: 'text', text }],
    };
    return { ...decision, messages: [note, ...decision.messages] };
  });
}
