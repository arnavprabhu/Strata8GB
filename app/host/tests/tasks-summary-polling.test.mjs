/**
 * Regression tests and payload benchmark for:
 * - task summary projection (`listSummary` & `GET /api/tasks?view=summary`)
 * - on-demand task detail retrieval (`GET /api/tasks/:id`)
 * - shared single-timer polling when Sidebar (`useBoardNeed`) and TasksScreen (`useBoard`) mount together
 * - on-demand detail loading in Result dialog, TaskDetail, and continueTaskInNewChat
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createTaskService } from '../server/tasks.mjs';
import { findBrowser } from '../server/agent/browser-probe.mjs';

const root = resolve(import.meta.dirname, '..');
const HOST = fileURLToPath(new URL('../server/index.mjs', import.meta.url));
const REPO = fileURLToPath(new URL('../../..', import.meta.url));

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function listenFree() {
  const net = await import('node:net');
  const srv = net.createServer();
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const { port } = srv.address();
  await new Promise((r) => srv.close(r));
  return port;
}

async function startHostWithState(state) {
  const home = await mkdtemp(join(tmpdir(), 'strata-tasks-summary-'));
  await mkdir(join(home, 'data'), { recursive: true });
  await writeFile(join(home, 'data', 'state.json'), JSON.stringify(state, null, 2), 'utf8');
  const port = await listenFree();
  const child = spawn(process.execPath, [HOST, '--dist', join(REPO, 'app/host/dist')], {
    cwd: join(REPO, 'app/host'),
    env: {
      ...process.env,
      STRATA_HOME: home,
      STRATA_TIMESKIP_DIR: join(home, 'time-skip'),
      STRATA_PORT: String(port),
      STRATA_REAL_ENGINE: '0',
    },
    stdio: 'ignore',
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try {
      const res = await fetch(`${base}/api/health`);
      if (res.ok) return { child, base, home };
    } catch { /* host still starting */ }
    await wait(100);
  }
  child.kill('SIGTERM');
  await rm(home, { recursive: true, force: true });
  throw new Error('Host did not start in time');
}

function stubFor(file, overrides) {
  const source = readFileSync(resolve(root, 'src/lib', file), 'utf8');
  const names = new Set(
    [...source.matchAll(/export\s+(?:async\s+)?(?:function\*?|const|let|var|class)\s+([A-Za-z_$][\w$]*)/g)].map(m => m[1]),
  );
  for (const m of source.matchAll(/export\s*\{([^}]*)\}/g)) {
    for (const part of m[1].split(',')) names.add(part.split(/\s+as\s+/).pop().trim());
  }
  names.delete('');
  const lines = [...names].filter(n => !(n in overrides)).map(n => `export const ${n} = (...a) => Promise.resolve({});`);
  for (const [n, v] of Object.entries(overrides)) lines.push(`export const ${n} = ${v};`);
  return lines.join('\n');
}

test('listSummary excludes archived tasks, omits output/files, sets hasOutput, and backfills legacy lastLine', () => {
  const stored = [
    {
      id: 'done-1',
      title: 'Morning brief',
      prompt: 'Summarize unread notes.',
      frequency: 'daily',
      at: '09:00',
      weekday: 1,
      timeZone: 'UTC',
      enabled: true,
      archived: false,
      status: 'done',
      output: '# Summary\n\nAll 4 folders checked. No issues found.\n\n---\n\n**What it did**\n\n- Read logs',
      files: [{ name: 'brief.md', path: '/w/brief.md' }],
      lastRunAt: '2026-10-19T09:00:00.000Z',
      finishedAt: '2026-10-19T09:01:00.000Z',
      // Intentionally omit lastLine to simulate a legacy stored record
    },
    {
      id: 'idle-1',
      title: 'Fresh task',
      prompt: 'Check disk usage.',
      frequency: 'daily',
      at: '10:00',
      weekday: 1,
      timeZone: 'UTC',
      enabled: true,
      archived: false,
      status: 'idle',
    },
    {
      id: 'arch-1',
      title: 'Old archived task',
      prompt: 'Should be hidden by default.',
      frequency: 'daily',
      at: '11:00',
      weekday: 1,
      timeZone: 'UTC',
      enabled: false,
      archived: true,
      status: 'done',
      output: 'Archived output.',
      files: [{ name: 'old.txt', path: '/w/old.txt' }],
    },
  ];
  let saved = structuredClone(stored);
  const service = createTaskService({
    read: () => saved,
    write: v => { saved = structuredClone(v); },
    run: async () => ({ text: 'ok' }),
  });

  try {
    const summary = service.listSummary();
    assert.equal(summary.length, 2, 'archived task is excluded by default');
    assert.deepEqual(summary.map(t => t.id), ['done-1', 'idle-1']);

    const done = summary[0];
    assert.equal('output' in done, false, 'output must not leak into summary');
    assert.equal('files' in done, false, 'files must not leak into summary');
    assert.equal(done.hasOutput, true);
    assert.equal(done.prompt, 'Summarize unread notes.');
    assert.equal(done.lastLine, 'Summary All 4 folders checked.');

    const idle = summary[1];
    assert.equal('output' in idle, false);
    assert.equal('files' in idle, false);
    assert.equal(idle.hasOutput, false);
    assert.equal(idle.lastLine, null);

    const withArchived = service.listSummary({ includeArchived: true });
    assert.equal(withArchived.length, 3);
    assert.equal('output' in withArchived[2], false);
    assert.equal(withArchived[2].hasOutput, true);
  } finally {
    service.close();
  }
});

test('HTTP /api/tasks?view=summary shrinks 20x100KB payload by >90%, keeps bare /api/tasks full, and /api/tasks/:id serves detail or 404', async () => {
  const bigOutput = 'Completed workspace check cleanly.\n\n' + 'x'.repeat(100_000 - 36);
  const seededTasks = Array.from({ length: 20 }, (_, i) => ({
    id: `task-${i + 1}`,
    title: `Scheduled report ${i + 1}`,
    prompt: `Review workspace ${i + 1} and summarize changes.`,
    frequency: 'daily',
    at: '09:00',
    weekday: 1,
    timeZone: 'UTC',
    mode: 'plan',
    enabled: true,
    archived: false,
    status: 'done',
    lastRunAt: '2026-10-19T09:00:00.000Z',
    finishedAt: '2026-10-19T09:01:00.000Z',
    lastLine: 'Completed workspace check cleanly.',
    output: bigOutput,
    files: [{ name: `report-${i + 1}.md`, path: `/workspace/report-${i + 1}.md` }],
  }));
  seededTasks.push({
    id: 'task-archived',
    title: 'Archived report',
    prompt: 'Old archived prompt',
    frequency: 'daily',
    at: '08:00',
    weekday: 1,
    timeZone: 'UTC',
    mode: 'plan',
    enabled: false,
    archived: true,
    status: 'done',
    lastRunAt: '2026-10-10T08:00:00.000Z',
    finishedAt: '2026-10-10T08:01:00.000Z',
    output: bigOutput,
    files: [{ name: 'archived.md', path: '/workspace/archived.md' }],
  });

  const { child, base, home } = await startHostWithState({ version: 1, tasks: seededTasks });
  try {
    const fullRes = await fetch(`${base}/api/tasks`);
    assert.equal(fullRes.status, 200);
    const fullText = await fullRes.text();
    const fullJson = JSON.parse(fullText);
    assert.equal(fullJson.tasks.length, 21, 'bare GET /api/tasks stays backward-compatible with all records');
    assert.equal(fullJson.tasks[0].output.length, bigOutput.length);
    assert.equal(fullJson.tasks[0].files.length, 1);

    const summaryRes = await fetch(`${base}/api/tasks?view=summary`);
    assert.equal(summaryRes.status, 200);
    const summaryText = await summaryRes.text();
    const summaryJson = JSON.parse(summaryText);
    assert.equal(summaryJson.tasks.length, 20, 'summary excludes archived task');
    for (const item of summaryJson.tasks) {
      assert.equal('output' in item, false, 'summary must omit output');
      assert.equal('files' in item, false, 'summary must omit files');
      assert.equal(item.hasOutput, true);
      assert.equal(item.lastLine, 'Completed workspace check cleanly.');
      assert.ok(item.prompt.length > 0, 'summary keeps prompt for search/editor');
    }

    const fullBytes = Buffer.byteLength(fullText, 'utf8');
    const summaryBytes = Buffer.byteLength(summaryText, 'utf8');
    const reductionPct = ((fullBytes - summaryBytes) / fullBytes) * 100;
    console.log(`[benchmark] GET /api/tasks: ${fullBytes} bytes -> GET /api/tasks?view=summary: ${summaryBytes} bytes (${reductionPct.toFixed(2)}% reduction)`);
    assert.ok(reductionPct > 90, `Expected >90% reduction, got ${reductionPct.toFixed(2)}%`);

    const detailRes = await fetch(`${base}/api/tasks/task-1`);
    assert.equal(detailRes.status, 200);
    const detail = await detailRes.json();
    assert.equal(detail.id, 'task-1');
    assert.equal(detail.output, bigOutput);
    assert.equal(detail.prompt, 'Review workspace 1 and summarize changes.');
    assert.deepEqual(detail.files, [{ name: 'report-1.md', path: '/workspace/report-1.md' }]);

    const missingRes = await fetch(`${base}/api/tasks/does-not-exist`);
    assert.equal(missingRes.status, 404);
  } finally {
    child.kill('SIGTERM');
    await rm(home, { recursive: true, force: true });
  }
});

test('Sidebar (useBoardNeed) + TasksScreen share one 4s /api/tasks?view=summary timer and load detail on demand', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const mountDir = mkdtempSync(join(tmpdir(), 'strata-tasks-shared-poll-'));
  const bundleOut = join(mountDir, 'shared-mount.js');
  const mountStubs = {
    native: stubFor('native.ts', {
      useNative: '() => false',
      nativeState: '() => null',
    }),
    store: stubFor('store.ts', {
      useStore: 'sel => sel({ sessions: [], activeSession: null, liveChats: 0, library: { mode: "real", loaded: "qwen-iq3", variants: [{ id: "qwen-iq3", family: "Qwen3.8", name: "IQ3_S", state: "loaded" }] } })',
      liveChatIds: '() => []',
      loopChatIds: '() => []',
      continueTaskInNewChat: 'task => { window.__continuedTasks = window.__continuedTasks || []; window.__continuedTasks.push(task); }',
    }),
    router: `
      import { useSyncExternalStore } from 'react';
      const listeners = new Set();
      let current = { screen: 'tasks', param: null, query: new URLSearchParams('view=schedule') };
      export function useLocation() {
        return useSyncExternalStore(fn => { listeners.add(fn); return () => listeners.delete(fn); }, () => current);
      }
      export function navigate(screen, param, query) {
        current = { screen, param: param ?? null, query: new URLSearchParams(query || {}) };
        for (const fn of listeners) fn();
      }
      export function parseLocation() { return current; }
    `,
    client: `
      export const api = {
        async get(url) {
          const res = await fetch(url);
          if (!res.ok) throw new Error('HTTP ' + res.status);
          return res.json();
        },
        post: () => Promise.resolve({}),
        patch: () => Promise.resolve({}),
        del: () => Promise.resolve({}),
      };
    `,
  };
  const mountPlugin = {
    name: 'mount-stubs',
    setup(b) {
      b.onResolve({ filter: /\/lib\/(native|store|client|router)$/ }, args => ({
        path: args.path.split('/').pop(),
        namespace: 'stub',
      }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, args => ({
        contents: mountStubs[args.path],
        loader: 'js',
        resolveDir: root,
      }));
    },
  };

  await build({
    stdin: {
      contents: `
        import React from 'react';
        import { createRoot } from 'react-dom/client';
        import { useBoardNeed } from ${JSON.stringify(resolve(root, 'src/lib/use-board.ts'))};
        import { TasksScreen } from ${JSON.stringify(resolve(root, 'src/screens/Tasks.tsx'))};
        function SidebarNeedProbe() {
          const need = useBoardNeed();
          return React.createElement('aside', { 'data-testid': 'sidebar-need' }, String(need));
        }
        function AppHarness() {
          return React.createElement('div', null, React.createElement(SidebarNeedProbe), React.createElement(TasksScreen));
        }
        createRoot(document.getElementById('root')).render(React.createElement(AppHarness));
      `,
      resolveDir: root,
      sourcefile: 'shared-mount.tsx',
      loader: 'tsx',
    },
    bundle: true,
    format: 'esm',
    platform: 'browser',
    outfile: bundleOut,
    jsx: 'automatic',
    logLevel: 'silent',
    plugins: [mountPlugin],
    loader: { '.svg': 'dataurl', '.png': 'dataurl', '.css': 'empty' },
  });

  const jsCode = readFileSync(bundleOut, 'utf8');
  let revision = 1;
  const requests = [];

  const server = createServer((req, res) => {
    const parsed = new URL(req.url, 'http://127.0.0.1');
    if (parsed.pathname === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(`<!doctype html><html><body><div id="root"></div>
        <script>
          window.__intervals = [];
          const origSetInterval = window.setInterval.bind(window);
          window.setInterval = (fn, ms, ...args) => {
            window.__intervals.push(ms);
            return origSetInterval(fn, ms, ...args);
          };
        </script>
        <script type="module" src="/app.js"></script></body></html>`);
      return;
    }
    if (parsed.pathname === '/app.js') {
      res.writeHead(200, { 'content-type': 'application/javascript; charset=utf-8' });
      res.end(jsCode);
      return;
    }
    requests.push(req.url);
    if (parsed.pathname === '/api/tasks' && parsed.searchParams.get('view') === 'summary') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        tasks: [
          {
            id: 't1',
            title: 'Daily digest',
            prompt: 'Summarize unread notes',
            frequency: 'daily',
            at: '09:00',
            weekday: 1,
            timeZone: 'UTC',
            enabled: true,
            status: 'done',
            hasOutput: true,
            lastLine: revision === 1 ? 'First summary line.' : 'Updated summary line.',
            lastRunAt: revision === 1 ? '2026-10-19T09:00:00.000Z' : '2026-10-19T10:00:00.000Z',
            finishedAt: revision === 1 ? '2026-10-19T09:01:00.000Z' : '2026-10-19T10:01:00.000Z',
            nextRunAt: '2026-10-20T09:00:00.000Z',
          },
        ],
      }));
      return;
    }
    if (parsed.pathname === '/api/tasks/t1') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        id: 't1',
        title: 'Daily digest',
        prompt: 'Summarize unread notes',
        frequency: 'daily',
        at: '09:00',
        weekday: 1,
        timeZone: 'UTC',
        enabled: true,
        status: 'done',
        lastRunAt: revision === 1 ? '2026-10-19T09:00:00.000Z' : '2026-10-19T10:00:00.000Z',
        finishedAt: revision === 1 ? '2026-10-19T09:01:00.000Z' : '2026-10-19T10:01:00.000Z',
        nextRunAt: '2026-10-20T09:00:00.000Z',
        output: revision === 1 ? 'Full result body revision 1.' : 'Full result body revision 2.',
        files: [{ name: 'digest.md', path: '/workspace/digest.md' }],
      }));
      return;
    }
    if (parsed.pathname === '/api/agent/pending') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ chats: [] }));
      return;
    }
    res.writeHead(404, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: 'Not found' }));
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  const { chromium } = await import('playwright-core');
  const browser = await chromium.launch({
    executablePath: probe.path,
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });

  try {
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('.task-row');

    // Verify single 4000ms timer and zero 3000ms timers
    const intervals = await page.evaluate(() => window.__intervals);
    assert.equal(intervals.filter(ms => ms === 3000).length, 0, 'no duplicate 3000ms TasksScreen timer');
    assert.equal(intervals.filter(ms => ms === 4000).length, 1, 'exactly one shared 4000ms board polling timer');

    // Verify only /api/tasks?view=summary was requested (never bare /api/tasks)
    assert.equal(requests.filter(u => u === '/api/tasks').length, 0, 'never polls bare /api/tasks');
    assert.equal(requests.filter(u => u === '/api/tasks?view=summary').length, 1, 'initial shared summary poll ran once');
    assert.equal(requests.filter(u => u === '/api/tasks/t1').length, 0, 'detail is not fetched until opened');

    // "View last result" renders from hasOutput: true, and clicking it fetches /api/tasks/t1 on demand
    await page.getByRole('button', { name: /View last result/ }).click();
    await page.waitForFunction(() => document.body.innerText.includes('Full result body revision 1.'));
    assert.equal(requests.filter(u => u === '/api/tasks/t1').length, 1, 'result dialog fetched /api/tasks/t1 on demand');

    // Close result dialog and open TaskDetail
    await page.keyboard.press('Escape');
    await page.locator('.task-row__title-btn', { hasText: 'Daily digest' }).click();
    await page.waitForSelector('.task-detail');
    await page.waitForFunction(() => document.body.innerText.includes('Full result body revision 1.'));
    const detailCallsBeforeUpdate = requests.filter(u => u === '/api/tasks/t1').length;

    // Trigger a summary update with a newer finishedAt/lastRunAt via strata:tasks event -> TaskDetail refreshes
    revision = 2;
    await page.evaluate(() => window.dispatchEvent(new Event('strata:tasks')));
    await page.waitForFunction(() => document.body.innerText.includes('Full result body revision 2.'));
    assert.equal(
      requests.filter(u => u === '/api/tasks/t1').length,
      detailCallsBeforeUpdate + 1,
      'TaskDetail refetched /api/tasks/t1 when lastRunAt/finishedAt changed',
    );
  } finally {
    await browser.close();
    await new Promise(r => server.close(r));
    rmSync(mountDir, { recursive: true, force: true });
  }
});

test('continueTaskInNewChat fetches GET /api/tasks/:id when output is not loaded and passes full output and files', async () => {
  const fetchCalls = [];
  const sentMessages = [];
  const fullTask = {
    id: 't-handover',
    title: 'Nightly audit',
    prompt: 'Audit repo',
    frequency: 'daily',
    at: '02:00',
    weekday: 1,
    timeZone: 'UTC',
    enabled: true,
    lastRunAt: '2026-10-19T02:00:00.000Z',
    output: 'Found 2 unused dependencies.\n\n---\n\n**What it did**\n\n- Scanned package.json',
    files: [{ name: 'audit.md', path: '/workspace/audit.md' }],
  };

  const storeDir = mkdtempSync(join(tmpdir(), 'strata-store-handover-'));
  const storeOut = join(storeDir, 'store.mjs');
  await build({
    stdin: {
      contents: `export { continueTaskInNewChat, getState } from './src/lib/store';`,
      resolveDir: root,
      loader: 'ts',
    },
    bundle: true,
    outfile: storeOut,
    format: 'esm',
    platform: 'node',
    loader: { '.json': 'json' },
    plugins: [
      {
        name: 'stub-client',
        setup(b) {
          b.onResolve({ filter: /^\.\/client$/ }, () => ({ path: 'client', namespace: 'stub' }));
          b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
            contents: `
              export class ApiError extends Error {}
              export const api = {
                get: (url) => globalThis.__testApiGet(url),
                post: () => Promise.resolve({}),
                patch: () => Promise.resolve({}),
                put: () => Promise.resolve({}),
                del: () => Promise.resolve({}),
              };
              export const onEvent = () => () => {};
              export const streamPost = async (url, body) => { globalThis.__testSent.push({ url, body }); };
            `,
            loader: 'js',
          }));
        },
      },
    ],
  });

  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevStorage = globalThis.localStorage;
  const prevApiGet = globalThis.__testApiGet;
  const prevSent = globalThis.__testSent;
  const memStorage = new Map();
  globalThis.localStorage = {
    getItem: k => (memStorage.has(k) ? memStorage.get(k) : null),
    setItem: (k, v) => { memStorage.set(k, String(v)); },
    removeItem: k => { memStorage.delete(k); },
    clear: () => { memStorage.clear(); },
  };
  globalThis.document = {
    visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty: () => {} } },
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  globalThis.window = {
    location: { hash: '#/tasks' },
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => true,
  };
  globalThis.__testApiGet = async (url) => {
    fetchCalls.push(url);
    if (url === '/api/tasks/t-handover') return fullTask;
    return {};
  };
  globalThis.__testSent = sentMessages;

  try {
    const { continueTaskInNewChat, getState } = await import(storeOut);

    // Summary task without output/files should trigger GET /api/tasks/t-handover
    const summaryTask = {
      id: 't-handover',
      title: 'Nightly audit',
      prompt: 'Audit repo',
      frequency: 'daily',
      at: '02:00',
      weekday: 1,
      timeZone: 'UTC',
      enabled: true,
      lastRunAt: '2026-10-19T02:00:00.000Z',
      hasOutput: true,
      lastLine: 'Found 2 unused dependencies.',
    };
    await continueTaskInNewChat(summaryTask);
    assert.deepEqual(fetchCalls, ['/api/tasks/t-handover'], 'fetched full task detail before handover');
    const createdSession = getState().sessions[0];
    const firstUserMsg = createdSession?.messages.find(m => m.role === 'user');
    assert.ok(firstUserMsg, 'new chat received handover user message');
    assert.ok(firstUserMsg.content.includes('Found 2 unused dependencies.'), 'handover includes full task output');
    assert.ok(firstUserMsg.content.includes('/workspace/audit.md'), 'handover includes task files');

    // Already-loaded task should NOT refetch /api/tasks/:id
    fetchCalls.length = 0;
    await continueTaskInNewChat(fullTask);
    assert.deepEqual(fetchCalls, [], 'skipped detail fetch when output was already loaded');
    await wait(25);
  } finally {
    globalThis.window = prevWindow;
    globalThis.document = prevDocument;
    globalThis.localStorage = prevStorage;
    globalThis.__testApiGet = prevApiGet;
    globalThis.__testSent = prevSent;
    rmSync(storeDir, { recursive: true, force: true });
  }
});
