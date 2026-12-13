/**
 * Regression tests for canonical symlink confinement across:
 *   1. resolveKnownWorkspacePath (canonical realpathSync containment)
 *   2. executeCognitiveMemoryTool (validating args.workspace_path before memory/search calls)
 *   3. Live host HTTP routes (POST /api/workspace-search, GET/POST /api/memory) with Blocked Folders and symlinks
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { createCognitiveMemoryToolExecutor, resolveKnownWorkspacePath } from '../server/cognitive-memory-tools.mjs';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => {
  const s = createServer();
  s.listen(0, '127.0.0.1', () => {
    const p = s.address().port;
    s.close(() => r(p));
  });
});
const sleep = ms => new Promise(r => setTimeout(r, ms));

function cleanup(dir) {
  try { rmSync(dir, { recursive: true, force: true }); } catch { /* ignore */ }
}

async function startHost(t, { user, home, workspace }) {
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    STRATA_WORKSPACE: workspace,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_AGENT: 'off',
    STRATA_REAL_ENGINE: '0',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    USERPROFILE: user,
    HOME: user,
  };
  delete env.STRATA_PACKAGED;

  const child = spawn(process.execPath, [join(HOST_DIR, 'server', 'index.mjs')], {
    cwd: HOST_DIR,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });
  let log = '';
  child.stdout.on('data', d => { log += d; });
  child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode !== null) return;
    if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
    else child.kill('SIGTERM');
    await new Promise(r => child.once('exit', r));
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`${base}/api/workspaces`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`host exited early: ${log.slice(-400)}`);
    await sleep(150);
  }
  return { base };
}

test('resolveKnownWorkspacePath and executeCognitiveMemoryTool confine workspace_path using canonical paths', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-memtool-scope-'));
  t.after(() => cleanup(dir));

  const workspace = join(dir, 'workspace');
  const subDir = join(workspace, 'packages', 'core');
  const outsideDir = join(dir, 'outside');
  const dataDir = join(dir, 'data');
  mkdirSync(subDir, { recursive: true });
  mkdirSync(outsideDir, { recursive: true });
  mkdirSync(dataDir, { recursive: true });

  writeFileSync(join(subDir, 'app.mjs'), 'export function insideWorkspaceFn() { return "SAFE_INSIDE_1111"; }\n');
  writeFileSync(join(outsideDir, 'secret.mjs'), 'export const INERT_CANARY_OUTSIDE_9182 = "outside-secret";\n');

  const symlinkToOutside = join(workspace, 'link-to-outside');
  const symlinkToInside = join(workspace, 'link-to-core');
  const brokenSymlink = join(workspace, 'broken-link');
  const symlinkedWorkspaceAlias = join(dir, 'workspace-alias');

  try {
    symlinkSync(outsideDir, symlinkToOutside);
    symlinkSync(subDir, symlinkToInside);
    symlinkSync(join(workspace, 'does-not-exist'), brokenSymlink);
    symlinkSync(workspace, symlinkedWorkspaceAlias);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return;
    }
    throw err;
  }

  const resolveKnownWorkspace = (wsId, wsPath, extraRoots = []) => resolveKnownWorkspacePath(wsId, wsPath, {
    defaultWorkspace: workspace,
    workspaces: [{ id: 'primary', path: workspace }],
    extraRoots,
  });

  // Canonical containment checks; the accepted path is handed back in its lexical form (the memory key).
  assert.equal(resolveKnownWorkspace(null, subDir), resolve(subDir));
  assert.equal(resolveKnownWorkspace(null, symlinkToInside), resolve(symlinkToInside));
  assert.equal(resolveKnownWorkspace(null, symlinkedWorkspaceAlias), resolve(symlinkedWorkspaceAlias));
  assert.equal(resolveKnownWorkspace('primary', null), resolve(workspace));
  assert.equal(resolveKnownWorkspace(null, null), resolve(workspace));
  assert.equal(resolveKnownWorkspace(null, outsideDir), null);
  assert.equal(resolveKnownWorkspace(null, symlinkToOutside), null);
  assert.equal(resolveKnownWorkspace(null, brokenSymlink), null);
  assert.equal(resolveKnownWorkspace(null, join(workspace, 'missing-dir')), null);

  const cognitiveMemoryStore = createCognitiveMemoryStore({ dataDir });
  const workspaceIndexManager = createWorkspaceIndexManager({ dataDir });
  const executeCognitiveMemoryTool = createCognitiveMemoryToolExecutor({
    resolveKnownWorkspace,
    cognitiveMemoryStore,
    workspaceIndexManager,
    getBlockedFolders: () => [],
    defaultWorkspace: workspace,
  });

  try {
    // Unregistered outside directory rejected for workspace_search and memory tools
    await assert.rejects(
      () => executeCognitiveMemoryTool('workspace_search', {
        workspace_path: outsideDir,
        query: 'INERT_CANARY_OUTSIDE_9182',
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('workspace_search', {
        workspace_path: symlinkToOutside,
        query: 'INERT_CANARY_OUTSIDE_9182',
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('workspace_search', {
        workspace_path: brokenSymlink,
        query: 'anything',
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('memory_remember', {
        workspace_path: outsideDir,
        title: 'Outside',
        content: 'Should not save outside workspace',
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('memory_list', {
        workspace_path: symlinkToOutside,
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('memory_recall', {
        workspace_path: outsideDir,
        query: 'test',
      }, workspace),
      /not in your workspaces/i,
    );
    await assert.rejects(
      () => executeCognitiveMemoryTool('memory_forget', {
        workspace_path: outsideDir,
        query: 'test',
      }, workspace),
      /not in your workspaces/i,
    );

    // Omitted workspace_path uses validated fallbackWorkspace and succeeds
    const okDefault = await executeCognitiveMemoryTool('workspace_search', {
      query: 'insideWorkspaceFn',
    }, workspace);
    assert.match(okDefault.text, /app\.mjs/);
    assert.ok(!okDefault.text.includes('INERT_CANARY_OUTSIDE_9182'));

    // Valid subdirectory and in-workspace symlink succeed
    const okSub = await executeCognitiveMemoryTool('workspace_search', {
      workspace_path: symlinkToInside,
      query: 'insideWorkspaceFn',
    }, workspace);
    assert.match(okSub.text, /app\.mjs/);

    // A chat folder the person chose outside the registered workspaces is the host's own fallback:
    // the tools keep working there with no workspace_path, and a path inside it is accepted, but a
    // symlink from it to elsewhere is still refused.
    const chatFolder = join(dir, 'chat-folder');
    mkdirSync(join(chatFolder, 'lib'), { recursive: true });
    writeFileSync(join(chatFolder, 'lib', 'chat.mjs'), 'export function chatFolderFn() { return 1; }\n');
    symlinkSync(outsideDir, join(chatFolder, 'link-out'));
    const okChat = await executeCognitiveMemoryTool('workspace_search', { query: 'chatFolderFn' }, chatFolder);
    assert.match(okChat.text, /chat\.mjs/);
    const okChatSub = await executeCognitiveMemoryTool('workspace_search', {
      workspace_path: join(chatFolder, 'lib'),
      query: 'chatFolderFn',
    }, chatFolder);
    assert.match(okChatSub.text, /chat\.mjs/);
    const saved = await executeCognitiveMemoryTool('memory_remember', { title: 'Chat rule', content: 'Use tabs here.' }, chatFolder);
    assert.match(saved.text, /Saved memory/);
    const listed = await executeCognitiveMemoryTool('memory_list', {}, chatFolder);
    assert.match(listed.text, /Chat rule/);
    await assert.rejects(
      () => executeCognitiveMemoryTool('workspace_search', {
        workspace_path: join(chatFolder, 'link-out'),
        query: 'INERT_CANARY_OUTSIDE_9182',
      }, chatFolder),
      /not in your workspaces/i,
    );
  } finally {
    await workspaceIndexManager.close();
  }
});

test('POST /api/workspace-search and /api/memory reject symlinks to Blocked Folders and outside directories', { timeout: 60_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ws-search-http-'));
  t.after(() => cleanup(dir));

  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  const subDir = join(workspace, 'src');
  const blockedOutside = join(dir, 'blocked-folder');
  const blockedInside = join(workspace, 'private');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(subDir, { recursive: true });
  mkdirSync(blockedOutside, { recursive: true });
  mkdirSync(blockedInside, { recursive: true });

  writeFileSync(join(subDir, 'service.mjs'), 'export function allowedServiceToken() { return "ALLOWED_OK_777"; }\n');
  writeFileSync(join(blockedOutside, 'canary.mjs'), 'export const INERT_CANARY_BLOCKED_4721 = "blocked-outside";\n');
  writeFileSync(join(blockedInside, 'inner.mjs'), 'export const INERT_CANARY_INSIDE_4722 = "blocked-inside";\n');

  const linkToOutsideBlocked = join(workspace, 'link-to-blocked');
  const linkToInsideBlocked = join(workspace, 'link-to-private');
  const brokenLink = join(workspace, 'broken-link');

  try {
    symlinkSync(blockedOutside, linkToOutsideBlocked);
    symlinkSync(blockedInside, linkToInsideBlocked);
    symlinkSync(join(workspace, 'nonexistent-target'), brokenLink);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return;
    }
    throw err;
  }

  const { base } = await startHost(t, { user, home, workspace });

  // Configure both outside and inside Blocked Folders via PUT /api/agent/tools
  for (const folder of [blockedOutside, blockedInside]) {
    const putRes = await fetch(`${base}/api/agent/tools`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ blockedFolders: { add: folder } }),
    });
    assert.equal(putRes.status, 200);
  }

  // 1. Symlink inside workspace pointing to outside Blocked Folder -> 403, never 200 with canary
  const outsideBlockedRes = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ workspacePath: linkToOutsideBlocked, query: 'INERT_CANARY_BLOCKED_4721' }),
  });
  assert.equal(outsideBlockedRes.status, 403);
  const outsideBlockedBody = await outsideBlockedRes.text();
  assert.ok(!outsideBlockedBody.includes('INERT_CANARY_BLOCKED_4721'), 'blocked canary must not leak');

  // 2. Symlink inside workspace pointing to inside-workspace Blocked Folder -> 400 (blocked folder), never 200
  const insideBlockedRes = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ workspacePath: linkToInsideBlocked, query: 'INERT_CANARY_INSIDE_4722' }),
  });
  assert.equal(insideBlockedRes.status, 400);
  const insideBlockedBody = await insideBlockedRes.text();
  assert.match(insideBlockedBody, /blocked/i);
  assert.ok(!insideBlockedBody.includes('INERT_CANARY_INSIDE_4722'), 'inside blocked canary must not leak');

  // 3. Broken symlink fails closed with 403
  const brokenRes = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ workspacePath: brokenLink, query: 'allowedServiceToken' }),
  });
  assert.equal(brokenRes.status, 403);

  // 4. GET and POST /api/memory reject symlinks pointing outside workspace
  const memGet = await fetch(`${base}/api/memory?workspacePath=${encodeURIComponent(linkToOutsideBlocked)}`);
  assert.equal(memGet.status, 403);
  const memPost = await fetch(`${base}/api/memory`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ workspacePath: linkToOutsideBlocked, title: 'x', content: 'y' }),
  });
  assert.equal(memPost.status, 403);

  // 5. Valid non-blocked subdirectory search still succeeds
  const validRes = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ workspacePath: subDir, query: 'allowedServiceToken' }),
  });
  assert.equal(validRes.status, 200);
  const validJson = await validRes.json();
  assert.equal(validJson.results[0]?.file, 'service.mjs');
});
