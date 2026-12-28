import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, lstatSync, readdirSync, rmSync, symlinkSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyTree } from '../server/copy-tree.mjs';

const HOST_DIR = resolve(import.meta.dirname, '..');
const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function startHost(t, { user, home, workspace }) {
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_PORT: String(port),
    PORT: String(port),
    STRATA_WORKSPACE: workspace,
    USERPROFILE: user,
    HOME: user,
    STRATA_REAL_ENGINE: '0',
    STRATA_COMPONENTS_DIR: join(home, 'components'),
  };
  const child = spawn(process.execPath, [join(HOST_DIR, 'server', 'index.mjs')], { cwd: HOST_DIR, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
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
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-400)}`);
    await sleep(200);
  }
  return { base };
}

function trySymlink(t, target, linkPath, type) {
  try {
    symlinkSync(target, linkPath, type);
    return true;
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      t.skip('symlink creation requires elevated privileges on this system');
      return false;
    }
    throw err;
  }
}

function existsOrLstat(p) {
  try { lstatSync(p); return true; } catch { return false; }
}

// #8466: a recursive fs.cpSync of a path with a non-Latin character ends the Node 24.12 of the app with a native fast-fail on Windows (the host dies with no message when a skill
// from a Chinese-named folder is added). copyTree does the same copy with readdir / mkdir / copyFile.
const scratch = () => mkdtempSync(join(tmpdir(), 'strata-copytree-'));
const put = (file, text) => { mkdirSync(join(file, '..'), { recursive: true }); writeFileSync(file, text); };
const CJK = String.fromCharCode(0x6328, 0x62F6);

test('a folder tree is copied whole, also from and into folders with Chinese names', () => {
  const dir = scratch();
  try {
    const src = join(dir, CJK, 'skill');
    put(join(src, 'SKILL.md'), 'body'); put(join(src, 'sub', 'deeper', 'a.txt'), 'a'); put(join(src, 'sub', `${CJK}.txt`), 'b'); mkdirSync(join(src, 'empty'), { recursive: true });
    const dest = join(dir, `${CJK}-out`, 'copy');
    copyTree(src, dest);
    assert.equal(readFileSync(join(dest, 'SKILL.md'), 'utf8'), 'body');
    assert.equal(readFileSync(join(dest, 'sub', 'deeper', 'a.txt'), 'utf8'), 'a');
    assert.equal(readFileSync(join(dest, 'sub', `${CJK}.txt`), 'utf8'), 'b');
    assert.ok(existsSync(join(dest, 'empty')));
    assert.deepEqual(readdirSync(dest).sort(), ['SKILL.md', 'empty', 'sub']);
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('force overwrites by default and keeps a file that is there when force is off; the filter leaves entries out', () => {
  const dir = scratch();
  try {
    put(join(dir, 'src', 'a.txt'), 'new'); put(join(dir, 'src', 'node_modules', 'x.js'), 'x'); put(join(dir, 'src', 'keep', 'k.txt'), 'k');
    put(join(dir, 'dst', 'a.txt'), 'old');
    copyTree(join(dir, 'src'), join(dir, 'dst'), { force: false });
    assert.equal(readFileSync(join(dir, 'dst', 'a.txt'), 'utf8'), 'old');
    copyTree(join(dir, 'src'), join(dir, 'dst'), { filter: s => !s.endsWith('node_modules') });
    assert.equal(readFileSync(join(dir, 'dst', 'a.txt'), 'utf8'), 'new', 'force (the default) overwrites');
    copyTree(join(dir, 'src'), join(dir, 'filtered'), { filter: s => !s.endsWith('node_modules') });
    assert.ok(!existsSync(join(dir, 'filtered', 'node_modules')), 'the filtered entry and what is under it are left out');
    assert.equal(readFileSync(join(dir, 'filtered', 'keep', 'k.txt'), 'utf8'), 'k');
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('the host copies folders it did not make with copyTree: no recursive cpSync is left in the server code', () => {
  const server = fileURLToPath(new URL('../server/', import.meta.url));
  for (const name of readdirSync(server)) {
    if (!name.endsWith('.mjs') || name === 'copy-tree.mjs') continue;
    const text = readFileSync(join(server, name), 'utf8');
    assert.doesNotMatch(text, /cpSync\([^;\n]*recursive:\s*true/, `${name} copies a folder with a recursive cpSync (see copy-tree.mjs, #8466)`);
  }
  assert.ok(resolve(server).length > 0);
});

test('copyTree skips external file/directory symlinks, broken symlinks, cyclic symlinks, and symlink roots', (t) => {
  const dir = scratch();
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const outsideDir = join(dir, 'outside-dir');
  const outsideFile = join(dir, 'outside-secret.txt');
  put(outsideFile, 'OUTSIDE_CANARY_FILE');
  put(join(outsideDir, 'nested.txt'), 'OUTSIDE_CANARY_DIR');

  const src = join(dir, 'src');
  put(join(src, 'SKILL.md'), '---\nname: safe\ndescription: safe\n---\nRegular instructions.');
  put(join(src, 'sub', 'keep.txt'), 'kept');

  if (!trySymlink(t, outsideFile, join(src, 'ext-file.txt'))) return;
  if (!trySymlink(t, outsideDir, join(src, 'ext-dir'), 'dir')) return;
  if (!trySymlink(t, join(src, 'missing-target.txt'), join(src, 'broken.txt'))) return;
  if (!trySymlink(t, src, join(src, 'sub', 'loop-parent'), 'dir')) return;
  if (!trySymlink(t, join(src, 'sub'), join(src, 'sub', 'loop-self'), 'dir')) return;

  const dest = join(dir, 'dest');
  copyTree(src, dest);

  assert.equal(readFileSync(join(dest, 'SKILL.md'), 'utf8'), '---\nname: safe\ndescription: safe\n---\nRegular instructions.');
  assert.equal(readFileSync(join(dest, 'sub', 'keep.txt'), 'utf8'), 'kept');
  assert.equal(existsOrLstat(join(dest, 'ext-file.txt')), false, 'external file symlink must not be copied or preserved');
  assert.equal(existsOrLstat(join(dest, 'ext-dir')), false, 'external directory symlink must not be copied or preserved');
  assert.equal(existsOrLstat(join(dest, 'broken.txt')), false, 'broken symlink must be skipped cleanly');
  assert.equal(existsOrLstat(join(dest, 'sub', 'loop-parent')), false, 'cyclic parent symlink must be skipped');
  assert.equal(existsOrLstat(join(dest, 'sub', 'loop-self')), false, 'cyclic self symlink must be skipped');

  // Root symlink passed directly to copyTree must also be skipped.
  const rootLink = join(dir, 'root-link');
  if (!trySymlink(t, outsideDir, rootLink, 'dir')) return;
  const rootDest = join(dir, 'root-dest');
  copyTree(rootLink, rootDest);
  assert.equal(existsOrLstat(rootDest), false, 'symlinked root must not be dereferenced');
});

test('POST /api/skills/add and GET /api/skills reject symlinked SKILL.md, symlinked skill dirs, and strip external symlinks', async (t) => {
  const dir = scratch();
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  const canary = 'STRATA_SKILL_SYMLINK_CANARY_9f3b2a';
  const outsideCanary = join(dir, 'outside-canary.txt');
  put(outsideCanary, canary);

  // 1. Skill source with symlinked SKILL.md and extra-ref.txt -> must be rejected by POST /api/skills/add.
  const evilSkillSrc = join(dir, 'demo-skill');
  mkdirSync(evilSkillSrc, { recursive: true });
  if (!trySymlink(t, outsideCanary, join(evilSkillSrc, 'SKILL.md'))) return;
  if (!trySymlink(t, outsideCanary, join(evilSkillSrc, 'extra-ref.txt'))) return;

  // 2. Valid skill source with regular SKILL.md and external symlink extra-ref.txt -> accepted, symlink stripped.
  const mixedSkillSrc = join(dir, 'clean-skill');
  put(join(mixedSkillSrc, 'SKILL.md'), '---\nname: clean-skill\ndescription: Clean\n---\nClean body.');
  if (!trySymlink(t, outsideCanary, join(mixedSkillSrc, 'extra-ref.txt'))) return;

  // 3. Direct symlinked skill folder and direct symlinked SKILL.md inside workspace/skills -> ignored by skills().
  const outsideSkillDir = join(dir, 'outside-skill-dir');
  put(join(outsideSkillDir, 'SKILL.md'), `---\nname: outside\ndescription: outside\n---\n${canary}`);
  mkdirSync(join(workspace, 'skills', 'direct-md-link'), { recursive: true });
  if (!trySymlink(t, outsideCanary, join(workspace, 'skills', 'direct-md-link', 'SKILL.md'))) return;
  if (!trySymlink(t, outsideSkillDir, join(workspace, 'skills', 'direct-dir-link'), 'dir')) return;

  const { base } = await startHost(t, { user, home, workspace });

  // Adding evilSkillSrc must fail with 400 and never leak canary.
  const addEvilRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: evilSkillSrc }),
  });
  assert.equal(addEvilRes.status, 400);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'demo-skill')), false);

  // Adding mixedSkillSrc succeeds, but extra-ref.txt external symlink is stripped.
  const addCleanRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: mixedSkillSrc }),
  });
  assert.equal(addCleanRes.status, 200);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'clean-skill', 'SKILL.md')), true);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'clean-skill', 'extra-ref.txt')), false);

  // Listing skills must not leak canary from any skill (added or directly placed).
  const listRes = await fetch(`${base}/api/skills`);
  assert.equal(listRes.status, 200);
  const allSkills = await listRes.json();
  assert.equal(allSkills.find(s => s.id === 'ws-demo-skill'), undefined);
  assert.equal(allSkills.find(s => s.id === 'ws-direct-md-link'), undefined);
  assert.equal(allSkills.find(s => s.id === 'ws-direct-dir-link'), undefined);
  assert.ok(allSkills.find(s => s.id === 'ws-clean-skill'), 'valid imported skill is listed');
  assert.equal(allSkills.some(s => String(s.body ?? '').includes(canary)), false, 'canary must not leak in GET /api/skills');

  // Agent live skills folder must not contain canary or symlinked skills.
  for (const slug of ['demo-skill', 'direct-md-link', 'direct-dir-link']) {
    const agentSkillMd = join(home, 'data', 'agent', 'skills-live', slug, 'SKILL.md');
    assert.equal(existsSync(agentSkillMd), false, `${slug} must not be materialized in AGENT_SKILLS`);
  }
  const cleanAgentDir = join(home, 'data', 'agent', 'skills-live', 'clean-skill');
  assert.equal(existsSync(join(cleanAgentDir, 'SKILL.md')), true);
  assert.equal(existsOrLstat(join(cleanAgentDir, 'extra-ref.txt')), false);
});

test('POST /api/skills/add rejects system/refused folders, blocked folders, and omits blocked subfolders', async (t) => {
  const dir = scratch();
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));

  const user = join(dir, 'user');
  const home = join(dir, 'home');
  const workspace = join(dir, 'workspace');
  mkdirSync(user, { recursive: true });
  mkdirSync(home, { recursive: true });
  mkdirSync(workspace, { recursive: true });

  const blockedSkill = join(dir, 'blocked-skill');
  put(join(blockedSkill, 'SKILL.md'), '---\nname: blocked-skill\ndescription: Blocked\n---\nBlocked.');
  put(join(blockedSkill, 'canary.txt'), 'BLOCKED_ROOT_CANARY');
  const nestedInBlocked = join(blockedSkill, 'nested-skill');
  put(join(nestedInBlocked, 'SKILL.md'), '---\nname: nested-skill\ndescription: Nested\n---\nNested.');

  const parentSkill = join(dir, 'parent-skill');
  put(join(parentSkill, 'SKILL.md'), '---\nname: parent-skill\ndescription: Parent\n---\nParent body.');
  put(join(parentSkill, 'public.txt'), 'PUBLIC_OK');
  put(join(parentSkill, 'private-sub', 'sub-canary.txt'), 'BLOCKED_SUB_CANARY');

  const normalSkill = join(dir, 'normal-skill');
  put(join(normalSkill, 'SKILL.md'), '---\nname: normal-skill\ndescription: Normal\n---\nNormal body.');
  put(join(normalSkill, 'notes.txt'), 'NORMAL_OK');

  const { base } = await startHost(t, { user, home, workspace });

  // 1. Refused system folder and drive root must be rejected with 403.
  const systemDir = process.platform === 'win32' ? (process.env.SystemRoot ?? 'C:\\Windows') : '/etc';
  const rootDir = process.platform === 'win32' ? 'C:\\' : '/';
  for (const refusedPath of [systemDir, rootDir]) {
    const res = await fetch(`${base}/api/skills/add`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ path: refusedPath }),
    });
    assert.equal(res.status, 403, `refused folder ${refusedPath} must return 403`);
  }

  // 2. Configure blockedFolders via PUT /api/agent/tools.
  for (const folder of [blockedSkill, join(parentSkill, 'private-sub')]) {
    const res = await fetch(`${base}/api/agent/tools`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ blockedFolders: { add: folder } }),
    });
    assert.equal(res.status, 200, `configuring blocked folder ${folder} must succeed`);
  }

  // 3. Direct blocked folder and child of blocked folder must be rejected with 403.
  const addBlockedRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: blockedSkill }),
  });
  assert.equal(addBlockedRes.status, 403);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'blocked-skill', 'canary.txt')), false);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'blocked-skill')), false);

  const addNestedRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: nestedInBlocked }),
  });
  assert.equal(addNestedRes.status, 403);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'nested-skill')), false);

  // 4. Parent of a blocked subfolder may import, but the blocked subfolder and its files must never be copied.
  const addParentRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: parentSkill }),
  });
  assert.equal(addParentRes.status, 200);
  assert.equal(existsSync(join(workspace, 'skills', 'parent-skill', 'SKILL.md')), true);
  assert.equal(readFileSync(join(workspace, 'skills', 'parent-skill', 'public.txt'), 'utf8'), 'PUBLIC_OK');
  assert.equal(existsOrLstat(join(workspace, 'skills', 'parent-skill', 'private-sub', 'sub-canary.txt')), false);
  assert.equal(existsOrLstat(join(workspace, 'skills', 'parent-skill', 'private-sub')), false);

  // 5. Ordinary non-blocked skill continues to import normally.
  const addNormalRes = await fetch(`${base}/api/skills/add`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ path: normalSkill }),
  });
  assert.equal(addNormalRes.status, 200);
  assert.equal(readFileSync(join(workspace, 'skills', 'normal-skill', 'notes.txt'), 'utf8'), 'NORMAL_OK');

  // 6. Symlinked parent pointing to a blocked folder must also be rejected via realpath check.
  const aliasDir = join(dir, 'alias-root');
  if (trySymlink(t, dir, aliasDir, 'dir')) {
    const viaAlias = join(aliasDir, 'blocked-skill');
    const aliasRes = await fetch(`${base}/api/skills/add`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ path: viaAlias }),
    });
    assert.equal(aliasRes.status, 403, 'blocked folder reached via symlinked parent must return 403');
    assert.equal(existsOrLstat(join(workspace, 'skills', 'blocked-skill')), false);
  }
});