import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assertPrivate } from './helpers/assert-private.mjs';

const cwd = fileURLToPath(new URL('..', import.meta.url));

function makeHome(t) {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), 'strata-store-perms-')));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function runStore(home, script, extraEnv = {}) {
  const code = `
    if (process.platform !== 'win32') process.umask(0o022);
    const store = await import('./server/store.mjs');
    ${script}
  `;
  const run = spawnSync(process.execPath, ['--input-type=module', '-e', code], {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), ...extraEnv },
  });
  assert.equal(run.status, 0, run.stderr || run.stdout);
  return run.stdout.trim();
}

test('creating and updating host state enforces owner-only permissions on data/ and state.json', t => {
  const home = makeHome(t);
  runStore(home, `
    store.update({ serving: { ...store.get().serving, apiKey: 'sk-strata-test-canary' } });
  `);

  const dataDir = join(home, 'data');
  const stateFile = join(dataDir, 'state.json');

  if (process.platform !== 'win32') {
    assert.equal(statSync(dataDir).mode & 0o077, 0, 'data/ must have no group/other permission bits');
    assert.equal(statSync(dataDir).mode & 0o777, 0o700, 'data/ must be 0700');
    assert.equal(statSync(stateFile).mode & 0o077, 0, 'state.json must have no group/other permission bits');
  }
  assertPrivate(stateFile);

  const entries = readdirSync(dataDir);
  assert.deepEqual(entries, ['state.json'], 'no temporary files should remain in data/');
  assert.equal(JSON.parse(readFileSync(stateFile, 'utf8')).serving.apiKey, 'sk-strata-test-canary');
});

test('changeModelsDirectory writes state.json atomically with owner-only permissions', t => {
  const home = makeHome(t);
  const altModels = join(home, 'alt-models');
  mkdirSync(altModels, { recursive: true });

  runStore(home, `
    const changed = store.changeModelsDirectory(${JSON.stringify(altModels)});
    if (!changed) throw new Error('expected changeModelsDirectory to return true');
  `);

  const dataDir = join(home, 'data');
  const stateFile = join(dataDir, 'state.json');

  if (process.platform !== 'win32') {
    assert.equal(statSync(dataDir).mode & 0o077, 0);
    assert.equal(statSync(stateFile).mode & 0o077, 0);
  }
  assertPrivate(stateFile);
  assert.deepEqual(readdirSync(dataDir), ['state.json']);
  assert.equal(JSON.parse(readFileSync(stateFile, 'utf8')).modelsDir, altModels);
});

test('pre-existing world-readable data/ (0755) and state.json (0644) are tightened on load', { skip: process.platform === 'win32' }, t => {
  const home = makeHome(t);
  const dataDir = join(home, 'data');
  const stateFile = join(dataDir, 'state.json');
  mkdirSync(dataDir, { recursive: true, mode: 0o755 });
  chmodSync(dataDir, 0o755);
  writeFileSync(stateFile, JSON.stringify({ version: 1, serving: { apiKey: 'sk-strata-existing' } }), { mode: 0o644 });
  chmodSync(stateFile, 0o644);

  assert.equal(statSync(dataDir).mode & 0o777, 0o755);
  assert.equal(statSync(stateFile).mode & 0o777, 0o644);

  const out = runStore(home, `
    console.log(JSON.stringify({ apiKey: store.get().serving.apiKey }));
  `);

  assert.equal(JSON.parse(out.split('\n').pop()).apiKey, 'sk-strata-existing');
  assert.equal(statSync(dataDir).mode & 0o777, 0o700, 'pre-existing data/ must be tightened to 0700 on startup');
  assert.equal(statSync(stateFile).mode & 0o777, 0o600, 'pre-existing state.json must be tightened to 0600 on load');
});
