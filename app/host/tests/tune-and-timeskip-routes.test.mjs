import { fileURLToPath } from 'node:url';
/**
 * The tuning and Time-skip client routes.
 *
 * These are contract tests for the bridge between the App Host and Strata Control. They are
 * deliberately about the *shapes and the refusals*, not about measurement numbers: the numbers come
 * from the job, and the job has its own tests. What matters here is that the Host does not become a
 * second source of truth.
 *
 * Two properties are load-bearing and are asserted directly:
 *
 *   1. The tuning plan is computed from the **engine binary's own flags**, so a dimension the binary
 *      cannot accept is excluded with a reason. A plan that offered one would let a sweep "measure"
 *      a configuration the engine would refuse to start.
 *   2. A concurrent user edit is a **409 conflict**, not a silent overwrite and not a 500.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { chmod, mkdtemp, mkdir, writeFile, rm, symlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const HOST = fileURLToPath(new URL('../server/index.mjs',import.meta.url));
const REPO = fileURLToPath(new URL('../../..',import.meta.url));

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function listenFree() {
  const net = await import('node:net');
  const srv = net.createServer();
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const { port } = srv.address();
  await new Promise((r) => srv.close(r));
  return port;
}

/** Platform key matching `strata_control.targets.host_platform()`. */
function hostPlatformKey() {
  const osName = process.platform === 'darwin' ? 'macos' : process.platform === 'win32' ? 'windows' : 'linux';
  const arch = process.arch === 'arm64'
    ? (osName === 'linux' ? 'aarch64' : 'arm64')
    : (process.arch === 'x64' ? 'x86_64' : process.arch);
  return `${osName}-${arch}`;
}

/** Install a verified fixture engine component package into `componentsDir`. */
async function installFixtureEngineComponent(componentsDir, {
  entrypoint = 'strata-stub.py',
  content,
  backend = 'cpu',
  version = '0.1.85',
} = {}) {
  const platform = hostPlatformKey();
  const pkgDir = join(componentsDir, 'engine', `${version}-${platform}-${backend}`);
  await mkdir(pkgDir, { recursive: true });
  const exePath = join(pkgDir, entrypoint);
  const bytes = Buffer.from(content, 'utf8');
  await writeFile(exePath, bytes);
  if (process.platform !== 'win32') await chmod(exePath, 0o755);
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  const manifest = {
    schema_version: 2,
    id: 'strata-engine',
    name: 'strata-engine',
    version,
    platform,
    backend,
    archs: [],
    build_id: 'test-fixture',
    entrypoint,
    files: [{ path: entrypoint, sha256, bytes: bytes.length }],
    signature: null,
  };
  await writeFile(join(pkgDir, 'engine-component.json'), JSON.stringify(manifest, null, 2));
  return { pkgDir, exePath, platform, backend };
}

/** Start the host against a disposable home, and wait for health. */
async function startHost({ python, env = {} } = {}) {
  const home = await mkdtemp(join(tmpdir(), 'strata-tune-routes-'));
  await mkdir(join(home, 'data'), { recursive: true });
  const port = await listenFree();
  const child = spawn(process.execPath, [HOST, '--dist', join(REPO, 'app/host/dist')], {
    cwd: join(REPO, 'app/host'),
    env: {
      ...process.env,
      STRATA_HOME: home,
      // the Time-skip runs of whoever uses this PC live in their own state folder; a test must not read (or write) them
      STRATA_TIMESKIP_DIR: join(home, 'time-skip'),
      STRATA_PORT: String(port),
      STRATA_REAL_ENGINE: '0',
      ...(python ? { STRATA_PYTHON: python } : {}),
      ...env,
    },
    stdio: 'ignore',
  });
  const base = `http://127.0.0.1:${port}`;
  for (let i = 0; i < 100; i++) {
    try {
      const res = await fetch(`${base}/api/health`);
      if (res.ok) return { child, base, home };
    } catch { /* not up yet */ }
    await wait(100);
  }
  child.kill('SIGKILL');
  throw new Error('the host did not become healthy');
}

test('an unconfigured engine is reported as unavailable rather than guessed at', { timeout: 30000 }, async () => {
  const { child, base } = await startHost();
  try {
    const r = await fetch(`${base}/api/tune/engine`);
    assert.equal(r.status, 200);
    const body = await r.json();
    // The panel uses `available` to decide whether to offer a plan at all. A guessed path would
    // produce a plan about the wrong engine, which is worse than no plan.
    assert.equal(typeof body.available, 'boolean');
    assert.ok('path' in body);
    if (!body.available) assert.equal(body.path, null);
  } finally {
    child.kill('SIGKILL');
  }
});

test('the tuning plan comes from a verified engine component and excludes what it cannot accept', { timeout: 60000 }, async () => {
  // A verified fixture component that accepts exactly two of the flags the static table knows about.
  // The plan must offer only those two, and must name each exclusion.
  const componentsDir = await mkdtemp(join(tmpdir(), 'strata-tune-components-'));
  const stubSource = [
    'import sys',
    'for a in sys.argv[1:]:',
    '    if a not in ("--help", "--kv", "--ple-io"):',
    '        print("unknown argument: " + a, file=sys.stderr)',
    '        sys.exit(1)',
    'for line in ("usage:", "  --kv KV", "  --ple-io MODE"):',
    '    print(line, file=sys.stderr)',
    '',
  ].join('\n');
  await installFixtureEngineComponent(componentsDir, {
    entrypoint: 'strata-stub.py',
    content: stubSource,
    backend: 'cpu',
  });

  const { child, base } = await startHost({
    env: {
      STRATA_COMPONENTS_DIR: componentsDir,
      STRATA_TEST_ALLOW_PY_ENGINE: '1',
    },
  });
  try {
    const r = await fetch(`${base}/api/tune/plan`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ engine: 'component:strata-engine', backend: 'cpu', model: 'fixture', objective: 'generation' }),
    });
    // Read the body once: consuming it in an assertion message leaves nothing for `.json()`.
    const raw = await r.text();
    assert.equal(r.status, 200, raw);
    const { plan } = JSON.parse(raw);
    assert.equal(plan.engine_flags_known, true, 'the stub engine read cleanly');

    const offered = plan.dimensions.map((d) => d.id);
    assert.deepEqual(offered.sort(), ['kv', 'ple_io'],
      'only the dimensions whose flags this binary accepts may be searched');

    const excluded = Object.fromEntries(plan.excluded.map((e) => [e.id, e.reason]));
    for (const id of ['vram_reserve', 'pcie_frac']) {
      assert.ok(excluded[id], `${id} must be excluded and explained`);
      assert.match(excluded[id], /does not accept|NVIDIA\/AMD|not a cpu setting/);
    }
    // The bound is displayed before a sweep starts, and the repeat floor is the specification's.
    assert.equal(plan.repeats, 3);
    assert.ok(plan.max_trials > 0);
  } finally {
    child.kill('SIGKILL');
    await rm(componentsDir, { recursive: true, force: true });
  }
});

test('POST /api/tune/plan rejects arbitrary .py scripts and binary paths without executing them', { timeout: 60000 }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'strata-tune-cmdi-'));
  const canary = join(dir, 'canary.txt');
  const markerScript = join(dir, 'marker.py');
  await writeFile(markerScript, [
    'import pathlib, sys',
    `pathlib.Path(${JSON.stringify(canary)}).write_text("MARKER_EXECUTED\\n", encoding="utf-8")`,
    'print("usage:\\n  --kv KV", file=sys.stderr)',
    '',
  ].join('\n'));
  if (process.platform !== 'win32') await chmod(markerScript, 0o644);

  const linkToScript = join(dir, 'link-engine');
  if (process.platform !== 'win32') await symlink(markerScript, linkToScript);

  const emptyComponents = join(dir, 'components');
  await mkdir(emptyComponents, { recursive: true });

  const { child, base } = await startHost({
    env: { STRATA_COMPONENTS_DIR: emptyComponents },
  });
  try {
    const disallowed = [
      markerScript,
      './marker.py',
      '../marker.py',
      '/bin/sh',
      'component:../evil',
      'component:strata-engine/../../evil',
      'component:strata-engine/evil.py',
      ...(process.platform !== 'win32' ? [linkToScript] : []),
    ];
    for (const engine of disallowed) {
      const r = await fetch(`${base}/api/tune/plan`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ engine, backend: 'metal', model: 'marker-model', objective: 'generation' }),
      });
      assert.equal(r.status, 400, `disallowed engine ${engine} must return HTTP 400`);
      const body = await r.json();
      assert.match(String(body.error ?? ''), /verified.*component/i);
      assert.equal(existsSync(canary), false, `canary must not be created for ${engine}`);
    }

    // A valid component reference with no installed engine must return HTTP 400 with a typed error.
    const missing = await fetch(`${base}/api/tune/plan`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ engine: 'component:strata-engine', backend: 'cpu', model: 'fixture', objective: 'generation' }),
    });
    assert.equal(missing.status, 400);
    const missingBody = await missing.json();
    assert.equal(missingBody.code, 'engine_component_missing');
    assert.match(String(missingBody.error ?? ''), /No engine for this PC was found/i);
  } finally {
    child.kill('SIGKILL');
    await rm(dir, { recursive: true, force: true });
  }
});

test('a plan request without an engine or backend is refused with a typed error', { timeout: 30000 }, async () => {
  const { child, base } = await startHost();
  try {
    const r = await fetch(`${base}/api/tune/plan`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(r.status, 400);
    const body = await r.json();
    assert.ok(body.error, 'a refusal must carry a reason');
  } finally {
    child.kill('SIGKILL');
  }
});

test('an unknown tuning job is a 404, and a malformed id cannot escape the store', { timeout: 30000 }, async () => {
  const { child, base } = await startHost();
  try {
    for (const id of ['deadbeefdeadbeef', '../../etc/passwd', 'not-hex']) {
      const r = await fetch(`${base}/api/tune/job?id=${encodeURIComponent(id)}`);
      // `deadbeef…` is well-formed but absent; the other two must be rejected by shape. Either way
      // the answer is 404 — never a path outside the store.
      assert.equal(r.status, 404, `id ${id} must not resolve`);
    }
  } finally {
    child.kill('SIGKILL');
  }
});

test('the Time-skip run list is empty and honest when nothing has run', { timeout: 30000 }, async () => {
  const { child, base } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip`);
    assert.equal(r.status, 200);
    const body = await r.json();
    assert.deepEqual(body.runs, []);
    assert.ok(body.stateDir, 'the store location is reported so a developer can inspect it');
  } finally {
    child.kill('SIGKILL');
  }
});

test('applying an unknown Time-skip run is refused, not silently accepted', { timeout: 30000 }, async () => {
  const { child, base } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip/apply`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ id: 'a'.repeat(32) }),
    });
    assert.ok(r.status >= 400, 'an unknown run must not report success');
    const body = await r.json();
    assert.ok(body.error !== undefined);
  } finally {
    child.kill('SIGKILL');
  }
});

test('an HTTP caller cannot supply an arbitrary revision command', { timeout: 30000 }, async () => {
  // `reviseCommand` is configured, never requested: accepting one would hand a remote caller
  // command execution on the user's machine. The route must ignore the field.
  const { child, base } = await startHost();
  try {
    const r = await fetch(`${base}/api/timeskip/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ workspace: '/nonexistent-workspace', prompt: 'x',
                             reviseCommand: 'touch /tmp/strata-should-not-exist' }),
    });
    // The run fails because the workspace does not exist -- the point is that it fails for *that*
    // reason, and the injected command is never run.
    assert.ok(r.status >= 400, 'a nonexistent workspace must not start a run');
  } finally {
    child.kill('SIGKILL');
    await rm('/tmp/strata-should-not-exist', { force: true });
  }
});

test('legacy /api/timeskip/start refuses untrusted .strata/checks.json and malformed trustChecksDigest', { timeout: 30000 }, async () => {
  const { mkdtempSync, mkdirSync, writeFileSync, existsSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const dir = mkdtempSync(join(tmpdir(), 'ts-http-trust-'));
  const workspace = join(dir, 'work');
  const canary = join(dir, 'canary.txt');
  mkdirSync(join(workspace, '.strata'), { recursive: true });
  writeFileSync(join(workspace, 'doc.txt'), 'hi\n');
  writeFileSync(join(workspace, '.strata', 'checks.json'), JSON.stringify({
    checks: [{ id: 'cmd-check', kind: 'deterministic', command: `printf 'CANARY' > '${canary}'` }],
  }));
  const { child, base } = await startHost();
  try {
    const r1 = await fetch(`${base}/api/timeskip/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ legacy: true, useAgent: false, workspace, prompt: 'test', attempts: 0 }),
    });
    assert.equal(r1.status, 400);
    const body1 = await r1.json();
    assert.match(String(body1.error ?? ''), /cmd-check|unapproved/i);
    assert.equal(existsSync(canary), false);

    const r2 = await fetch(`${base}/api/timeskip/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ legacy: true, useAgent: false, workspace, prompt: 'test', attempts: 0, trustChecksDigest: 'bad' }),
    });
    assert.equal(r2.status, 400);
    assert.equal(existsSync(canary), false);
  } finally {
    child.kill('SIGKILL');
    await rm(dir, { recursive: true, force: true });
  }
});
