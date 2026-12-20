import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createHash, randomBytes } from 'node:crypto';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { blockedForms } from '../server/agent/blocked-folders.mjs';
import { createPinnedProxyServer, createVisualBrowserManager, stageResponseHeaders, validateBrowserTarget, validateBrowserTargetWithDns, readDevToolsPortFile, writeWorkspaceHtmlFile } from '../server/visual-browser.mjs';
import {
  extractLatestHtmlFromHistory,
  shouldUseVisualBrowser,
  executeVisualBrowserTool,
} from '../server/visual-browser-tools.mjs';
import { findBrowser } from '../server/agent/browser-probe.mjs';

test('a browser that hands its start to a new process (pending update) is found through DevToolsActivePort', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-port-'));
  try {
    assert.equal(readDevToolsPortFile(dir), null, 'no file yet');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d', 'utf8');
    assert.equal(readDevToolsPortFile(dir), 'ws://127.0.0.1:60517/devtools/browser/40d82284-de39-4693-98e5-5cd3e4a0622d');
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n', 'utf8');                       // half written: not an address yet
    assert.equal(readDevToolsPortFile(dir), null);
    writeFileSync(join(dir, 'DevToolsActivePort'), '60517\n/somewhere/else', 'utf8');        // only the browser endpoint is taken
    assert.equal(readDevToolsPortFile(dir), null);
    const src = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8');
    assert.match(src, /if \(code === 0\) return;/, 'an exit with code 0 is a hand-over, not a failure');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('a system browser inherits the environment recorded before AppImage hooks', { skip: process.platform !== 'linux' }, async (t) => {
  const browser = findBrowser();
  if (!browser.found) return t.skip('No system browser is installed');

  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-env-'));
  const page = join(dir, 'index.html');
  writeFileSync(page, '<h1>External environment probe</h1>');
  const wrapper = join(dir, 'browser');
  writeFileSync(wrapper, `#!/bin/sh
[ -z "$APPDIR" ] && [ "$STRATA_TEST_BROWSER_ENV" = original ] || exit 127
exec "$STRATA_TEST_BROWSER" "$@"
`, { mode: 0o700 });

  const original = { PATH: process.env.PATH, HOME: process.env.HOME, STRATA_TEST_BROWSER: browser.path, STRATA_TEST_BROWSER_ENV: 'original' };
  const changed = {
    APPDIR: dir,
    STRATA_TEST_BROWSER_ENV: 'appimage',
    STRATA_ORIGINAL_ENV: Buffer.from(Object.entries(original).map(([k, v]) => `${k}=${v}\0`).join('')).toString('base64'),
  };
  const saved = Object.fromEntries(Object.keys(changed).map(key => [key, process.env[key]]));
  Object.assign(process.env, changed);
  const manager = createVisualBrowserManager({ findBrowserImpl: () => ({ ...browser, path: wrapper }) });
  try {
    const result = await manager.open('appimage-env', { url: pathToFileURL(page).href, workspacePath: dir });
    assert.match(result.text, /External environment probe/);
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await manager.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('validateBrowserTarget blocks cloud metadata, internal Strata ports, and outside-workspace file:// URLs', () => {
  const ws = mkdtempSync(join(tmpdir(), 'strata-vb-ws-'));
  const insideHtml = join(ws, 'index.html');
  writeFileSync(insideHtml, '<!doctype html><html><body>ok</body></html>', 'utf8');
  try {
    assert.throws(() => validateBrowserTarget('http://169.254.169.254/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://[::ffff:169.254.169.254]/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://[fd00:ec2::254]/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://[fe80::1]/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://metadata.google.internal./computeMetadata/v1/'), /metadata/);

    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18791/api/chats', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.2:18791/api/health', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://localhost.:18791/api/health', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://sub.localhost:18791/api/health', { hostPort: 18791 }), /internal API/);

    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18500/v1/models', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.2:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://sub.localhost:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://localhost.:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://0.0.0.0:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://[::]:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://[::1]:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://[::ffff:127.0.0.1]:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://[::ffff:127.0.0.2]:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('http://[::ffff:0.0.0.0]:18500/canary', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);

    assert.throws(() => validateBrowserTarget('javascript:alert(1)'), /Unsupported browser protocol/);
    assert.throws(() => validateBrowserTarget('file:///C:/Windows/win.ini', { workspacePath: ws }), /outside|not exist/i);

    const allowedStage = validateBrowserTarget('http://127.0.0.1:18791/api/visual-browser/stage/abcdef1234567890', { hostPort: 18791 });
    assert.match(allowedStage.url, /\/api\/visual-browser\/stage\//);

    const allowedPublic = validateBrowserTarget('https://example.com/docs', { hostPort: 18791, forbiddenPorts: [18500] });
    assert.equal(allowedPublic.url, 'https://example.com/docs');

    const allowedLocal = validateBrowserTarget('index.html', { workspacePath: ws });
    assert.equal(allowedLocal.displayUrl, 'index.html');
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test('validateBrowserTargetWithDns blocks hostnames resolving to loopback, unspecified, or metadata IPs', async () => {
  const hostPort = 18791;
  const forbiddenPorts = [18500];

  await assert.rejects(
    () => validateBrowserTargetWithDns(`http://rebind.example:${forbiddenPorts[0]}/canary`, {
      hostPort,
      forbiddenPorts,
      lookup: async () => [{ address: '127.0.0.2', family: 4 }],
    }),
    /internal Strata engine/,
  );

  await assert.rejects(
    () => validateBrowserTargetWithDns(`http://rebind-v6.example:${hostPort}/api/chats`, {
      hostPort,
      forbiddenPorts,
      lookup: async () => [{ address: '::ffff:127.0.0.1', family: 6 }],
    }),
    /internal API/,
  );

  await assert.rejects(
    () => validateBrowserTargetWithDns('http://meta.example/latest/meta-data', {
      hostPort,
      forbiddenPorts,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }, { address: '169.254.169.254', family: 4 }],
    }),
    /metadata/,
  );

  const allowed = await validateBrowserTargetWithDns('https://example.com/page', {
    hostPort,
    forbiddenPorts,
    lookup: async () => [{ address: '93.184.216.34', family: 4 }],
  });
  assert.equal(allowed.url, 'https://example.com/page');
});

test('shouldUseVisualBrowser detects search, URL browsing, and visual HTML design prompts while ignoring plain chat', () => {
  assert.equal(shouldUseVisualBrowser({ message: 'What is your name?' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Explain binary search in Python' }), false);
  assert.equal(shouldUseVisualBrowser({ message: 'Search for WebGPU browser support and check the top page' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Visually improve the HTML design in the sidebar' }), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Open https://example.com and check the heading' }), true);

  const history = [
    { role: 'assistant', content: 'Here is the page:\n```html\n<!doctype html><html><body><h1>Hi</h1></body></html>\n```' },
  ];
  assert.equal(extractLatestHtmlFromHistory(history)?.includes('<h1>Hi</h1>'), true);
  assert.equal(shouldUseVisualBrowser({ message: 'Check mobile responsive view and contrast in the browser', history }), true);

  const clientSrc = readFileSync(new URL('../src/lib/client.ts', import.meta.url), 'utf8');
  assert.match(clientSrc, /'browser-view'/, 'EventSource registers browser-view SSE listener');
});

test('stageResponseHeaders isolates staged HTML in an opaque origin with sandbox CSP and nosniff', () => {
  const headers = stageResponseHeaders(128);
  assert.equal(headers['content-type'], 'text/html; charset=utf-8');
  assert.equal(headers['content-length'], 128);
  assert.equal(headers['cache-control'], 'no-store');
  assert.equal(headers['x-content-type-options'], 'nosniff');
  assert.equal(headers['cross-origin-opener-policy'], 'same-origin');
  assert.equal(headers['referrer-policy'], 'no-referrer');

  const csp = headers['content-security-policy'] ?? '';
  const hasSandboxDirective = /(?:^|;)\s*sandbox(?:\s+[^;]*)?(?:;|$)/i.test(csp);
  const allowsSameOrigin = /(?:^|;)\s*sandbox\b[^;]*\ballow-same-origin\b/i.test(csp);
  const allowsTopNavigation = /(?:^|;)\s*sandbox\b[^;]*\ballow-top-navigation\b/i.test(csp);
  assert.equal(hasSandboxDirective && !allowsSameOrigin, true, `CSP must sandbox without allow-same-origin: ${csp}`);
  assert.equal(allowsTopNavigation, false, `CSP must not allow top navigation: ${csp}`);
  assert.match(csp, /(?:^|;)\s*connect-src\s+'none'(?:;|$)/i);

  const indexSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const stageBlock = indexSrc.slice(indexSrc.indexOf("if (path.startsWith('/api/visual-browser'))"), indexSrc.indexOf("if (path.startsWith('/api/visual-browser'))") + 650);
  assert.match(stageBlock, /res\.writeHead\(200,\s*stageResponseHeaders\(htmlBuf\.byteLength\)\)/);
});

test('headless CDP visual browser opens staged HTML, snapshots @eN refs, glides cursor, clicks, and audits contrast/overflow', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  const events = [];
  let manager;
  const server = http.createServer((req, res) => {
    const m = /^\/api\/visual-browser\/stage\/([a-f0-9]+)$/.exec(req.url.split('?')[0]);
    if (m && manager) {
      const page = manager.getStagePage(m[1]);
      if (page) {
        const htmlBuf = Buffer.from(page.html, 'utf8');
        res.writeHead(200, stageResponseHeaders(htmlBuf.byteLength));
        res.end(htmlBuf);
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  manager = createVisualBrowserManager({
    hostPort: () => port,
    publish: ev => events.push(ev),
    animationDelayMs: 10,
  });

  try {
    const sampleHtml = `<!doctype html>
<html>
<head><title>Studio Test</title></head>
<body style="margin:0;padding:24px;background:#ffffff;color:#111827;font-family:sans-serif">
  <h1>Interactive Counter</h1>
  <p style="color:#e5e7eb">Very faint text</p>
  <button id="inc" onclick="document.getElementById('out').textContent='Clicked!'">Run Action</button>
  <div id="out">Idle</div>
  <div id="origin-out"></div>
  <div id="fetch-out">pending</div>
  <script>
    document.getElementById('origin-out').textContent = 'ORIGIN:' + window.origin;
    fetch('/').then(() => {
      document.getElementById('fetch-out').textContent = 'FETCH:ALLOWED';
    }).catch(() => {
      document.getElementById('fetch-out').textContent = 'FETCH:BLOCKED';
    });
  </script>
</body>
</html>`;

    const opened = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_open',
      args: { html: sampleHtml, title: 'Counter Page' },
    });
    assert.match(opened.text, /@e1 button "Run Action"/);
    assert.match(opened.text, /ORIGIN:null/, 'staged page executes in an opaque null origin');
    assert.doesNotMatch(opened.text, /FETCH:ALLOWED/, 'connect-src none blocks fetch from staged HTML');
    assert.ok(events.some(e => e.active === true && e.frame?.startsWith('data:image/jpeg;base64,')));

    const stageState = manager.getState('s_test_vb');
    const parsedStage = new URL(stageState.url);
    const stageRes = await fetch(`${parsedStage.origin}${parsedStage.pathname}`);
    assert.equal(stageRes.status, 200);
    const csp = stageRes.headers.get('content-security-policy') ?? '';
    const hasSandboxDirective = /(?:^|;)\s*sandbox(?:\s+[^;]*)?(?:;|$)/i.test(csp);
    const allowsSameOrigin = /(?:^|;)\s*sandbox\b[^;]*\ballow-same-origin\b/i.test(csp);
    assert.equal(hasSandboxDirective && !allowsSameOrigin, true, `expected sandbox CSP without allow-same-origin, got: ${csp}`);
    assert.equal(stageRes.headers.get('x-content-type-options'), 'nosniff');

    const audited = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_inspect_design',
      args: {},
    });
    assert.match(audited.text, /Low text contrast/i, 'flags #e5e7eb on #ffffff');

    const clicked = await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb',
      name: 'browser_click',
      args: { ref: 'e1' },
    });
    assert.match(clicked.text, /Clicked!/, 'DOM updated after CDP mouse click on @e1');
    assert.ok(events.some(e => e.cursor?.visible === true && e.cursor?.label?.includes('@e1')));
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});

test('spawnCdpSession does not pass --remote-allow-origins=* to headless browser', () => {
  const src = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /--remote-allow-origins=\*/, 'wildcard remote-allow-origins flag must not be passed to CDP');
});

test('headless CDP rejects cross-origin WebSocket upgrades with HTTP 403', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  let manager;
  const server = http.createServer((req, res) => {
    const m = /^\/api\/visual-browser\/stage\/([a-f0-9]+)$/.exec(req.url.split('?')[0]);
    if (m && manager) {
      const page = manager.getStagePage(m[1]);
      if (page) {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(page.html);
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  manager = createVisualBrowserManager({
    hostPort: () => port,
    animationDelayMs: 10,
    sweepOnInit: false,
  });

  const beforeDirs = new Set(readdirSync(tmpdir()).filter(n => n.startsWith('strata-vbrowser-')));

  try {
    await executeVisualBrowserTool(manager, {
      sessionId: 's_test_vb_origin',
      name: 'browser_open',
      args: { html: '<!doctype html><html><body><h1>Origin Test</h1></body></html>', title: 'Origin Test' },
    });

    const newDirs = readdirSync(tmpdir()).filter(n => n.startsWith('strata-vbrowser-') && !beforeDirs.has(n));
    let wsUrl = null;
    for (const dir of newDirs) {
      wsUrl = readDevToolsPortFile(join(tmpdir(), dir));
      if (wsUrl) break;
    }
    assert.ok(wsUrl, 'expected DevToolsActivePort to expose the CDP WebSocket URL');

    const parsed = new URL(wsUrl);
    const statusCode = await new Promise((resolve, reject) => {
      const req = http.request({
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: parsed.pathname,
        method: 'GET',
        headers: {
          Connection: 'Upgrade',
          Upgrade: 'websocket',
          'Sec-WebSocket-Version': '13',
          'Sec-WebSocket-Key': randomBytes(16).toString('base64'),
          Origin: 'https://untrusted.example',
        },
      });
      req.on('upgrade', (_res, socket) => {
        socket.destroy();
        reject(new Error('Expected cross-origin CDP WebSocket upgrade to be rejected, but received HTTP 101'));
      });
      req.on('response', res => {
        res.resume();
        resolve(res.statusCode);
      });
      req.on('error', reject);
      req.end();
    });

    assert.equal(statusCode, 403, 'foreign Origin header must be rejected with HTTP 403 Forbidden');
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});

test('headless CDP visual browser intercepts and blocks HTTP 302 redirects to forbidden ports and internal routes', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  let canaryHits = 0;
  let internalApiHits = 0;

  const canaryServer = http.createServer((_req, res) => {
    canaryHits++;
    res.writeHead(200, { 'content-type': 'text/plain' });
    res.end('SECRET_CANARY');
  });

  const hostServer = http.createServer((req, res) => {
    if (req.url?.startsWith('/api/health')) {
      internalApiHits++;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('{"ok":true}');
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => canaryServer.listen(0, '127.0.0.1', r));
  await new Promise(r => hostServer.listen(0, '127.0.0.1', r));
  const forbiddenPort = canaryServer.address().port;
  const hostPort = hostServer.address().port;

  const redirectServer = http.createServer((req, res) => {
    if (req.url === '/go') {
      res.writeHead(302, { Location: `http://127.0.0.1:${forbiddenPort}/canary` });
      res.end();
      return;
    }
    if (req.url === '/go-internal') {
      res.writeHead(302, { Location: `http://127.0.0.2:${hostPort}/api/health` });
      res.end();
      return;
    }
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end('<!doctype html><html><body>ok</body></html>');
  });

  await new Promise(r => redirectServer.listen(0, '127.0.0.1', r));
  const redirectPort = redirectServer.address().port;

  const manager = createVisualBrowserManager({
    hostPort: () => hostPort,
    forbiddenPorts: () => [forbiddenPort],
    animationDelayMs: 10,
  });

  try {
    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_redirect_test',
        name: 'browser_open',
        args: { url: `http://127.0.0.1:${redirectPort}/go` },
      }),
      /internal Strata engine|blocked/i,
    );
    assert.equal(canaryHits, 0, 'forbidden port canary server must never receive a request via HTTP 302 redirect');

    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_redirect_test',
        name: 'browser_open',
        args: { url: `http://127.0.0.1:${redirectPort}/go-internal` },
      }),
      /internal API|blocked/i,
    );
    assert.equal(internalApiHits, 0, 'internal host API route must never receive a request via HTTP 302 redirect');
  } finally {
    await manager.close();
    await new Promise(r => redirectServer.close(r));
    await new Promise(r => hostServer.close(r));
    await new Promise(r => canaryServer.close(r));
  }
});

test('validateBrowserTarget and validateBrowserTargetWithDns block RFC1918, CGNAT, reserved/multicast, and IPv6 ULA ranges', async () => {
  const opts = { hostPort: 18791, forbiddenPorts: [18500] };

  for (const url of [
    'http://10.0.0.1/status',
    'http://10.255.255.254/internal',
    'http://172.16.0.1/metrics',
    'http://172.31.255.254/metrics',
    'http://192.168.1.1/admin',
    'http://100.64.0.1/internal',
    'http://100.127.255.254/internal',
    'http://192.0.0.1/ietf',
    'http://198.18.0.1/bench',
    'http://224.0.0.1/multicast',
    'http://240.0.0.1/reserved',
    'http://[fc00::1]/admin',
    'http://[fd12:3456:789a::1]/admin',
    'http://[fec0::1]/site-local',
    'http://[ff02::1]/multicast',
    'http://[::ffff:10.0.0.1]/admin',
    'http://[::ffff:172.16.0.1]/admin',
    'http://[::ffff:192.168.1.1]/admin',
    'http://[::ffff:100.64.0.1]/admin',
    'http://[64:ff9b::10.0.0.1]/admin',
  ]) {
    assert.throws(() => validateBrowserTarget(url, opts), /private or reserved/i, `expected private/reserved block for ${url}`);
  }

  // Cloud metadata addresses inside CGNAT/ULA still report metadata error.
  assert.throws(() => validateBrowserTarget('http://100.100.100.200/latest/meta-data', opts), /metadata/i);
  assert.throws(() => validateBrowserTarget('http://[fd00:ec2::254]/latest/meta-data', opts), /metadata/i);

  // Public boundary IPs remain allowed.
  assert.equal(validateBrowserTarget('http://172.15.0.1/ok', opts).url, 'http://172.15.0.1/ok');
  assert.equal(validateBrowserTarget('http://172.32.0.1/ok', opts).url, 'http://172.32.0.1/ok');
  assert.equal(validateBrowserTarget('http://100.63.0.1/ok', opts).url, 'http://100.63.0.1/ok');
  assert.equal(validateBrowserTarget('http://100.128.0.1/ok', opts).url, 'http://100.128.0.1/ok');

  // Dual-stack DNS responses must reject if any returned record is private or ULA.
  await assert.rejects(
    () => validateBrowserTargetWithDns('https://dualstack-private.example/status', {
      ...opts,
      lookup: async () => [
        { address: '93.184.216.34', family: 4 },
        { address: '10.0.0.5', family: 4 },
      ],
    }),
    /private or reserved/i,
  );
  await assert.rejects(
    () => validateBrowserTargetWithDns('https://dualstack-ula.example/status', {
      ...opts,
      lookup: async () => [
        { address: '93.184.216.34', family: 4 },
        { address: 'fd00::1', family: 6 },
      ],
    }),
    /private or reserved/i,
  );

  // Public-page loopback policy blocks even non-forbidden localhost ports, while explicit navigation allows them.
  assert.throws(
    () => validateBrowserTarget('http://127.0.0.1:3000/dev', { ...opts, loopbackPolicy: 'none' }),
    /loopback addresses from public pages/i,
  );
  assert.throws(
    () => validateBrowserTarget('http://localhost:3000/dev', { ...opts, loopbackPolicy: 'none' }),
    /loopback addresses from public pages/i,
  );
  assert.equal(validateBrowserTarget('http://localhost:3000/dev', opts).isLoopback, true);
});

test('host server registers sharePort and tunnelPort in visualBrowser forbiddenPorts', () => {
  const indexSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const vbStart = indexSrc.indexOf('const visualBrowser = createVisualBrowserManager(');
  assert.ok(vbStart !== -1, 'createVisualBrowserManager call exists in index.mjs');
  const vbBlock = indexSrc.slice(vbStart, vbStart + 500);
  assert.match(vbBlock, /sharePortRef/, 'forbiddenPorts must include sharePortRef');
  assert.match(vbBlock, /tunnelPortRef/, 'forbiddenPorts must include tunnelPortRef');
  assert.match(indexSrc, /sharePortRef\s*=\s*sharePort;/, 'sharePortRef is updated after sharePort is bound');
  assert.match(indexSrc, /tunnelPortRef\s*=\s*tunnelPort;/, 'tunnelPortRef is updated after tunnelPort is bound');
});

test('headless CDP visual browser pins DNS via local proxy so DNS rebinding cannot reach forbidden loopback port', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const http = await import('node:http');
  let canaryHits = 0;
  let devHits = 0;

  const canaryServer = http.createServer((_req, res) => {
    canaryHits++;
    res.writeHead(200, { 'content-type': 'text/plain' });
    res.end('SECRET_CANARY_V6');
  });

  const devServer = http.createServer((_req, res) => {
    devHits++;
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end('<!doctype html><html><head><title>Local Dev</title></head><body><h1>Dev Server OK</h1></body></html>');
  });

  let listenHost = '::1';
  try {
    await new Promise((resolve, reject) => {
      canaryServer.once('error', reject);
      canaryServer.listen(0, '::1', resolve);
    });
  } catch {
    listenHost = '127.0.0.1';
    await new Promise(resolve => canaryServer.listen(0, '127.0.0.1', resolve));
  }
  await new Promise(resolve => devServer.listen(0, '127.0.0.1', resolve));

  const forbiddenPort = canaryServer.address().port;
  const devPort = devServer.address().port;

  const manager = createVisualBrowserManager({
    hostPort: () => 18791,
    forbiddenPorts: () => [forbiddenPort],
    lookupImpl: async (host) => {
      if (host === 'ip6-localhost') {
        return [{ address: '93.184.216.34', family: 4 }];
      }
      return [{ address: '127.0.0.1', family: 4 }];
    },
    proxyConnectTimeoutMs: 1200,
    animationDelayMs: 10,
    sweepOnInit: false,
  });

  try {
    // 1. DNS rebinding TOCTOU: ip6-localhost resolves to ::1 in OS/Chromium, but lookupImpl pins it to 93.184.216.34.
    // Chromium must use the pinned proxy and never hit the canary server bound on [::1]:<forbiddenPort>.
    try {
      await executeVisualBrowserTool(manager, {
        sessionId: 's_ssrf_rebind',
        name: 'browser_open',
        args: { url: `http://ip6-localhost:${forbiddenPort}/canary` },
      });
    } catch {
      // Failing due to blocked/unreachable pinned IP is expected and acceptable.
    }
    assert.equal(canaryHits, 0, `canary server on ${listenHost}:${forbiddenPort} must receive 0 hits`);

    // 2. Explicit user-initiated navigation to a local dev server still works through the proxy.
    const devResult = await executeVisualBrowserTool(manager, {
      sessionId: 's_ssrf_rebind',
      name: 'browser_open',
      args: { url: `http://127.0.0.1:${devPort}/` },
    });
    assert.match(devResult.text, /Dev Server OK/);
    assert.ok(devHits >= 1, 'local dev server should still be reachable for explicit navigation');
  } finally {
    await manager.close();
    await new Promise(r => devServer.close(r));
    await new Promise(r => canaryServer.close(r));
  }
});

function createMockBrowserExecutable(dir, name, mjsSource) {
  const mjsPath = join(dir, `${name}.mjs`);
  writeFileSync(mjsPath, mjsSource, 'utf8');
  if (process.platform === 'win32') {
    const cmdPath = join(dir, `${name}.cmd`);
    writeFileSync(cmdPath, `@echo off\r\n"${process.execPath}" "${mjsPath}" %*\r\n`, 'utf8');
    return cmdPath;
  }
  const shPath = join(dir, `${name}.sh`);
  writeFileSync(shPath, `#!/bin/sh\nexec "${process.execPath}" "${mjsPath}" "$@"\n`, 'utf8');
  chmodSync(shPath, 0o755);
  return shPath;
}

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitForPidExit(pid, timeoutMs = 2000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) return true;
    await new Promise(r => setTimeout(r, 25));
  }
  return !isPidAlive(pid);
}

function sendWsText(socket, text) {
  const payload = Buffer.from(text, 'utf8');
  let head;
  if (payload.length < 126) {
    head = Buffer.from([0x81, payload.length]);
  } else if (payload.length < 65536) {
    head = Buffer.alloc(4);
    head[0] = 0x81;
    head[1] = 126;
    head.writeUInt16BE(payload.length, 2);
  } else {
    head = Buffer.alloc(10);
    head[0] = 0x81;
    head[1] = 127;
    head.writeBigUInt64BE(BigInt(payload.length), 2);
  }
  socket.write(Buffer.concat([head, payload]));
}

function attachMockCdpWebSocketServer(server, onCommand) {
  const sockets = new Set();
  server.on('upgrade', (req, socket) => {
    const accept = createHash('sha1')
      .update(`${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
      .digest('base64');
    socket.write(
      'HTTP/1.1 101 Switching Protocols\r\n'
      + 'Upgrade: websocket\r\n'
      + 'Connection: Upgrade\r\n'
      + `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    let buf = Buffer.alloc(0);
    socket.on('data', chunk => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= 2) {
        const opcode = buf[0] & 0x0f;
        const masked = (buf[1] & 0x80) !== 0;
        let len = buf[1] & 0x7f;
        let offset = 2;
        if (len === 126) {
          if (buf.length < 4) return;
          len = buf.readUInt16BE(2);
          offset = 4;
        } else if (len === 127) {
          if (buf.length < 10) return;
          len = Number(buf.readBigUInt64BE(2));
          offset = 10;
        }
        const maskLen = masked ? 4 : 0;
        if (buf.length < offset + maskLen + len) return;
        const payload = Buffer.from(buf.subarray(offset + maskLen, offset + maskLen + len));
        if (masked) {
          const mask = buf.subarray(offset, offset + 4);
          for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
        }
        buf = buf.subarray(offset + maskLen + len);
        if (opcode === 0x8) {
          socket.end();
          return;
        }
        if (opcode === 0x1) {
          let msg;
          try { msg = JSON.parse(payload.toString('utf8')); } catch { continue; }
          onCommand(msg, reply => sendWsText(socket, JSON.stringify(reply)), socket);
        }
      }
    });
  });
  return () => {
    for (const s of sockets) {
      try { s.destroy(); } catch {}
    }
  };
}

test('startup failure rolls back browser process, temporary profile dir, and uninitialized session', async () => {
  const http = await import('node:http');
  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-rollback-'));
  const pidLog = join(workDir, 'spawned.json');

  const cdpServer = http.createServer((_req, res) => {
    res.writeHead(500, { 'content-type': 'text/plain' });
    res.end('cdp unavailable');
  });
  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-fail', `
    import { appendFileSync } from 'node:fs';
    const profileArg = process.argv.find(a => a.startsWith('--user-data-dir=')) || '';
    const profileDir = profileArg.slice('--user-data-dir='.length);
    appendFileSync(${JSON.stringify(pidLog)}, JSON.stringify({ pid: process.pid, profileDir }) + '\\n');
    process.stderr.write('DevTools listening on ws://127.0.0.1:${cdpPort}/devtools/browser/mock-fail\\n');
    setInterval(() => {}, 1000);
  `);

  const manager = createVisualBrowserManager({
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    await assert.rejects(
      () => manager.snapshot('s_fail_rollback'),
      /Failed to create browser page target|page WebSocket|fetch|HTTP 500/i,
    );

    const records = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(records.length, 1);
    const { pid, profileDir } = records[0];

    assert.equal(await waitForPidExit(pid), true, `expected failed startup browser PID ${pid} to be killed`);
    assert.equal(existsSync(profileDir), false, `expected temp profileDir ${profileDir} to be removed on rollback`);
    assert.equal(manager.getState('s_fail_rollback'), null, 'failed uninitialized session must be evicted from sessions');
  } finally {
    await manager.close();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('retrying startup after failure does not orphan prior browser PIDs or profile dirs', async () => {
  const http = await import('node:http');
  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-retry-'));
  const pidLog = join(workDir, 'spawned.json');
  let failCdpSetup = true;

  const cdpServer = http.createServer((req, res) => {
    const port = cdpServer.address().port;
    if (req.url === '/json/list') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify([{ type: 'page', webSocketDebuggerUrl: `ws://127.0.0.1:${port}/devtools/page/1` }]));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const closeSockets = attachMockCdpWebSocketServer(cdpServer, (msg, reply) => {
    if (msg.method === 'Fetch.enable' && failCdpSetup) {
      reply({ id: msg.id, error: { message: 'simulated Fetch.enable failure' } });
      return;
    }
    if (msg.method === 'Runtime.evaluate') {
      reply({
        id: msg.id,
        result: {
          result: {
            value: {
              title: 'Mock Page',
              url: 'https://example.test',
              text: 'ok',
              viewport: { width: 1280, height: 800 },
              elements: [],
            },
          },
        },
      });
      return;
    }
    if (msg.method === 'Page.captureScreenshot') {
      reply({ id: msg.id, result: { data: Buffer.from('jpg').toString('base64') } });
      return;
    }
    reply({ id: msg.id, result: {} });
  });

  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-retry', `
    import { appendFileSync } from 'node:fs';
    const profileArg = process.argv.find(a => a.startsWith('--user-data-dir=')) || '';
    const profileDir = profileArg.slice('--user-data-dir='.length);
    appendFileSync(${JSON.stringify(pidLog)}, JSON.stringify({ pid: process.pid, profileDir }) + '\\n');
    process.stderr.write('DevTools listening on ws://127.0.0.1:${cdpPort}/devtools/browser/mock-retry\\n');
    setInterval(() => {}, 1000);
  `);

  const manager = createVisualBrowserManager({
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    await assert.rejects(() => manager.snapshot('s_retry'), /simulated Fetch\.enable failure/);

    const afterFirst = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(afterFirst.length, 1);
    assert.equal(await waitForPidExit(afterFirst[0].pid), true, 'first failed browser PID must exit before retry');
    assert.equal(existsSync(afterFirst[0].profileDir), false, 'first failed profileDir must be removed');

    failCdpSetup = false;
    const snap = await manager.snapshot('s_retry');
    assert.equal(snap.snapshot.title, 'Mock Page');

    const afterSecond = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(afterSecond.length, 2);
    assert.notEqual(afterSecond[0].pid, afterSecond[1].pid);
    assert.equal(isPidAlive(afterSecond[0].pid), false, 'prior failed PID must not survive retry');

    await manager.close('s_retry');
    assert.equal(await waitForPidExit(afterSecond[1].pid), true, 'second browser PID must exit on close');
    assert.equal(existsSync(afterSecond[1].profileDir), false, 'second profileDir must be removed on close');
  } finally {
    await manager.close();
    closeSockets();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('manager.close() during pending target discovery aborts launch, rejects callers, and prevents post-close WebSocket/screencast', async () => {
  const http = await import('node:http');
  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-cancel-'));
  const pidLog = join(workDir, 'spawned.json');
  const published = [];
  let wsUpgrades = 0;
  let screencastStarts = 0;
  let listHitResolve;
  const listHit = new Promise(r => { listHitResolve = r; });

  const cdpServer = http.createServer((req, res) => {
    if (req.url === '/json/list') {
      listHitResolve?.();
      listHitResolve = null;
      // Return empty target list so spawnCdpSession stays in the polling loop until aborted.
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end('[]');
      return;
    }
    res.writeHead(500);
    res.end();
  });

  const closeSockets = attachMockCdpWebSocketServer(cdpServer, (msg, reply) => {
    if (msg.method === 'Page.startScreencast') screencastStarts++;
    reply({ id: msg.id, result: {} });
  });
  cdpServer.on('upgrade', () => { wsUpgrades++; });

  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-cancel', `
    import { appendFileSync } from 'node:fs';
    const profileArg = process.argv.find(a => a.startsWith('--user-data-dir=')) || '';
    const profileDir = profileArg.slice('--user-data-dir='.length);
    appendFileSync(${JSON.stringify(pidLog)}, JSON.stringify({ pid: process.pid, profileDir }) + '\\n');
    process.stderr.write('DevTools listening on ws://127.0.0.1:${cdpPort}/devtools/browser/mock-cancel\\n');
    setInterval(() => {}, 1000);
  `);

  const manager = createVisualBrowserManager({
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    publish: ev => published.push(ev),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    const pendingSnapshot = manager.snapshot('s_cancel_pending');
    await listHit;

    const closeStart = Date.now();
    await manager.close('s_cancel_pending');
    const closeElapsed = Date.now() - closeStart;
    assert.ok(closeElapsed < 2000, `close() should abort pending startup promptly, took ${closeElapsed}ms`);

    await assert.rejects(() => pendingSnapshot, /closed|abort/i);

    // Wait briefly to confirm no delayed post-close WS connection or screencast occurs.
    await new Promise(r => setTimeout(r, 200));

    const records = readFileSync(pidLog, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    assert.equal(records.length, 1);
    assert.equal(await waitForPidExit(records[0].pid), true, 'aborted browser PID must be terminated');
    assert.equal(existsSync(records[0].profileDir), false, 'aborted profileDir must be removed');
    assert.equal(wsUpgrades, 0, 'closed session must not open a WebSocket after close()');
    assert.equal(screencastStarts, 0, 'closed session must not call Page.startScreencast after close()');
    assert.equal(published.some(ev => ev.active === true || ev.frame), false, 'closed session must not emit active/frame events');
  } finally {
    await manager.close();
    closeSockets();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('handover launch (exit code 0) sends Browser.close and removes profile dir when CDP setup fails', async () => {
  const http = await import('node:http');
  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-handover-'));
  const profileLog = join(workDir, 'profile.txt');
  let browserCloseCalls = 0;

  const cdpServer = http.createServer((req, res) => {
    const port = cdpServer.address().port;
    if (req.url === '/json/list') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify([{ type: 'page', webSocketDebuggerUrl: `ws://127.0.0.1:${port}/devtools/page/handover` }]));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const closeSockets = attachMockCdpWebSocketServer(cdpServer, (msg, reply) => {
    if (msg.method === 'Browser.close') {
      browserCloseCalls++;
      reply({ id: msg.id, result: {} });
      return;
    }
    if (msg.method === 'DOM.enable') {
      reply({ id: msg.id, error: { message: 'simulated DOM.enable failure' } });
      return;
    }
    reply({ id: msg.id, result: {} });
  });

  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-handover', `
    import { writeFileSync } from 'node:fs';
    import { join } from 'node:path';
    const profileArg = process.argv.find(a => a.startsWith('--user-data-dir=')) || '';
    const profileDir = profileArg.slice('--user-data-dir='.length);
    writeFileSync(${JSON.stringify(profileLog)}, profileDir, 'utf8');
    writeFileSync(join(profileDir, 'DevToolsActivePort'), '${cdpPort}\\n/devtools/browser/handover-id', 'utf8');
    process.exit(0);
  `);

  const manager = createVisualBrowserManager({
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    await assert.rejects(() => manager.snapshot('s_handover_fail'), /simulated DOM\.enable failure/);
    const profileDir = readFileSync(profileLog, 'utf8').trim();
    assert.equal(browserCloseCalls, 1, 'rollback must send Browser.close over CDP for handover launches');
    assert.equal(existsSync(profileDir), false, 'handover rollback must remove temporary profile directory');
    assert.equal(manager.getState('s_handover_fail'), null);
  } finally {
    await manager.close();
    closeSockets();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('writeWorkspaceHtmlFile enforces canonical containment, no-follow symlinks, HTML extensions, and blocked folders', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-write-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workspace = join(dir, 'workspace');
  const outside = join(dir, 'outside');
  const nested = join(workspace, 'nested');
  const blockedDir = join(workspace, 'secret');
  const htmlDir = join(workspace, 'subdir.html');
  mkdirSync(nested, { recursive: true });
  mkdirSync(outside, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });
  mkdirSync(htmlDir, { recursive: true });

  const outsideExisting = join(outside, 'existing.html');
  writeFileSync(outsideExisting, 'ORIGINAL_OUTSIDE', 'utf8');
  const insideReal = join(workspace, 'real.html');
  writeFileSync(insideReal, 'ORIGINAL_INSIDE', 'utf8');

  const dirEscapeTarget = join(outside, 'canary.html');
  const fileEscapeTarget = join(outside, 'direct-canary.txt');
  let symlinksCreated = true;
  try {
    symlinkSync(outside, join(workspace, 'link-out'));
    symlinkSync(outsideExisting, join(workspace, 'existing-link.html'));
    symlinkSync(fileEscapeTarget, join(workspace, 'file-link.html'));
    symlinkSync(insideReal, join(workspace, 'inside-link.html'));
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksCreated = false;
    } else {
      throw err;
    }
  }

  const payload = '<!doctype html><html><body><h1>Updated</h1></body></html>';

  // Non-HTML extensions rejected
  for (const badName of ['notes.txt', 'script.js', 'index.html.txt', '.html', 'nested/data.json']) {
    assert.throws(
      () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: badName, content: payload }),
      /Only \.html and \.htm files/,
    );
    assert.equal(existsSync(join(workspace, badName)), false);
  }

  // Workspace root, traversal, and directories rejected
  assert.throws(() => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: '.', content: payload }), /inside the workspace/);
  assert.throws(() => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: '../escape.html', content: payload }), /inside the workspace/);
  assert.throws(() => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'nested/', content: payload }), /Invalid HTML file path/);
  assert.throws(() => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'subdir.html', content: payload }), /non-regular file/);
  assert.throws(() => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'missing-dir/page.html', content: payload }), /Parent directory does not exist/);

  // Blocked folders rejected (both raw string and blockedForms object)
  assert.throws(
    () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'secret/page.html', content: payload, blockedFolders: [blockedDir] }),
    /blocked folder/i,
  );
  assert.throws(
    () => writeWorkspaceHtmlFile({
      workspacePath: workspace,
      filePath: 'secret/page.html',
      content: payload,
      blockedFolders: [{ shown: blockedDir, forms: [blockedDir.replace(/\\/g, '/').toLowerCase()] }],
    }),
    /blocked folder/i,
  );
  assert.equal(existsSync(join(blockedDir, 'page.html')), false);

  if (symlinksCreated) {
    // Directory symlink escaping workspace
    assert.throws(
      () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'link-out/canary.html', content: payload }),
      /outside the workspace/i,
    );
    assert.equal(existsSync(dirEscapeTarget), false, 'directory symlink escape must not create outside file');

    // Existing file symlink escaping workspace
    assert.throws(
      () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'existing-link.html', content: payload }),
      /symbolic link/i,
    );
    assert.equal(readFileSync(outsideExisting, 'utf8'), 'ORIGINAL_OUTSIDE', 'existing file symlink target must remain unmodified');

    // Dangling file symlink escaping workspace
    assert.throws(
      () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'file-link.html', content: payload }),
      /symbolic link/i,
    );
    assert.equal(existsSync(fileEscapeTarget), false, 'dangling file symlink escape must not create outside file');

    // In-workspace file symlink also rejected (no-follow)
    assert.throws(
      () => writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'inside-link.html', content: payload }),
      /symbolic link/i,
    );
    assert.equal(readFileSync(insideReal, 'utf8'), 'ORIGINAL_INSIDE', 'in-workspace symlink target must remain unmodified');
  }

  // Normal .html and .htm writes inside workspace succeed
  const resHtml = writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'index.html', content: payload });
  assert.equal(resHtml.relative, 'index.html');
  assert.equal(readFileSync(join(workspace, 'index.html'), 'utf8'), payload);

  const resHtm = writeWorkspaceHtmlFile({ workspacePath: workspace, filePath: 'nested/page.htm', content: payload });
  assert.equal(resHtm.relative, 'nested/page.htm');
  assert.equal(readFileSync(join(nested, 'page.htm'), 'utf8'), payload);
});

test('browser_update_html rejects symlink escapes, non-HTML extensions, and blocked folders while saving normal workspace HTML', async (t) => {
  const probe = findBrowser();
  if (!probe.found) {
    t.skip('No Chrome/Edge/Chromium installed on test host');
    return;
  }

  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-update-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workspace = join(dir, 'workspace');
  const outside = join(dir, 'outside');
  const nested = join(workspace, 'nested');
  const blockedDir = join(workspace, 'blocked');
  mkdirSync(nested, { recursive: true });
  mkdirSync(outside, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const dirEscapeTarget = join(outside, 'canary.html');
  const fileEscapeTarget = join(outside, 'direct-canary.txt');
  const existingOutside = join(outside, 'existing.html');
  writeFileSync(existingOutside, 'SAFE_OUTSIDE', 'utf8');

  let symlinksCreated = true;
  try {
    symlinkSync(outside, join(workspace, 'link-out'));
    symlinkSync(fileEscapeTarget, join(workspace, 'file-link.html'));
    symlinkSync(existingOutside, join(workspace, 'existing-link.html'));
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksCreated = false;
    } else {
      throw err;
    }
  }

  const http = await import('node:http');
  let manager;
  const server = http.createServer((req, res) => {
    const m = /^\/api\/visual-browser\/stage\/([a-f0-9]+)$/.exec(req.url.split('?')[0]);
    if (m && manager) {
      const page = manager.getStagePage(m[1]);
      if (page) {
        const htmlBuf = Buffer.from(page.html, 'utf8');
        res.writeHead(200, stageResponseHeaders(htmlBuf.byteLength));
        res.end(htmlBuf);
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  manager = createVisualBrowserManager({
    hostPort: () => port,
    blockedFolders: () => [{ shown: blockedDir, forms: [blockedDir.replace(/\\/g, '/').toLowerCase()] }],
    animationDelayMs: 10,
    sweepOnInit: false,
  });

  const sampleHtml = '<!doctype html><html><head><title>Safe</title></head><body><h1>Hello Workspace</h1></body></html>';

  try {
    if (symlinksCreated) {
      await assert.rejects(
        () => executeVisualBrowserTool(manager, {
          sessionId: 's_update_sec',
          name: 'browser_update_html',
          args: { html: sampleHtml, filePath: 'link-out/canary.html' },
          workspacePath: workspace,
        }),
        /outside the workspace/i,
      );
      assert.equal(existsSync(dirEscapeTarget), false);

      await assert.rejects(
        () => executeVisualBrowserTool(manager, {
          sessionId: 's_update_sec',
          name: 'browser_update_html',
          args: { html: sampleHtml, filePath: 'file-link.html' },
          workspacePath: workspace,
        }),
        /symbolic link/i,
      );
      assert.equal(existsSync(fileEscapeTarget), false);

      await assert.rejects(
        () => executeVisualBrowserTool(manager, {
          sessionId: 's_update_sec',
          name: 'browser_update_html',
          args: { html: sampleHtml, filePath: 'existing-link.html' },
          workspacePath: workspace,
        }),
        /symbolic link/i,
      );
      assert.equal(readFileSync(existingOutside, 'utf8'), 'SAFE_OUTSIDE');
    }

    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_update_sec',
        name: 'browser_update_html',
        args: { html: sampleHtml, filePath: 'evil.txt' },
        workspacePath: workspace,
      }),
      /Only \.html and \.htm files/,
    );
    assert.equal(existsSync(join(workspace, 'evil.txt')), false);

    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_update_sec',
        name: 'browser_update_html',
        args: { html: sampleHtml, filePath: 'blocked/index.html' },
        workspacePath: workspace,
      }),
      /blocked folder/i,
    );
    assert.equal(existsSync(join(blockedDir, 'index.html')), false);

    // Normal in-workspace HTML save succeeds
    const saved = await executeVisualBrowserTool(manager, {
      sessionId: 's_update_sec',
      name: 'browser_update_html',
      args: { html: sampleHtml, title: 'Demo Page', filePath: 'nested/demo.html' },
      workspacePath: workspace,
    });
    assert.equal(saved.savedFile, 'nested/demo.html');
    assert.equal(readFileSync(join(nested, 'demo.html'), 'utf8'), sampleHtml);
    assert.match(saved.text, /Hello Workspace/);

    // Stage-only preview without filePath still works
    const stagedOnly = await executeVisualBrowserTool(manager, {
      sessionId: 's_update_sec',
      name: 'browser_update_html',
      args: { html: sampleHtml, title: 'Preview Only' },
      workspacePath: workspace,
    });
    assert.equal(stagedOnly.savedFile, null);
    assert.match(stagedOnly.text, /Preview Only/);
  } finally {
    await manager.close();
    await new Promise(r => server.close(r));
  }
});

test('validateBrowserTarget, validateBrowserTargetWithDns, and manager.open enforce blockedFolders for local files and percent-encoded file:// URIs', async () => {
  const ws = mkdtempSync(join(tmpdir(), 'strata-vb-blocked-'));
  try {
    const blockedDir = join(ws, 'blocked_canary');
    const publicDir = join(ws, 'public');
    mkdirSync(blockedDir);
    mkdirSync(publicDir);
    const canaryTxt = join(blockedDir, 'note.txt');
    const canaryHtml = join(blockedDir, 'secret.html');
    const publicHtml = join(publicDir, 'ok.html');
    writeFileSync(canaryTxt, 'TOP_SECRET', 'utf8');
    writeFileSync(canaryHtml, '<!doctype html><html><body>SECRET</body></html>', 'utf8');
    writeFileSync(publicHtml, '<!doctype html><html><body>OK</body></html>', 'utf8');

    const realWorkspace = realpathSync(ws);
    const realBlockedDir = realpathSync(blockedDir);
    const realCanaryTxt = realpathSync(canaryTxt);
    const realPublicHtml = realpathSync(publicHtml);
    const blocked = blockedForms([realBlockedDir]);

    const plainFileUri = pathToFileURL(realCanaryTxt).href;
    const encodedFileUri = plainFileUri.replace('blocked_canary', 'blocked_c%61nary');
    const localhostEncodedUri = encodedFileUri.replace(/^file:\/\//, 'file://localhost');
    const queryHashEncodedUri = `${encodedFileUri}?x=1#top`;
    const publicFileUri = pathToFileURL(realPublicHtml).href;

    for (const uri of [plainFileUri, encodedFileUri, localhostEncodedUri, queryHashEncodedUri]) {
      assert.throws(
        () => validateBrowserTarget(uri, { workspacePath: realWorkspace, blockedFolders: blocked }),
        /blocked folder/i,
        `validateBrowserTarget must reject ${uri}`,
      );
      await assert.rejects(
        () => validateBrowserTargetWithDns(uri, { workspacePath: realWorkspace, blockedFolders: blocked }),
        /blocked folder/i,
        `validateBrowserTargetWithDns must reject ${uri}`,
      );
    }

    // Bare relative workspace path inside blocked folder is also rejected
    assert.throws(
      () => validateBrowserTarget('blocked_canary/secret.html', { workspacePath: realWorkspace, blockedFolders: blocked }),
      /blocked folder/i,
    );

    // Symlink inside workspace pointing to blocked folder is rejected
    const linkDir = join(realWorkspace, 'alias');
    let linked = true;
    try {
      symlinkSync(realBlockedDir, linkDir, 'dir');
    } catch (err) {
      // Symlink creation may require elevated privileges on some Windows setups.
      if (err?.code !== 'EPERM' && err?.code !== 'EACCES') throw err;
      linked = false;
    }
    if (linked) {
      const symlinkUri = pathToFileURL(join(linkDir, 'note.txt')).href.replace('alias', 'ali%61s');
      assert.throws(
        () => validateBrowserTarget(symlinkUri, { workspacePath: realWorkspace, blockedFolders: blocked }),
        /blocked folder/i,
      );
      assert.throws(
        () => validateBrowserTarget('alias/secret.html', { workspacePath: realWorkspace, blockedFolders: blocked }),
        /blocked folder/i,
      );
    }

    // Non-blocked workspace file:// URI, relative path, and HTTP(S) URLs stay allowed
    const okFile = validateBrowserTarget(publicFileUri, { workspacePath: realWorkspace, blockedFolders: blocked });
    assert.equal(okFile.localFile, realPublicHtml);
    const okRel = validateBrowserTarget('public/ok.html', { workspacePath: realWorkspace, blockedFolders: blocked });
    assert.equal(okRel.localFile, realPublicHtml);
    const okHttp = validateBrowserTarget('https://example.com/docs', { workspacePath: realWorkspace, blockedFolders: blocked });
    assert.equal(okHttp.url, 'https://example.com/docs');

    // manager.open enforces blockedFolders on both direct workspace HTML files and percent-encoded file:// URIs
    const manager = createVisualBrowserManager({
      hostPort: () => 18791,
      blockedFolders: () => blocked,
    });
    try {
      await assert.rejects(
        () => manager.open('s_blocked_read', { url: 'blocked_canary/secret.html', workspacePath: realWorkspace }),
        /blocked folder/i,
      );
      await assert.rejects(
        () => manager.open('s_blocked_read', { url: encodedFileUri, workspacePath: realWorkspace }),
        /blocked folder/i,
      );
    } finally {
      await manager.close();
    }
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test('validateBrowserTarget and validateBrowserTargetWithDns reject relative paths, file:// URLs, percent-encoded URLs, and symlinks inside blocked folders', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-blocked-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workspaceDir = join(dir, 'workspace');
  const allowedDir = join(workspaceDir, 'allowed');
  const blockedDir = join(workspaceDir, 'blocked_canary');
  mkdirSync(allowedDir, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const allowedHtml = join(allowedDir, 'ok.html');
  const blockedHtml = join(blockedDir, 'note.html');
  const blockedTxt = join(blockedDir, 'note.txt');
  writeFileSync(allowedHtml, '<!doctype html><html><body><h1>Allowed</h1></body></html>', 'utf8');
  writeFileSync(blockedHtml, '<!doctype html><html><body><h1>Blocked Canary</h1></body></html>', 'utf8');
  writeFileSync(blockedTxt, 'CANARY_SECRET_TEXT', 'utf8');

  let symlinksCreated = true;
  const linkToBlockedHtml = join(allowedDir, 'link-blocked.html');
  const linkToBlockedTxt = join(allowedDir, 'link-blocked.txt');
  const linkInsideBlockedToAllowed = join(blockedDir, 'link-allowed.html');
  try {
    symlinkSync(blockedHtml, linkToBlockedHtml);
    symlinkSync(blockedTxt, linkToBlockedTxt);
    symlinkSync(allowedHtml, linkInsideBlockedToAllowed);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksCreated = false;
    } else {
      throw err;
    }
  }

  const realBlockedHtmlUrl = pathToFileURL(realpathSync(blockedHtml)).href;
  const realBlockedTxtUrl = pathToFileURL(realpathSync(blockedTxt)).href;
  const encodedBlockedTxtUrl = realBlockedTxtUrl.replace('blocked_canary', 'blocked%5Fcanary');
  const realAllowedHtmlUrl = pathToFileURL(realpathSync(allowedHtml)).href;

  for (const blockedFolders of [[blockedDir], blockedForms([blockedDir])]) {
    const opts = { hostPort: 18791, forbiddenPorts: [], workspacePath: workspaceDir, blockedFolders };

    // Relative paths inside blocked folder
    assert.throws(() => validateBrowserTarget('blocked_canary/note.html', opts), /blocked folder/i);
    assert.throws(() => validateBrowserTarget('blocked_canary/note.txt', opts), /blocked folder/i);
    await assert.rejects(() => validateBrowserTargetWithDns('blocked_canary/note.html', opts), /blocked folder/i);
    await assert.rejects(() => validateBrowserTargetWithDns('blocked_canary/note.txt', opts), /blocked folder/i);

    // file:// URLs (plain and percent-encoded) inside blocked folder
    assert.throws(() => validateBrowserTarget(realBlockedHtmlUrl, opts), /blocked folder/i);
    assert.throws(() => validateBrowserTarget(realBlockedTxtUrl, opts), /blocked folder/i);
    assert.throws(() => validateBrowserTarget(encodedBlockedTxtUrl, opts), /blocked folder/i);
    await assert.rejects(() => validateBrowserTargetWithDns(realBlockedTxtUrl, opts), /blocked folder/i);
    await assert.rejects(() => validateBrowserTargetWithDns(encodedBlockedTxtUrl, opts), /blocked folder/i);

    if (symlinksCreated) {
      // Symlinks from allowed folder into blocked folder
      assert.throws(() => validateBrowserTarget('allowed/link-blocked.html', opts), /blocked folder/i);
      assert.throws(() => validateBrowserTarget('allowed/link-blocked.txt', opts), /blocked folder/i);
      assert.throws(() => validateBrowserTarget(pathToFileURL(linkToBlockedHtml).href, opts), /blocked folder/i);
      assert.throws(() => validateBrowserTarget(pathToFileURL(linkToBlockedTxt).href, opts), /blocked folder/i);
      await assert.rejects(() => validateBrowserTargetWithDns('allowed/link-blocked.html', opts), /blocked folder/i);
      await assert.rejects(() => validateBrowserTargetWithDns(pathToFileURL(linkToBlockedTxt).href, opts), /blocked folder/i);

      // Symlink located inside blocked folder pointing to allowed folder
      assert.throws(() => validateBrowserTarget('blocked_canary/link-allowed.html', opts), /blocked folder/i);
      assert.throws(() => validateBrowserTarget(pathToFileURL(linkInsideBlockedToAllowed).href, opts), /blocked folder/i);
    }

    // Non-blocked workspace files and public URLs still succeed
    const okRel = validateBrowserTarget('allowed/ok.html', opts);
    assert.equal(okRel.localFile, realpathSync(allowedHtml));
    const okFile = validateBrowserTarget(realAllowedHtmlUrl, opts);
    assert.equal(okFile.localFile, realpathSync(allowedHtml));
    const okPublic = await validateBrowserTargetWithDns('https://example.com/docs', {
      ...opts,
      lookup: async () => [{ address: '93.184.216.34', family: 4 }],
    });
    assert.equal(okPublic.url, 'https://example.com/docs');
  }
});

test('browser_open enforces blocked folders for relative HTML paths, file:// URLs, percent-encoded URLs, and symlinks', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-open-blocked-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workspaceDir = join(dir, 'workspace');
  const allowedDir = join(workspaceDir, 'allowed');
  const blockedDir = join(workspaceDir, 'blocked_canary');
  mkdirSync(allowedDir, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const allowedHtml = join(allowedDir, 'ok.html');
  const blockedHtml = join(blockedDir, 'note.html');
  const blockedTxt = join(blockedDir, 'note.txt');
  writeFileSync(allowedHtml, '<!doctype html><html><head><title>Allowed</title></head><body><h1>Allowed Page</h1></body></html>', 'utf8');
  writeFileSync(blockedHtml, '<!doctype html><html><head><title>Secret</title></head><body><h1>SECRET_HTML_CANARY</h1></body></html>', 'utf8');
  writeFileSync(blockedTxt, 'SECRET_TXT_CANARY', 'utf8');

  let symlinksCreated = true;
  const linkToBlockedHtml = join(allowedDir, 'link-blocked.html');
  const linkToBlockedTxt = join(allowedDir, 'link-blocked.txt');
  try {
    symlinkSync(blockedHtml, linkToBlockedHtml);
    symlinkSync(blockedTxt, linkToBlockedTxt);
  } catch (err) {
    if (err && (err.code === 'EPERM' || err.code === 'EACCES')) {
      symlinksCreated = false;
    } else {
      throw err;
    }
  }

  const blockedEntries = blockedForms([blockedDir]);
  let browserSpawned = false;
  const manager = createVisualBrowserManager({
    hostPort: () => 18791,
    forbiddenPorts: () => [],
    blockedFolders: () => blockedEntries,
    findBrowserImpl: () => {
      browserSpawned = true;
      return { found: false, name: '', path: '' };
    },
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_html',
        name: 'browser_open',
        args: { url: 'blocked_canary/note.html' },
        workspacePath: workspaceDir,
      }),
      /blocked folder/i,
    );

    const blockedTxtFileUrl = pathToFileURL(realpathSync(blockedTxt)).href;
    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_file',
        name: 'browser_open',
        args: { url: blockedTxtFileUrl },
        workspacePath: workspaceDir,
      }),
      /blocked folder/i,
    );

    await assert.rejects(
      () => executeVisualBrowserTool(manager, {
        sessionId: 's_encoded',
        name: 'browser_open',
        args: { url: blockedTxtFileUrl.replace('blocked_canary', 'blocked%5Fcanary') },
        workspacePath: workspaceDir,
      }),
      /blocked folder/i,
    );

    if (symlinksCreated) {
      await assert.rejects(
        () => executeVisualBrowserTool(manager, {
          sessionId: 's_sym_html',
          name: 'browser_open',
          args: { url: 'allowed/link-blocked.html' },
          workspacePath: workspaceDir,
        }),
        /blocked folder/i,
      );
      await assert.rejects(
        () => executeVisualBrowserTool(manager, {
          sessionId: 's_sym_file',
          name: 'browser_open',
          args: { url: pathToFileURL(linkToBlockedTxt).href },
          workspacePath: workspaceDir,
        }),
        /blocked folder/i,
      );
    }

    assert.equal(browserSpawned, false, 'blocked folder targets must be rejected before launching a browser');
  } finally {
    await manager.close();
  }
});

test('Fetch.requestPaused fails requests targeting blocked folders and allows non-blocked workspace files', async (t) => {
  const http = await import('node:http');
  const workDir = mkdtempSync(join(tmpdir(), 'strata-vb-fetch-blocked-'));
  t.after(() => rmSync(workDir, { recursive: true, force: true }));

  const workspaceDir = join(workDir, 'workspace');
  const allowedDir = join(workspaceDir, 'allowed');
  const blockedDir = join(workspaceDir, 'blocked_canary');
  mkdirSync(allowedDir, { recursive: true });
  mkdirSync(blockedDir, { recursive: true });

  const allowedHtml = join(allowedDir, 'ok.html');
  const blockedTxt = join(blockedDir, 'note.txt');
  writeFileSync(allowedHtml, '<!doctype html><html><body><h1>OK</h1></body></html>', 'utf8');
  writeFileSync(blockedTxt, 'CANARY_FETCH_SECRET', 'utf8');

  const allowedUrl = pathToFileURL(realpathSync(allowedHtml)).href;
  const blockedUrl = pathToFileURL(realpathSync(blockedTxt)).href;
  const encodedBlockedUrl = blockedUrl.replace('blocked_canary', 'blocked%5Fcanary');

  const fetchDecisions = new Map();
  let decisionResolve;
  let expectedDecisions = 0;
  const waitForDecisions = (count) => new Promise(resolve => {
    expectedDecisions = count;
    if (fetchDecisions.size >= count) { resolve(); return; }
    decisionResolve = resolve;
  });

  let pageSocket = null;
  const cdpServer = http.createServer((req, res) => {
    const port = cdpServer.address().port;
    if (req.url === '/json/list') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify([{ type: 'page', webSocketDebuggerUrl: `ws://127.0.0.1:${port}/devtools/page/fetch-blocked` }]));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const closeSockets = attachMockCdpWebSocketServer(cdpServer, (msg, reply, socket) => {
    pageSocket = socket;
    if (msg.method === 'Fetch.failRequest' || msg.method === 'Fetch.continueRequest') {
      fetchDecisions.set(msg.params.requestId, { method: msg.method, errorReason: msg.params.errorReason ?? null });
      reply({ id: msg.id, result: {} });
      if (decisionResolve && fetchDecisions.size >= expectedDecisions) {
        const r = decisionResolve;
        decisionResolve = null;
        r();
      }
      return;
    }
    if (msg.method === 'Runtime.evaluate') {
      reply({
        id: msg.id,
        result: {
          result: {
            value: {
              title: 'OK',
              url: 'http://127.0.0.1:18791/api/visual-browser/stage/mock',
              text: 'OK',
              viewport: { width: 1280, height: 800 },
              elements: [],
            },
          },
        },
      });
      return;
    }
    if (msg.method === 'Page.captureScreenshot') {
      reply({ id: msg.id, result: { data: Buffer.from('jpg').toString('base64') } });
      return;
    }
    reply({ id: msg.id, result: {} });
  });

  await new Promise(r => cdpServer.listen(0, '127.0.0.1', r));
  const cdpPort = cdpServer.address().port;

  const mockBrowser = createMockBrowserExecutable(workDir, 'mock-fetch-blocked', `
    process.stderr.write('DevTools listening on ws://127.0.0.1:${cdpPort}/devtools/browser/mock-fetch-blocked\\n');
    setInterval(() => {}, 1000);
  `);

  const manager = createVisualBrowserManager({
    hostPort: () => 18791,
    forbiddenPorts: () => [],
    blockedFolders: () => blockedForms([blockedDir]),
    findBrowserImpl: () => ({ found: true, name: 'MockBrowser', path: mockBrowser }),
    animationDelayMs: 0,
    sweepOnInit: false,
  });

  try {
    // Open an allowed HTML file to establish the session and workspacePath
    await executeVisualBrowserTool(manager, {
      sessionId: 's_fetch_blocked',
      name: 'browser_open',
      args: { url: 'allowed/ok.html' },
      workspacePath: workspaceDir,
    });
    assert.ok(pageSocket, 'expected active mock CDP socket');

    const allDone = waitForDecisions(3);
    sendWsText(pageSocket, JSON.stringify({
      method: 'Fetch.requestPaused',
      params: { requestId: 'req-blocked', resourceType: 'Document', request: { url: blockedUrl } },
    }));
    sendWsText(pageSocket, JSON.stringify({
      method: 'Fetch.requestPaused',
      params: { requestId: 'req-encoded', resourceType: 'Document', request: { url: encodedBlockedUrl } },
    }));
    sendWsText(pageSocket, JSON.stringify({
      method: 'Fetch.requestPaused',
      params: { requestId: 'req-allowed', resourceType: 'Document', request: { url: allowedUrl } },
    }));
    await allDone;

    assert.deepEqual(fetchDecisions.get('req-blocked'), { method: 'Fetch.failRequest', errorReason: 'AccessDenied' });
    assert.deepEqual(fetchDecisions.get('req-encoded'), { method: 'Fetch.failRequest', errorReason: 'AccessDenied' });
    assert.deepEqual(fetchDecisions.get('req-allowed'), { method: 'Fetch.continueRequest', errorReason: null });
  } finally {
    await manager.close();
    closeSockets();
    cdpServer.closeAllConnections?.();
    await new Promise(r => cdpServer.close(r));
  }
});

test('createPinnedProxyServer contains malformed CONNECT authorities, client TCP resets during pending waits, and aborted HTTP requests', async () => {
  const net = await import('node:net');
  const http = await import('node:http');

  const fatalErrors = [];
  const onUncaught = (err) => fatalErrors.push({ type: 'uncaughtException', err });
  const onRejection = (err) => fatalErrors.push({ type: 'unhandledRejection', err });
  process.on('uncaughtException', onUncaught);
  process.on('unhandledRejection', onRejection);

  // Local upstream TCP echo server for CONNECT tunnel verification
  const upstreamTcpSockets = new Set();
  const tcpServer = net.createServer(sock => {
    upstreamTcpSockets.add(sock);
    sock.on('error', () => {});
    sock.once('close', () => upstreamTcpSockets.delete(sock));
    sock.on('data', chunk => {
      if (!sock.destroyed && sock.writable) sock.write(chunk);
    });
  });
  await new Promise(r => tcpServer.listen(0, '127.0.0.1', r));
  const tcpPort = tcpServer.address().port;

  // Local upstream HTTP server with a slow endpoint and a fast endpoint
  let releaseSlowResponse = null;
  let slowRequestReachedUpstream = null;
  const slowRequestPromise = new Promise(r => { slowRequestReachedUpstream = r; });
  const httpServer = http.createServer((req, res) => {
    if (req.url === '/slow') {
      slowRequestReachedUpstream();
      const finish = () => {
        if (!res.destroyed && !res.writableEnded) {
          res.writeHead(200, { 'content-type': 'text/plain' });
          res.end('SLOW_OK');
        }
      };
      releaseSlowResponse = finish;
      return;
    }
    res.writeHead(200, { 'content-type': 'text/plain' });
    res.end('PROXY_HTTP_OK');
  });
  await new Promise(r => httpServer.listen(0, '127.0.0.1', r));
  const httpPort = httpServer.address().port;

  // Controllable DNS lookup for deterministic pending-wait tests
  let pendingLookupResolve = null;
  let pendingLookupCalled = null;
  const resetPendingLookup = () => {
    pendingLookupResolve = null;
    return new Promise(r => { pendingLookupCalled = r; });
  };

  let lookupCalledPromise = resetPendingLookup();
  const proxy = await createPinnedProxyServer({
    getPolicy: () => ({ hostPort: 18791, forbiddenPorts: [], loopbackPolicy: 'all' }),
    lookup: async (host) => {
      if (host === 'pending-connect.example' || host === 'pending-http.example') {
        if (pendingLookupCalled) pendingLookupCalled();
        return await new Promise(resolve => { pendingLookupResolve = resolve; });
      }
      return [{ address: '127.0.0.1', family: 4 }];
    },
    connectTimeoutMs: 1500,
  });

  const sendRawRequest = (raw) => new Promise((resolve, reject) => {
    const sock = net.connect({ host: '127.0.0.1', port: proxy.port });
    let data = '';
    sock.setEncoding('utf8');
    sock.on('data', chunk => { data += chunk; });
    sock.on('error', () => {});
    sock.once('close', () => resolve(data));
    sock.once('connect', () => sock.write(raw));
    setTimeout(() => {
      if (!sock.destroyed) sock.destroy();
      reject(new Error(`Timed out waiting for raw proxy response (got: ${JSON.stringify(data)})`));
    }, 3000).unref();
  });

  try {
    // 1. Malformed bracketed IPv6 authority in CONNECT returns 400 Bad Request without unhandledRejection
    const badIpv6Resp = await sendRawRequest('CONNECT [::1::2]:443 HTTP/1.1\r\nHost: [::1::2]:443\r\n\r\n');
    assert.match(badIpv6Resp, /^HTTP\/1\.1 400 Bad Request\r\n/);

    // 2. Client TCP reset (RST) during pending CONNECT DNS lookup wait does not emit uncaughtException
    const resetConnectSock = net.connect({ host: '127.0.0.1', port: proxy.port });
    resetConnectSock.on('error', () => {});
    await new Promise(r => resetConnectSock.once('connect', r));
    resetConnectSock.write(`CONNECT pending-connect.example:${tcpPort} HTTP/1.1\r\nHost: pending-connect.example:${tcpPort}\r\n\r\n`);
    await lookupCalledPromise;
    resetConnectSock.resetAndDestroy();
    await new Promise(r => setTimeout(r, 30));
    pendingLookupResolve([{ address: '127.0.0.1', family: 4 }]);
    await new Promise(r => setTimeout(r, 40));
    assert.equal(upstreamTcpSockets.size, 0, 'no upstream TCP socket should be opened or leaked after client reset');

    // 3. Valid CONNECT tunnel still works and cleans up upstream socket on mid-tunnel client reset
    const tunnelSock = net.connect({ host: '127.0.0.1', port: proxy.port });
    tunnelSock.on('error', () => {});
    await new Promise(r => tunnelSock.once('connect', r));
    const tunnelEstablished = await new Promise((resolve, reject) => {
      let buf = '';
      const onData = (chunk) => {
        buf += chunk.toString('utf8');
        if (buf.includes('\r\n\r\n')) {
          tunnelSock.off('data', onData);
          resolve(buf);
        }
      };
      tunnelSock.on('data', onData);
      tunnelSock.write(`CONNECT 127.0.0.1:${tcpPort} HTTP/1.1\r\nHost: 127.0.0.1:${tcpPort}\r\n\r\n`);
      setTimeout(() => reject(new Error('CONNECT tunnel timed out')), 2000).unref();
    });
    assert.match(tunnelEstablished, /^HTTP\/1\.1 200 Connection Established\r\n/);
    const echoed = await new Promise((resolve, reject) => {
      tunnelSock.once('data', chunk => resolve(chunk.toString('utf8')));
      tunnelSock.write('PING_TUNNEL');
      setTimeout(() => reject(new Error('tunnel echo timed out')), 2000).unref();
    });
    assert.equal(echoed, 'PING_TUNNEL');
    tunnelSock.resetAndDestroy();
    await new Promise(r => setTimeout(r, 50));
    assert.equal(upstreamTcpSockets.size, 0, 'upstream TCP socket must be destroyed when tunnel client resets');

    // 4. Aborted HTTP proxy request during pending DNS lookup
    lookupCalledPromise = resetPendingLookup();
    const abortedLookupHttp = net.connect({ host: '127.0.0.1', port: proxy.port });
    abortedLookupHttp.on('error', () => {});
    await new Promise(r => abortedLookupHttp.once('connect', r));
    abortedLookupHttp.write(`GET http://pending-http.example:${httpPort}/ok HTTP/1.1\r\nHost: pending-http.example:${httpPort}\r\nConnection: close\r\n\r\n`);
    await lookupCalledPromise;
    abortedLookupHttp.resetAndDestroy();
    await new Promise(r => setTimeout(r, 30));
    pendingLookupResolve([{ address: '127.0.0.1', family: 4 }]);
    await new Promise(r => setTimeout(r, 40));

    // 5. Aborted HTTP proxy request while upstream response is pending
    const abortedUpstreamHttp = net.connect({ host: '127.0.0.1', port: proxy.port });
    abortedUpstreamHttp.on('error', () => {});
    await new Promise(r => abortedUpstreamHttp.once('connect', r));
    abortedUpstreamHttp.write(`GET http://127.0.0.1:${httpPort}/slow HTTP/1.1\r\nHost: 127.0.0.1:${httpPort}\r\nConnection: close\r\n\r\n`);
    await slowRequestPromise;
    abortedUpstreamHttp.resetAndDestroy();
    await new Promise(r => setTimeout(r, 30));
    if (releaseSlowResponse) releaseSlowResponse();
    await new Promise(r => setTimeout(r, 40));

    // 6. Proxy remains healthy and serves a normal HTTP request
    const okHttpResp = await sendRawRequest(`GET http://127.0.0.1:${httpPort}/ok HTTP/1.1\r\nHost: 127.0.0.1:${httpPort}\r\nConnection: close\r\n\r\n`);
    assert.match(okHttpResp, /^HTTP\/1\.1 200 OK\r\n/);
    assert.match(okHttpResp, /PROXY_HTTP_OK/);

    assert.deepEqual(fatalErrors, [], `expected no uncaughtException/unhandledRejection, got: ${fatalErrors.map(e => `${e.type}: ${e.err?.message}`).join('; ')}`);
  } finally {
    process.off('uncaughtException', onUncaught);
    process.off('unhandledRejection', onRejection);
    await proxy.close();
    await new Promise(r => httpServer.close(r));
    await new Promise(r => tcpServer.close(r));
  }
});

test('createPinnedProxyServer outer async catch blocks return 502 cleanly when callbacks throw', async () => {
  const net = await import('node:net');

  const fatalErrors = [];
  const onUncaught = (err) => fatalErrors.push({ type: 'uncaughtException', err });
  const onRejection = (err) => fatalErrors.push({ type: 'unhandledRejection', err });
  process.on('uncaughtException', onUncaught);
  process.on('unhandledRejection', onRejection);

  const proxy = await createPinnedProxyServer({
    getPolicy: () => { throw new Error('policy unavailable'); },
    onBlocked: () => { throw new Error('onBlocked callback failed'); },
  });

  const sendRawRequest = (raw) => new Promise((resolve, reject) => {
    const sock = net.connect({ host: '127.0.0.1', port: proxy.port });
    let data = '';
    sock.setEncoding('utf8');
    sock.on('data', chunk => { data += chunk; });
    sock.on('error', () => {});
    sock.once('close', () => resolve(data));
    sock.once('connect', () => sock.write(raw));
    setTimeout(() => {
      if (!sock.destroyed) sock.destroy();
      reject(new Error('Timed out waiting for 502 response'));
    }, 3000).unref();
  });

  try {
    const httpResp = await sendRawRequest('GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n');
    assert.match(httpResp, /^HTTP\/1\.1 502 /);

    const connectResp = await sendRawRequest('CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n');
    assert.match(connectResp, /^HTTP\/1\.1 502 Bad Gateway\r\n/);

    await new Promise(r => setTimeout(r, 30));
    assert.deepEqual(fatalErrors, [], `expected no uncaughtException/unhandledRejection, got: ${fatalErrors.map(e => `${e.type}: ${e.err?.message}`).join('; ')}`);
  } finally {
    process.off('uncaughtException', onUncaught);
    process.off('unhandledRejection', onRejection);
    await proxy.close();
  }
});
