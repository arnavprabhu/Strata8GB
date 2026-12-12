import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { randomBytes } from 'node:crypto';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createVisualBrowserManager, stageResponseHeaders, validateBrowserTarget, readDevToolsPortFile } from '../server/visual-browser.mjs';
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

test('validateBrowserTarget blocks cloud metadata, internal Strata ports, and outside-workspace file:// URLs', () => {
  const ws = mkdtempSync(join(tmpdir(), 'strata-vb-ws-'));
  const insideHtml = join(ws, 'index.html');
  writeFileSync(insideHtml, '<!doctype html><html><body>ok</body></html>', 'utf8');
  try {
    assert.throws(() => validateBrowserTarget('http://169.254.169.254/latest/meta-data'), /metadata/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18791/api/chats', { hostPort: 18791 }), /internal API/);
    assert.throws(() => validateBrowserTarget('http://127.0.0.1:18500/v1/models', { hostPort: 18791, forbiddenPorts: [18500] }), /internal Strata engine/);
    assert.throws(() => validateBrowserTarget('javascript:alert(1)'), /Unsupported browser protocol/);
    assert.throws(() => validateBrowserTarget('file:///C:/Windows/win.ini', { workspacePath: ws }), /outside|not exist/i);

    const allowedStage = validateBrowserTarget('http://127.0.0.1:18791/api/visual-browser/stage/abcdef1234567890', { hostPort: 18791 });
    assert.match(allowedStage.url, /\/api\/visual-browser\/stage\//);

    const allowedLocal = validateBrowserTarget('index.html', { workspacePath: ws });
    assert.equal(allowedLocal.displayUrl, 'index.html');
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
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
