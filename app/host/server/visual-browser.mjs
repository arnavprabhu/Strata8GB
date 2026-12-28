/**
 * Zero-dependency Chrome DevTools Protocol (CDP) controller for Strata's Live Sidebar Visual Browser.
 *
 * Launches installed Chrome, Microsoft Edge, or Chromium headless (`--headless=new`), streams live
 * viewport frames (`Page.startScreencast` + explicit post-action captures), animates virtual cursor
 * movements and `@eN` element inspection highlights over SSE (`event: browser-view`), and hosts a
 * stateless sandboxed HTML stage so the assistant can visually inspect and iterate on websites and
 * local HTML deliverables right inside the right-hand sidebar.
 */

import { execFile, spawn } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import { lookup as dnsLookup } from 'node:dns/promises';
import { closeSync, constants, existsSync, fstatSync, lstatSync, mkdtempSync, openSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { readdir as fsReaddir, rm as fsRm, stat as fsStat } from 'node:fs/promises';
import { createServer as createHttpServer, request as httpRequest } from 'node:http';
import { connect as netConnect, isIP, isIPv4 } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, extname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { findBrowser } from './agent/browser-probe.mjs';
import { externalEnvironment } from './external-env.mjs';
import { createDuckDuckGoSearch } from './web-search-ddg.mjs';
import {
  DESIGN_AUDIT_EXPRESSION,
  SNAPSHOT_EXPRESSION,
  formatDesignAuditForModel,
  formatSnapshotForModel,
  renderSearchResultsHtml,
  resolveRefExpression,
} from './visual-browser-snapshot.mjs';

export const VIEWPORT_PRESETS = Object.freeze({
  desktop: { width: 1280, height: 800, mobile: false, preset: 'desktop' },
  tablet: { width: 820, height: 1080, mobile: true, preset: 'tablet' },
  mobile: { width: 390, height: 844, mobile: true, preset: 'mobile' },
});

export const MAX_SESSIONS = 2;
export const SCREENCAST_IDLE_MS = 10_000;
export const TEMP_DIR_MAX_AGE_MS = 2 * 3600_000;
const IDLE_TTL_MS = 5 * 60 * 1000;
/** The first navigation of a browser that was just started also starts its renderer helper for the first time. On a cold machine (a new Chrome the system has not
 *  verified yet, a CI virtual machine with two busy cores) that takes far longer than any later navigation, so it gets a longer wait than the 20 s of an ordinary command. */
export const FIRST_NAVIGATE_TIMEOUT_MS = 75_000;

/**
 * Response headers for staged HTML served by `GET /api/visual-browser/stage/<token>`.
 * Omitting `allow-same-origin` and `allow-top-navigation` from `sandbox` isolates every staged
 * document in a unique opaque origin (`"null"`) so untrusted preview scripts cannot read host pages
 * or bypass `request-guard.mjs`, while `allow-scripts allow-forms` keeps interactive previews working
 * and `connect-src 'none'` blocks script-initiated network requests.
 */
export function stageResponseHeaders(length) {
  return {
    'content-type': 'text/html; charset=utf-8',
    'content-length': length,
    'cache-control': 'no-store',
    'content-security-policy': "sandbox allow-scripts allow-forms; connect-src 'none'",
    'x-content-type-options': 'nosniff',
    'cross-origin-opener-policy': 'same-origin',
    'referrer-policy': 'no-referrer',
  };
}

/** The browser's DevTools address from the `DevToolsActivePort` file in its profile folder (line 1 the port, line 2 the path), or null while it is not there. */
export function readDevToolsPortFile(profileDir) {
  try {
    const [port, path] = readFileSync(join(profileDir, 'DevToolsActivePort'), 'utf8').split(/\r?\n/);
    return /^\d{2,5}$/.test(port ?? '') && /^\/devtools\/browser\/[\w-]+$/.test(path ?? '') ? `ws://127.0.0.1:${port}${path}` : null;
  } catch { return null; }
}

/** Delete stale `strata-vbrowser-*` folders in `tmpdir()` older than `maxAgeMs` (default 2 hours). */
export function sweepTempDirs({ baseDir = tmpdir(), maxAgeMs = TEMP_DIR_MAX_AGE_MS, now = Date.now } = {}) {
  let swept = 0;
  let entries = [];
  try { entries = readdirSync(baseDir, { withFileTypes: true }); } catch { return 0; }
  const cutoff = now() - maxAgeMs;
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('strata-vbrowser-')) continue;
    const full = join(baseDir, entry.name);
    try {
      if (statSync(full).mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        swept++;
      }
    } catch { /* in use or already gone */ }
  }
  return swept;
}

/** Async variant of `sweepTempDirs` so host startup does not block the event loop deleting stale profile folders. */
export async function sweepTempDirsAsync({ baseDir = tmpdir(), maxAgeMs = TEMP_DIR_MAX_AGE_MS, now = Date.now } = {}) {
  let swept = 0;
  let entries = [];
  try { entries = await fsReaddir(baseDir, { withFileTypes: true }); } catch { return 0; }
  const cutoff = now() - maxAgeMs;
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('strata-vbrowser-')) continue;
    const full = join(baseDir, entry.name);
    try {
      if ((await fsStat(full)).mtimeMs <= cutoff) {
        await fsRm(full, { recursive: true, force: true });
        swept++;
      }
    } catch { /* in use or already gone */ }
  }
  return swept;
}

function killWindowsProcessTree(pid) {
  return new Promise((resolvePromise) => {
    try {
      execFile(
        'taskkill',
        ['/PID', String(pid), '/T', '/F'],
        { windowsHide: true, timeout: 5000 },
        () => resolvePromise(),
      );
    } catch {
      resolvePromise();
    }
  });
}
const BLOCKED_HOSTS = new Set([
  '169.254.169.254',
  '100.100.100.200',
  'metadata.google.internal',
  'metadata.internal',
  'fd00:ec2::254',
]);

function normalizeHostname(rawHost) {
  let host = String(rawHost ?? '').trim().toLowerCase();
  if (host.startsWith('[') && host.endsWith(']')) host = host.slice(1, -1);
  const zoneIdx = host.indexOf('%');
  if (zoneIdx !== -1) host = host.slice(0, zoneIdx);
  return host.replace(/\.+$/, '');
}

function parseIpv4Octets(ip) {
  if (!isIPv4(ip)) return null;
  const parts = ip.split('.').map(Number);
  return parts.length === 4 && parts.every(n => Number.isInteger(n) && n >= 0 && n <= 255) ? parts : null;
}

function parseIpv6Groups(ip) {
  if (isIP(ip) !== 6) return null;
  let addr = ip.toLowerCase();
  const lastColon = addr.lastIndexOf(':');
  if (lastColon !== -1 && addr.includes('.')) {
    const v4 = parseIpv4Octets(addr.slice(lastColon + 1));
    if (!v4) return null;
    const hi = ((v4[0] << 8) | v4[1]).toString(16);
    const lo = ((v4[2] << 8) | v4[3]).toString(16);
    addr = `${addr.slice(0, lastColon + 1)}${hi}:${lo}`;
  }
  const halves = addr.split('::');
  if (halves.length > 2) return null;
  const left = halves[0] ? halves[0].split(':') : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(':') : [];
  const missing = 8 - (left.length + right.length);
  if (halves.length === 1 ? missing !== 0 : missing < 0) return null;
  const full = halves.length === 2 ? [...left, ...Array(missing).fill('0'), ...right] : left;
  if (full.length !== 8) return null;
  const groups = full.map(part => parseInt(part, 16));
  return groups.every(n => Number.isInteger(n) && n >= 0 && n <= 0xffff) ? groups : null;
}

function classifyIpv4Octets([a, b, c, d]) {
  const isMetadata = (a === 169 && b === 254) || (a === 100 && b === 100 && c === 100 && d === 200);
  const isLoopback = a === 127 || a === 0;
  const isRfc1918 = a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168);
  const isCgnat = a === 100 && b >= 64 && b <= 127;
  const isReservedOrMulticast = (a === 192 && b === 0 && c === 0) || (a === 198 && (b === 18 || b === 19)) || a >= 224;
  return { isMetadata, isLoopback, isPrivate: isRfc1918 || isCgnat || isReservedOrMulticast };
}

function classifyIpAddress(rawIp) {
  const ip = normalizeHostname(rawIp);
  const v4 = parseIpv4Octets(ip);
  if (v4) return classifyIpv4Octets(v4);
  const v6 = parseIpv6Groups(ip);
  if (!v6) return { isMetadata: false, isLoopback: false, isPrivate: false };
  const isV4Mapped = v6[0] === 0 && v6[1] === 0 && v6[2] === 0 && v6[3] === 0 && v6[4] === 0 && v6[5] === 0xffff;
  const isNat64WellKnown = v6[0] === 0x0064 && v6[1] === 0xff9b && v6[2] === 0 && v6[3] === 0 && v6[4] === 0 && v6[5] === 0;
  if (isV4Mapped || isNat64WellKnown) {
    return classifyIpv4Octets([(v6[6] >> 8) & 0xff, v6[6] & 0xff, (v6[7] >> 8) & 0xff, v6[7] & 0xff]);
  }
  const isUnspecified = v6.every(g => g === 0);
  const isLoopbackV6 = v6[0] === 0 && v6[1] === 0 && v6[2] === 0 && v6[3] === 0 && v6[4] === 0 && v6[5] === 0 && v6[6] === 0 && v6[7] === 1;
  const isLinkLocal = (v6[0] & 0xffc0) === 0xfe80;
  const isAwsImdsV6 = v6[0] === 0xfd00 && v6[1] === 0x0ec2 && v6[2] === 0 && v6[3] === 0 && v6[4] === 0 && v6[5] === 0 && v6[6] === 0 && v6[7] === 0x0254;
  const isUniqueLocal = (v6[0] & 0xfe00) === 0xfc00;
  const isSiteLocal = (v6[0] & 0xffc0) === 0xfec0;
  const isMulticastV6 = (v6[0] & 0xff00) === 0xff00;
  return {
    isMetadata: isLinkLocal || isAwsImdsV6,
    isLoopback: isUnspecified || isLoopbackV6,
    isPrivate: isUniqueLocal || isSiteLocal || isMulticastV6,
  };
}

function assertLoopbackPortAllowed(parsed, { hostPort, forbiddenPorts = [], loopbackPolicy = 'all-non-forbidden' }) {
  const port = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80));
  if (forbiddenPorts.some(p => Number(p) === port)) {
    throw new Error('Access to internal Strata engine or bridge ports is blocked.');
  }
  const isStageRoute = Boolean(hostPort && port === Number(hostPort) && parsed.pathname.startsWith('/api/visual-browser/stage/'));
  if (loopbackPolicy === 'none') {
    throw new Error('Access to loopback addresses from public pages is blocked.');
  }
  if (loopbackPolicy === 'stage-only' && !isStageRoute) {
    throw new Error('Access to loopback addresses from staged previews is blocked.');
  }
  if (hostPort && port === Number(hostPort) && !isStageRoute) {
    throw new Error('Access to Strata internal API routes from the visual browser is blocked.');
  }
}

function assertIpAllowed(ip, parsed, { hostPort, forbiddenPorts = [], loopbackPolicy = 'all-non-forbidden' }) {
  const { isMetadata, isLoopback, isPrivate } = classifyIpAddress(ip);
  if (isMetadata) {
    throw new Error('Access to cloud metadata addresses is blocked.');
  }
  if (isPrivate) {
    throw new Error('Access to private or reserved network addresses is blocked.');
  }
  if (isLoopback) {
    assertLoopbackPortAllowed(parsed, { hostPort, forbiddenPorts, loopbackPolicy });
  }
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

function createAbortError(message = 'Browser session closed.') {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function sleepAbortable(ms, signal) {
  if (!signal) return sleep(ms);
  if (signal.aborted) return Promise.reject(createAbortError());
  return new Promise((resolvePromise, rejectPromise) => {
    const onAbort = () => {
      clearTimeout(timer);
      rejectPromise(createAbortError());
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolvePromise();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function combineAbortSignal(signal, timeoutMs) {
  const timeout = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

/** Minimal RFC-6455 loopback WebSocket fallback in case `globalThis.WebSocket` is absent on older Node builds. */
function connectWebSocket(wsUrl, signal) {
  if (signal?.aborted) return Promise.reject(createAbortError());
  if (typeof globalThis.WebSocket === 'function') {
    return new Promise((resolvePromise, rejectPromise) => {
      let settled = false;
      const ws = new globalThis.WebSocket(wsUrl);
      const cleanup = () => {
        ws.removeEventListener('open', onOpen);
        ws.removeEventListener('error', onErr);
        signal?.removeEventListener('abort', onAbort);
      };
      const onOpen = () => {
        if (settled) { try { ws.close(); } catch {} return; }
        settled = true;
        cleanup();
        resolvePromise({
          send: text => ws.send(text),
          onMessage: fn => ws.addEventListener('message', e => fn(typeof e.data === 'string' ? e.data : Buffer.from(e.data).toString('utf8'))),
          onClose: fn => ws.addEventListener('close', fn),
          close: () => { try { ws.close(); } catch {} },
        });
      };
      const onErr = err => {
        if (settled) return;
        settled = true;
        cleanup();
        rejectPromise(err?.error ?? new Error(`WebSocket connection failed: ${wsUrl}`));
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        try { ws.close(); } catch {}
        rejectPromise(createAbortError());
      };
      ws.addEventListener('open', onOpen, { once: true });
      ws.addEventListener('error', onErr, { once: true });
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }
  return new Promise((resolvePromise, rejectPromise) => {
    let settled = false;
    const parsed = new URL(wsUrl);
    const key = randomBytes(16).toString('base64');
    const req = httpRequest({
      hostname: parsed.hostname,
      port: Number(parsed.port),
      path: parsed.pathname + parsed.search,
      headers: {
        Connection: 'Upgrade',
        Upgrade: 'websocket',
        'Sec-WebSocket-Version': '13',
        'Sec-WebSocket-Key': key,
      },
    });
    const onError = err => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      rejectPromise(err);
    };
    const onAbort = () => {
      if (settled) return;
      settled = true;
      req.off('error', onError);
      try { req.destroy(); } catch {}
      rejectPromise(createAbortError());
    };
    req.on('error', onError);
    signal?.addEventListener('abort', onAbort, { once: true });
    req.on('upgrade', (_res, socket) => {
      if (settled) { try { socket.destroy(); } catch {} return; }
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      const listeners = [];
      const closeListeners = [];
      let buf = Buffer.alloc(0);
      let frag = [];
      socket.on('data', chunk => {
        buf = Buffer.concat([buf, chunk]);
        while (buf.length >= 2) {
          const b0 = buf[0], b1 = buf[1];
          const fin = (b0 & 0x80) !== 0;
          const opcode = b0 & 0x0f;
          const masked = (b1 & 0x80) !== 0;
          let len = b1 & 0x7f;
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
          if (opcode === 0x8) { socket.end(); return; }
          if (opcode === 0x9) {
            const pong = Buffer.alloc(2 + payload.length);
            pong[0] = 0x8a;
            pong[1] = payload.length;
            payload.copy(pong, 2);
            socket.write(pong);
            continue;
          }
          frag.push(payload);
          if (fin) {
            const full = Buffer.concat(frag).toString('utf8');
            frag = [];
            for (const fn of listeners) fn(full);
          }
        }
      });
      socket.on('close', () => closeListeners.forEach(fn => fn()));
      const send = text => {
        const data = Buffer.from(text, 'utf8');
        const mask = randomBytes(4);
        let head;
        if (data.length < 126) {
          head = Buffer.from([0x81, 0x80 | data.length]);
        } else if (data.length < 65536) {
          head = Buffer.alloc(4);
          head[0] = 0x81;
          head[1] = 0x80 | 126;
          head.writeUInt16BE(data.length, 2);
        } else {
          head = Buffer.alloc(10);
          head[0] = 0x81;
          head[1] = 0x80 | 127;
          head.writeBigUInt64BE(BigInt(data.length), 2);
        }
        const maskedData = Buffer.alloc(data.length);
        for (let i = 0; i < data.length; i++) maskedData[i] = data[i] ^ mask[i & 3];
        socket.write(Buffer.concat([head, mask, maskedData]));
      };
      resolvePromise({
        send,
        onMessage: fn => listeners.push(fn),
        onClose: fn => closeListeners.push(fn),
        close: () => { try { socket.destroy(); } catch {} },
      });
    });
    req.end();
  });
}

/** Validate that a target URL cannot SSRF internal Strata ports, cloud metadata, private networks, or files outside the chat workspace. */
export function validateBrowserTarget(rawUrl, { hostPort, forbiddenPorts = [], workspacePath = null, loopbackPolicy = 'all-non-forbidden', blockedFolders = [] } = {}) {
  const input = String(rawUrl ?? '').trim();
  if (!input) throw new Error('Provide a URL or HTML file path to open.');

  if (workspacePath && !/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(input) && !input.startsWith('//')) {
    const root = realpathSync(workspacePath);
    const full = resolve(root, input);
    if (existsSync(full)) {
      const real = realpathSync(full);
      const inside = real === root || real.startsWith(root + sep);
      if (!inside) throw new Error('Browser access outside the current workspace folder is blocked.');
      const blocked = findBlockedFolderMatch(real, blockedFolders) || findBlockedFolderMatch(full, blockedFolders);
      if (blocked) throw new Error(`Browser access inside blocked folder is blocked: ${blocked}`);
      return { url: pathToFileURL(real).href, displayUrl: input, localFile: real, isLoopback: false };
    }
  }

  let parsed;
  try {
    parsed = new URL(/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(input) ? input : `https://${input}`);
  } catch {
    throw new Error(`Invalid browser URL: ${input}`);
  }

  if (parsed.protocol === 'file:') {
    if (!workspacePath) throw new Error('Local file:// URLs require an active workspace folder.');
    const root = realpathSync(workspacePath);
    let targetPath;
    try { targetPath = realpathSync(new URL(parsed.href)); } catch { throw new Error('That local file does not exist.'); }
    if (targetPath !== root && !targetPath.startsWith(root + sep)) {
      throw new Error('Browser file:// access outside the chat workspace folder is blocked.');
    }
    let rawFilePath = null;
    try { rawFilePath = fileURLToPath(parsed); } catch { /* ignore */ }
    const blocked = findBlockedFolderMatch(targetPath, blockedFolders)
      || (rawFilePath ? findBlockedFolderMatch(rawFilePath, blockedFolders) : null);
    if (blocked) {
      throw new Error(`Browser file:// access inside blocked folder is blocked: ${blocked}`);
    }
    return { url: parsed.href, displayUrl: targetPath.slice(root.length + 1).replace(/\\/g, '/') || parsed.pathname, localFile: targetPath, isLoopback: false };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported browser protocol "${parsed.protocol}" (use https://, http://, or a workspace HTML file).`);
  }

  const host = normalizeHostname(parsed.hostname);
  if (BLOCKED_HOSTS.has(host)) {
    throw new Error('Access to cloud metadata addresses is blocked.');
  }

  let isLoopbackTarget = false;
  if (isIP(host) !== 0) {
    assertIpAllowed(host, parsed, { hostPort, forbiddenPorts, loopbackPolicy });
    isLoopbackTarget = classifyIpAddress(host).isLoopback;
  } else if (host === 'localhost' || host.endsWith('.localhost')) {
    assertLoopbackPortAllowed(parsed, { hostPort, forbiddenPorts, loopbackPolicy });
    isLoopbackTarget = true;
  }

  return { url: parsed.href, displayUrl: parsed.href, localFile: null, isLoopback: isLoopbackTarget };
}

/** Validate a target URL and resolve non-literal hostnames via DNS to block loopback/metadata/private aliases and DNS rebinding. */
export async function validateBrowserTargetWithDns(rawUrl, {
  hostPort,
  forbiddenPorts = [],
  workspacePath = null,
  loopbackPolicy = 'all-non-forbidden',
  blockedFolders = [],
  lookup = dnsLookup,
} = {}) {
  const checked = validateBrowserTarget(rawUrl, { hostPort, forbiddenPorts, workspacePath, loopbackPolicy, blockedFolders });
  if (checked.localFile) return checked;
  const parsed = new URL(checked.url);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return checked;
  const host = normalizeHostname(parsed.hostname);
  if (!host || isIP(host) !== 0 || host === 'localhost' || host.endsWith('.localhost')) {
    return checked;
  }
  let addresses;
  try {
    addresses = await lookup(host, { all: true, verbatim: true });
  } catch {
    throw new Error(`Could not resolve browser host "${host}".`);
  }
  const list = Array.isArray(addresses) ? addresses : [addresses];
  let resolvedAny = false;
  let resolvedLoopback = false;
  for (const entry of list) {
    const addr = typeof entry === 'string' ? entry : entry?.address;
    if (!addr) continue;
    resolvedAny = true;
    assertIpAllowed(addr, parsed, { hostPort, forbiddenPorts, loopbackPolicy });
    if (classifyIpAddress(addr).isLoopback) resolvedLoopback = true;
  }
  if (!resolvedAny) {
    throw new Error(`Could not resolve browser host "${host}".`);
  }
  return { ...checked, isLoopback: checked.isLoopback || resolvedLoopback };
}

function parseConnectAuthority(rawAuthority) {
  const target = String(rawAuthority ?? '').trim();
  const v6Match = /^\[([^\]]+)\]:(\d+)$/.exec(target);
  let rawHost;
  let portStr;
  if (v6Match) {
    rawHost = v6Match[1];
    portStr = v6Match[2];
  } else {
    const lastColon = target.lastIndexOf(':');
    if (lastColon <= 0) return null;
    rawHost = target.slice(0, lastColon);
    portStr = target.slice(lastColon + 1);
  }
  const port = Number(portStr);
  const host = normalizeHostname(rawHost);
  if (!host || !Number.isInteger(port) || port < 1 || port > 65535) return null;
  return { host, port };
}

function connectPinnedSocket(ips, port, timeoutMs = 8_000) {
  return new Promise((resolvePromise, rejectPromise) => {
    let idx = 0;
    let lastErr = new Error('Could not connect to upstream host.');
    const tryNext = () => {
      if (idx >= ips.length) {
        rejectPromise(lastErr);
        return;
      }
      const pinnedIp = ips[idx++];
      const sock = netConnect({ host: pinnedIp, port });
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        lastErr = new Error(`Upstream connection timed out (${pinnedIp}:${port}).`);
        sock.destroy();
        tryNext();
      }, timeoutMs);
      sock.once('connect', () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolvePromise(sock);
      });
      sock.once('error', err => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        lastErr = err;
        sock.destroy();
        tryNext();
      });
    };
    tryNext();
  });
}

/**
 * Per-session local HTTP/CONNECT forward proxy bound to 127.0.0.1 that resolves DNS once,
 * validates every returned A/AAAA record with `assertIpAllowed`, and connects upstream
 * directly to the pinned IP address so Chromium cannot bypass validation via DNS rebinding.
 */
export async function createPinnedProxyServer({
  getPolicy,
  lookup = dnsLookup,
  onBlocked = () => {},
  connectTimeoutMs = 8_000,
}) {
  const activeSockets = new Set();

  async function resolveAndValidate(rawHost, parsedUrl) {
    const policy = getPolicy();
    const host = normalizeHostname(rawHost);
    if (!host) throw new Error('Invalid proxy target host.');
    if (BLOCKED_HOSTS.has(host)) {
      throw new Error('Access to cloud metadata addresses is blocked.');
    }
    if (isIP(host) !== 0) {
      assertIpAllowed(host, parsedUrl, policy);
      return [host];
    }
    if (host === 'localhost' || host.endsWith('.localhost')) {
      assertLoopbackPortAllowed(parsedUrl, policy);
      let addresses = [];
      try {
        const res = await lookup(host, { all: true, verbatim: true });
        addresses = (Array.isArray(res) ? res : [res])
          .map(entry => (typeof entry === 'string' ? entry : entry?.address))
          .filter(Boolean);
      } catch {
        addresses = ['127.0.0.1'];
      }
      if (!addresses.length) addresses = ['127.0.0.1'];
      for (const addr of addresses) assertIpAllowed(addr, parsedUrl, policy);
      return addresses;
    }
    let addresses;
    try {
      addresses = await lookup(host, { all: true, verbatim: true });
    } catch {
      throw new Error(`Could not resolve browser host "${host}".`);
    }
    const ips = (Array.isArray(addresses) ? addresses : [addresses])
      .map(entry => (typeof entry === 'string' ? entry : entry?.address))
      .filter(Boolean);
    if (!ips.length) {
      throw new Error(`Could not resolve browser host "${host}".`);
    }
    for (const addr of ips) {
      assertIpAllowed(addr, parsedUrl, policy);
    }
    return ips;
  }

  const server = createHttpServer((clientReq, clientRes) => {
    let upstreamSocket = null;
    let upstreamReq = null;
    let upstreamRes = null;
    let clientClosed = false;

    const cleanupHttp = () => {
      if (upstreamReq && !upstreamReq.destroyed) {
        try { upstreamReq.destroy(); } catch {}
      }
      if (upstreamRes && !upstreamRes.destroyed) {
        try { upstreamRes.destroy(); } catch {}
      }
      if (upstreamSocket && !upstreamSocket.destroyed) {
        try { upstreamSocket.destroy(); } catch {}
      }
    };

    const safeSendHttpError = (statusCode, message) => {
      if (clientClosed || clientRes.destroyed || clientRes.writableEnded) return;
      try {
        if (!clientRes.headersSent && clientRes.writable) {
          clientRes.writeHead(statusCode, { 'content-type': 'text/plain', connection: 'close' });
        }
        if (clientRes.writable && !clientRes.writableEnded) {
          clientRes.end(message);
        }
      } catch {
        try {
          if (!clientRes.destroyed) clientRes.destroy();
        } catch {}
      }
    };

    clientReq.on('error', () => {
      clientClosed = true;
      cleanupHttp();
    });
    clientRes.on('error', () => {
      clientClosed = true;
      cleanupHttp();
    });
    clientReq.on('aborted', () => {
      clientClosed = true;
      cleanupHttp();
    });
    clientRes.on('close', () => {
      if (!clientRes.writableEnded) {
        clientClosed = true;
        cleanupHttp();
      }
    });

    void (async () => {
      try {
        let parsed;
        try {
          parsed = new URL(clientReq.url ?? '');
        } catch {
          safeSendHttpError(400, 'Bad proxy request');
          return;
        }
        if (parsed.protocol !== 'http:') {
          safeSendHttpError(403, 'Unsupported proxy protocol');
          return;
        }
        const port = Number(parsed.port || 80);
        let pinnedIps;
        try {
          pinnedIps = await resolveAndValidate(parsed.hostname, parsed);
        } catch (err) {
          onBlocked(parsed.href, err?.message || 'Navigation to blocked address was denied.');
          safeSendHttpError(403, err?.message || 'Blocked by visual browser proxy');
          return;
        }
        if (clientClosed || clientRes.destroyed || clientRes.writableEnded) return;

        let connectedSocket;
        try {
          connectedSocket = await connectPinnedSocket(pinnedIps, port, connectTimeoutMs);
        } catch (err) {
          safeSendHttpError(502, err?.message || 'Upstream connection failed');
          return;
        }
        if (clientClosed || clientRes.destroyed || clientRes.writableEnded) {
          connectedSocket.destroy();
          return;
        }
        upstreamSocket = connectedSocket;
        activeSockets.add(upstreamSocket);
        upstreamSocket.once('close', () => activeSockets.delete(upstreamSocket));

        const headers = {};
        for (const [k, v] of Object.entries(clientReq.headers)) {
          const lower = k.toLowerCase();
          if (lower === 'proxy-connection' || lower === 'proxy-authorization' || lower === 'proxy-authenticate') continue;
          headers[k] = v;
        }
        headers.host = parsed.host;

        upstreamReq = httpRequest({
          method: clientReq.method,
          path: `${parsed.pathname}${parsed.search}`,
          headers,
          createConnection: () => upstreamSocket,
        }, res => {
          upstreamRes = res;
          upstreamRes.on('error', () => {
            safeSendHttpError(502, '');
            cleanupHttp();
          });
          if (clientClosed || clientRes.destroyed || clientRes.writableEnded) {
            upstreamRes.destroy();
            return;
          }
          try {
            if (!clientRes.headersSent && clientRes.writable) {
              clientRes.writeHead(upstreamRes.statusCode ?? 502, upstreamRes.headers);
            }
            if (clientRes.writable && !clientRes.writableEnded) {
              upstreamRes.pipe(clientRes);
            } else {
              upstreamRes.destroy();
            }
          } catch {
            cleanupHttp();
            try {
              if (!clientRes.destroyed) clientRes.destroy();
            } catch {}
          }
        });

        upstreamReq.on('error', () => {
          safeSendHttpError(502, '');
          cleanupHttp();
        });
        if (clientClosed || clientReq.destroyed || clientRes.destroyed) {
          cleanupHttp();
          return;
        }
        clientReq.pipe(upstreamReq);
      } catch {
        safeSendHttpError(502, 'Proxy error');
        cleanupHttp();
      }
    })();
  });

  server.on('connection', sock => {
    activeSockets.add(sock);
    sock.once('close', () => activeSockets.delete(sock));
  });

  server.on('connect', (clientReq, clientSocket, head) => {
    activeSockets.add(clientSocket);
    let upstreamSocket = null;
    let closed = false;

    const teardown = () => {
      closed = true;
      activeSockets.delete(clientSocket);
      if (upstreamSocket) {
        activeSockets.delete(upstreamSocket);
        if (!upstreamSocket.destroyed) {
          try { upstreamSocket.destroy(); } catch {}
        }
      }
      if (!clientSocket.destroyed) {
        try { clientSocket.destroy(); } catch {}
      }
    };

    const safeEndConnect = (payload) => {
      if (closed || clientSocket.destroyed || !clientSocket.writable) return;
      try {
        clientSocket.end(payload);
      } catch {
        teardown();
      }
    };

    clientSocket.on('error', teardown);
    clientSocket.once('close', teardown);

    void (async () => {
      try {
        const authority = parseConnectAuthority(clientReq.url);
        if (!authority) {
          safeEndConnect('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
          return;
        }
        const hostFormatted = authority.host.includes(':') ? `[${authority.host}]` : authority.host;
        let syntheticUrl;
        try {
          syntheticUrl = new URL(`https://${hostFormatted}:${authority.port}/`);
        } catch {
          safeEndConnect('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
          return;
        }
        let pinnedIps;
        try {
          pinnedIps = await resolveAndValidate(authority.host, syntheticUrl);
        } catch (err) {
          onBlocked(syntheticUrl.href, err?.message || 'Navigation to blocked address was denied.');
          safeEndConnect('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
          return;
        }
        if (closed || clientSocket.destroyed || !clientSocket.writable) return;

        let connectedSocket;
        try {
          connectedSocket = await connectPinnedSocket(pinnedIps, authority.port, connectTimeoutMs);
        } catch {
          safeEndConnect('HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n');
          return;
        }
        if (closed || clientSocket.destroyed || !clientSocket.writable) {
          connectedSocket.destroy();
          return;
        }
        upstreamSocket = connectedSocket;
        activeSockets.add(upstreamSocket);
        upstreamSocket.once('close', () => activeSockets.delete(upstreamSocket));
        upstreamSocket.on('error', teardown);

        clientSocket.write('HTTP/1.1 200 Connection Established\r\n\r\n');
        if (head && head.length) upstreamSocket.write(head);
        upstreamSocket.pipe(clientSocket);
        clientSocket.pipe(upstreamSocket);
      } catch {
        if (upstreamSocket && !upstreamSocket.destroyed) {
          try { upstreamSocket.destroy(); } catch {}
        }
        if (!closed && !clientSocket.destroyed && clientSocket.writable) {
          safeEndConnect('HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n');
        } else {
          teardown();
        }
      }
    })();
  });

  await new Promise((resolvePromise, rejectPromise) => {
    server.once('error', rejectPromise);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', rejectPromise);
      resolvePromise();
    });
  });

  const addr = server.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return {
    port,
    close() {
      for (const sock of activeSockets) {
        try { sock.destroy(); } catch {}
      }
      activeSockets.clear();
      return new Promise(resolvePromise => {
        try { server.close(() => resolvePromise()); } catch { resolvePromise(); }
      });
    },
  };
}

class CdpConnection {
  constructor(ws) {
    this.ws = ws;
    this.seq = 0;
    this.pending = new Map();
    this.events = new Map();
    this.closed = false;

    ws.onMessage(raw => {
      let msg;
      try { msg = JSON.parse(raw); } catch { return; }
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(msg.error.message || 'CDP command failed'));
        else entry.resolve(msg.result ?? {});
        return;
      }
      if (msg.method) {
        const list = this.events.get(msg.method);
        if (list) for (const fn of list) { try { fn(msg.params ?? {}); } catch {} }
      }
    });

    ws.onClose(() => {
      this.closed = true;
      for (const p of this.pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error('Browser connection closed.'));
      }
      this.pending.clear();
    });
  }

  send(method, params = {}, timeoutMs = 20_000) {
    if (this.closed) return Promise.reject(new Error('Browser connection closed.'));
    const id = ++this.seq;
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Browser action timed out (${method}).`));
      }, timeoutMs);
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  call(method, params = {}, timeoutMs = 20_000) {
    return this.send(method, params, timeoutMs);
  }

  on(method, fn) {
    const list = this.events.get(method) ?? [];
    list.push(fn);
    this.events.set(method, list);
  }

  close() {
    this.closed = true;
    this.ws.close();
  }
}

function keySpec(key) {
  const map = {
    Enter: { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' },
    Tab: { key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 },
    Escape: { key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 },
    Backspace: { key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 },
    Delete: { key: 'Delete', code: 'Delete', windowsVirtualKeyCode: 46 },
    ArrowDown: { key: 'ArrowDown', code: 'ArrowDown', windowsVirtualKeyCode: 40 },
    ArrowUp: { key: 'ArrowUp', code: 'ArrowUp', windowsVirtualKeyCode: 38 },
    ArrowLeft: { key: 'ArrowLeft', code: 'ArrowLeft', windowsVirtualKeyCode: 37 },
    ArrowRight: { key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 },
    PageDown: { key: 'PageDown', code: 'PageDown', windowsVirtualKeyCode: 34 },
    PageUp: { key: 'PageUp', code: 'PageUp', windowsVirtualKeyCode: 33 },
    Space: { key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ' },
  };
  return map[key] ?? { key: String(key), code: String(key), windowsVirtualKeyCode: String(key).toUpperCase().charCodeAt(0) || 0 };
}

function isWithinRoot(candidate, root) {
  const c = process.platform === 'win32' ? candidate.toLowerCase() : candidate;
  const r = process.platform === 'win32' ? root.toLowerCase() : root;
  const prefix = r.endsWith(sep) ? r : r + sep;
  return c === r || c.startsWith(prefix);
}

function normalizeBlockedPath(p) {
  const s = String(p ?? '').replace(/\\/g, '/').toLowerCase();
  if (s === '/') return '/';
  return s.replace(/\/+$/, '');
}

export function findBlockedFolderMatch(absPath, blockedFolders = []) {
  if (!Array.isArray(blockedFolders) || !blockedFolders.length) return null;
  const norm = normalizeBlockedPath(absPath);
  for (const entry of blockedFolders) {
    const rawForms = Array.isArray(entry?.forms)
      ? entry.forms
      : typeof entry === 'string'
        ? [entry]
        : entry?.path
          ? [entry.path]
          : [];
    const forms = new Set(rawForms);
    const canonicalSource = typeof entry === 'string' ? entry : (entry?.path || entry?.shown || null);
    if (canonicalSource) {
      try { forms.add(realpathSync(canonicalSource)); } catch { /* folder may not exist yet */ }
    }
    for (const f of forms) {
      const b = normalizeBlockedPath(f);
      if (b && (b === '/' || norm === b || norm.startsWith(b + '/'))) {
        return typeof entry === 'string' ? entry : (entry?.shown || entry?.path || f);
      }
    }
  }
  return null;
}

export function validateWorkspaceHtmlWriteTarget({ workspacePath, filePath, blockedFolders = [] }) {
  const rawPath = String(filePath ?? '').trim();
  if (!rawPath || rawPath.includes('\0') || /[\\/]$/.test(rawPath)) {
    throw new Error('Invalid HTML file path.');
  }
  const root = realpathSync(workspacePath);
  const full = resolve(root, rawPath);
  if (full === root || !isWithinRoot(full, root)) {
    throw new Error('HTML file path must stay inside the workspace.');
  }
  const base = basename(full);
  if (!base || base === '.' || base === '..' || !/\.html?$/i.test(extname(base))) {
    throw new Error('Only .html and .htm files can be written by browser_update_html.');
  }
  const parent = dirname(full);
  let realParent;
  try {
    realParent = realpathSync(parent);
  } catch (err) {
    if (err?.code === 'ENOENT') {
      throw new Error(`Parent directory does not exist for HTML file: ${rawPath}`);
    }
    throw err;
  }
  if (!statSync(realParent).isDirectory()) {
    throw new Error(`Parent path is not a directory: ${rawPath}`);
  }
  if (!isWithinRoot(realParent, root)) {
    throw new Error('HTML file parent directory resolves outside the workspace.');
  }
  const target = join(realParent, base);
  if (target === root || !isWithinRoot(target, root)) {
    throw new Error('HTML file target resolves outside the workspace.');
  }
  const blocked = findBlockedFolderMatch(target, blockedFolders) || findBlockedFolderMatch(full, blockedFolders);
  if (blocked) {
    throw new Error(`Refusing to write inside blocked folder: ${blocked}`);
  }
  let st = null;
  try {
    st = lstatSync(target);
  } catch (err) {
    if (err?.code !== 'ENOENT') throw err;
  }
  if (st) {
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to write to symbolic link: ${rawPath}`);
    }
    if (!st.isFile()) {
      throw new Error(`Refusing to write to non-regular file: ${rawPath}`);
    }
  }
  return { root, realParent, target, relative: rawPath };
}

export function writeWorkspaceHtmlFile({ workspacePath, filePath, content, blockedFolders = [] }) {
  const { target, relative } = validateWorkspaceHtmlWriteTarget({ workspacePath, filePath, blockedFolders });
  const noFollowFlag = typeof constants.O_NOFOLLOW === 'number' ? constants.O_NOFOLLOW : 0;
  const flags = constants.O_WRONLY | constants.O_CREAT | constants.O_TRUNC | noFollowFlag;
  let fd;
  try {
    fd = openSync(target, flags, 0o666);
  } catch (err) {
    if (err?.code === 'ELOOP' || err?.code === 'EMLINK') {
      throw new Error(`Refusing to follow symbolic link when writing: ${relative}`);
    }
    throw err;
  }
  try {
    if (!fstatSync(fd).isFile()) {
      throw new Error(`Refusing to write to non-regular file: ${relative}`);
    }
    writeFileSync(fd, content, 'utf8');
  } finally {
    closeSync(fd);
  }
  return { target, relative };
}

export function createVisualBrowserManager({
  hostPort = () => 8787,
  forbiddenPorts = () => [],
  blockedFolders = () => [],
  publish = () => {},
  findBrowserImpl = findBrowser,
  searcher = createDuckDuckGoSearch(),
  lookupImpl = dnsLookup,
  proxyConnectTimeoutMs = 8_000,
  animationDelayMs = 560,
  maxSessions = MAX_SESSIONS,
  screencastIdleMs = SCREENCAST_IDLE_MS,
  sweepOnInit = true,
} = {}) {
  if (sweepOnInit) {
    void sweepTempDirsAsync().catch(() => { /* best effort */ });
  }
  /** @type {Map<string, any>} */
  const sessions = new Map();
  /** @type {Map<string, { sessionId: string, html: string, title: string }>} */
  const stagePages = new Map();
  /** @type {Map<string, Promise<void>>} */
  const closingBySession = new Map();
  /** @type {Set<Promise<void>>} */
  const inFlightCloses = new Set();

  function publicView(sess, includeFrame = true) {
    return {
      sessionId: sess.sessionId,
      active: sess.active,
      status: sess.status,
      url: sess.url,
      displayUrl: sess.displayUrl,
      title: sess.title,
      isLocalStage: sess.isLocalStage,
      stageHtml: sess.isLocalStage ? sess.stageHtml : null,
      viewport: sess.viewport,
      cursor: sess.cursor,
      highlight: sess.highlight,
      steps: sess.steps.slice(-12),
      consoleErrors: sess.consoleErrors.slice(-6),
      updatedAt: sess.updatedAt,
      ...(includeFrame && sess.frame ? { frame: sess.frame } : {}),
    };
  }

  function emit(sess, includeFrame = true) {
    sess.updatedAt = Date.now();
    publish(publicView(sess, includeFrame));
  }

  function touchIdle(sess) {
    if (sess.idleTimer) clearTimeout(sess.idleTimer);
    sess.idleTimer = null;
    if (sess.closed) return;
    sess.idleTimer = setTimeout(() => { void closeSession(sess.sessionId); }, IDLE_TTL_MS);
    sess.idleTimer.unref?.();
  }

  function armScreencastIdle(sess) {
    if (sess.screencastTimer) clearTimeout(sess.screencastTimer);
    sess.screencastTimer = null;
    if (sess.closed || !sess.active || !sess.cdp || sess.cdp.closed) return;
    if (!(screencastIdleMs > 0)) return;
    sess.screencastTimer = setTimeout(() => {
      sess.screencastTimer = null;
      if (sess.closed || !sess.active || !sess.cdp || sess.cdp.closed || !sess.screencastActive) return;
      sess.screencastActive = false;
      sess.cdp.send('Page.stopScreencast', {}, 2000).catch(() => {});
    }, screencastIdleMs);
    sess.screencastTimer.unref?.();
  }

  async function ensureScreencast(sess, signal = null) {
    if (sess.closed || !sess.active || !sess.cdp || sess.cdp.closed || signal?.aborted) return;
    if (!sess.screencastActive) {
      sess.screencastActive = true;
      const startPromise = sess.cdp.send('Page.startScreencast', {
        format: 'jpeg',
        quality: 74,
        maxWidth: 1280,
        maxHeight: 900,
        everyNthFrame: 1,
      }, 4000).catch(() => { sess.screencastActive = false; });
      if (signal) {
        await new Promise(resolvePromise => {
          if (signal.aborted || sess.closed) { resolvePromise(); return; }
          const onAbort = () => resolvePromise();
          signal.addEventListener('abort', onAbort, { once: true });
          startPromise.finally(() => {
            signal.removeEventListener('abort', onAbort);
            resolvePromise();
          });
        });
      } else {
        await startPromise;
      }
    }
    if (sess.closed || !sess.active || !sess.cdp || sess.cdp.closed || signal?.aborted) {
      sess.screencastActive = false;
      return;
    }
    armScreencastIdle(sess);
  }

  async function teardownSessionResources(sess) {
    if (sess.screencastTimer) {
      clearTimeout(sess.screencastTimer);
      sess.screencastTimer = null;
    }
    sess.screencastActive = false;
    const cdp = sess.cdp;
    const proxyServer = sess.proxyServer;
    const proc = sess.proc;
    const profileDir = sess.profileDir;
    sess.cdp = null;
    sess.proxyServer = null;
    sess.proc = null;
    sess.profileDir = null;

    if (cdp && !cdp.closed) {
      try { await cdp.call('Browser.close', {}, 400); } catch {}
    }
    try { cdp?.close(); } catch {}
    if (proxyServer) {
      try { await proxyServer.close(); } catch {}
    }
    if (proc) {
      const pid = proc.pid;
      try { proc.kill(); } catch {}
      if (process.platform === 'win32' && Number.isInteger(pid) && pid > 0 && proc.exitCode === null) {
        let alive = false;
        try { process.kill(pid, 0); alive = true; } catch { alive = false; }
        if (alive) {
          await killWindowsProcessTree(pid);
        }
      }
    }
    if (profileDir) {
      const removeProfile = () => fsRm(profileDir, { recursive: true, force: true }).catch(() => {});
      await removeProfile();
      setTimeout(() => { void removeProfile(); }, 800).unref?.();
      setTimeout(() => { void removeProfile(); }, 3000).unref?.();
    }
  }

  function addStep(sess, kind, label, detail = '') {
    sess.steps.push({ id: randomUUID().slice(0, 8), at: Date.now(), kind, label, ...(detail ? { detail } : {}) });
    if (sess.steps.length > 24) sess.steps.shift();
  }

  async function spawnCdpSession(sess, signal = null) {
    const assertNotAborted = () => {
      if (signal?.aborted || sess.closed) throw createAbortError();
    };

    assertNotAborted();
    if (sess.cdp || sess.proxyServer || sess.proc || sess.profileDir) {
      await teardownSessionResources(sess);
    }
    assertNotAborted();

    const found = findBrowserImpl();
    if (!found.found || !found.path) {
      throw new Error('No Chrome, Microsoft Edge, or Chromium browser was found on this computer.');
    }
    assertNotAborted();

    try {
      const proxyServer = await createPinnedProxyServer({
        getPolicy: () => ({
          hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
          forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
          loopbackPolicy: sess.loopbackPolicy ?? 'all-non-forbidden',
        }),
        lookup: lookupImpl,
        connectTimeoutMs: proxyConnectTimeoutMs,
        onBlocked: (url, message) => {
          const navBase = String(sess.url ?? '').split('#')[0];
          if (!sess.lastBlockedNavigation && url && navBase && (url === navBase || url.startsWith(navBase))) {
            sess.lastBlockedNavigation = { url, message };
          }
        },
      });
      sess.proxyServer = proxyServer;
      assertNotAborted();

      const profileDir = mkdtempSync(join(tmpdir(), 'strata-vbrowser-'));
      sess.profileDir = profileDir;
      assertNotAborted();

      const args = [
        '--headless=new',
        '--remote-debugging-port=0',
        `--user-data-dir=${profileDir}`,
        `--window-size=${sess.viewport.width},${sess.viewport.height}`,
        `--proxy-server=http://127.0.0.1:${proxyServer.port}`,
        '--proxy-bypass-list=<-loopback>',
        '--no-first-run',
        '--no-default-browser-check',
        // macOS: the first navigation starts Chrome's network service, which asks the login Keychain for "Chrome Safe Storage" to encrypt cookies. On a Mac with no
        // unlocked Keychain session (GitHub's runner) that wait never ends, and for a person it is a password prompt for a throw-away profile. The mock keychain
        // ends both; other systems ignore the switch.
        '--use-mock-keychain',
        '--disable-background-networking',
        '--disable-sync',
        '--disable-extensions',
        '--disable-default-apps',
        '--disable-popup-blocking',
        '--mute-audio',
        '--hide-scrollbars',
        '--disable-gpu-sandbox',
        'about:blank',
      ];
      const proc = spawn(found.path, args, { env: externalEnvironment(), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });   // #9349: the environment the AppImage was started from (its LD_LIBRARY_PATH breaks the system browser)
      sess.proc = proc;
      sess.browserLog = '';                                  // the end of what the browser printed: said with a navigation that timed out
      // (Chrome's own updater prints its verbose lines on the same stream; they say nothing about a stuck page and used to fill the whole 2000 characters)
      proc.stderr.on('data', chunk => {
        const lines = chunk.toString('utf8').split(/\r?\n/).filter(l => !/chrome\/updater\//.test(l));
        sess.browserLog = (sess.browserLog + lines.join('\n') + '\n').slice(-2000);
      });
      assertNotAborted();

      const browserWsUrl = await new Promise((resolvePromise, rejectPromise) => {
        let stderr = '', settled = false;
        const finish = (fn, value) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          clearInterval(poll);
          proc.stderr.off('data', onData);
          proc.off('error', onError);
          proc.off('exit', onExit);
          signal?.removeEventListener('abort', onAbort);
          fn(value);
        };
        const onAbort = () => finish(rejectPromise, createAbortError());
        if (signal?.aborted || sess.closed) {
          onAbort();
          return;
        }
        const timer = setTimeout(() => finish(rejectPromise, new Error(`${found.name} did not open its DevTools port in time.`)), 15_000);
        const onData = chunk => {
          stderr += chunk.toString('utf8');
          const m = stderr.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/[^\r\n]+)/i);
          if (m) finish(resolvePromise, m[1].trim());
        };
        const onError = err => finish(rejectPromise, err);
        const onExit = code => {
          if (code === 0) return;                          /* a hand-over, not a failure: the port file or the timeout decides */
          finish(rejectPromise, new Error(`${found.name} exited early (code ${code}).`));
        };
        /* A browser with a pending update (Chrome or Edge that was updated while it kept running) hands the start over to a new process and the first one
         * exits with code 0, so its stderr never says "DevTools listening". The browser always writes DevToolsActivePort into its profile folder: read that too. */
        const poll = setInterval(() => { const url = readDevToolsPortFile(profileDir); if (url) finish(resolvePromise, url); }, 100);
        proc.stderr.on('data', onData);
        proc.once('error', onError);
        proc.once('exit', onExit);
        signal?.addEventListener('abort', onAbort, { once: true });
      });

      assertNotAborted();

      const cdpOrigin = new URL(browserWsUrl).origin.replace(/^ws:/i, 'http:');
      let pageWsUrl = null;
      for (let attempt = 0; attempt < 20; attempt++) {
        assertNotAborted();
        try {
          const res = await fetch(`${cdpOrigin}/json/list`, { signal: combineAbortSignal(signal, 2500) });
          if (res.ok) {
            const targets = await res.json();
            const page = Array.isArray(targets) ? targets.find(t => t.type === 'page' && t.webSocketDebuggerUrl) : null;
            if (page) { pageWsUrl = page.webSocketDebuggerUrl; break; }
          }
        } catch {
          if (signal?.aborted || sess.closed) throw createAbortError();
          /* wait for target */
        }
        await sleepAbortable(120, signal);
      }
      assertNotAborted();
      if (!pageWsUrl) {
        const res = await fetch(`${cdpOrigin}/json/new?about:blank`, { method: 'PUT', signal: combineAbortSignal(signal, 3000) });
        if (!res.ok) {
          throw new Error(`Failed to create browser page target (HTTP ${res.status}).`);
        }
        const created = await res.json();
        pageWsUrl = created?.webSocketDebuggerUrl;
        if (!pageWsUrl) {
          throw new Error('Browser did not return a page WebSocket URL.');
        }
      }

      assertNotAborted();
      const ws = await connectWebSocket(pageWsUrl, signal);
      const cdp = new CdpConnection(ws);
      sess.cdp = cdp;
      assertNotAborted();

      const sendStartup = (method, params = {}, timeoutMs = 20_000) => {
        assertNotAborted();
        if (!signal) return cdp.send(method, params, timeoutMs);
        return new Promise((resolvePromise, rejectPromise) => {
          const onAbort = () => rejectPromise(createAbortError());
          if (signal.aborted || sess.closed) {
            onAbort();
            return;
          }
          signal.addEventListener('abort', onAbort, { once: true });
          cdp.send(method, params, timeoutMs).then(
            val => { signal.removeEventListener('abort', onAbort); resolvePromise(val); },
            err => { signal.removeEventListener('abort', onAbort); rejectPromise(err); },
          );
        });
      };

      await sendStartup('Page.enable');
      await sendStartup('Runtime.enable');
      await sendStartup('DOM.enable');

      cdp.on('Fetch.requestPaused', params => {
        const requestId = params?.requestId;
        if (!requestId || sess.closed || cdp.closed) return;
        const reqUrl = String(params?.request?.url ?? '');
        void (async () => {
          try {
            if (reqUrl && reqUrl !== 'about:blank' && !reqUrl.startsWith('data:') && !reqUrl.startsWith('blob:')) {
              await validateBrowserTargetWithDns(reqUrl, {
                hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
                forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
                workspacePath: sess.workspacePath ?? null,
                loopbackPolicy: sess.loopbackPolicy ?? 'all-non-forbidden',
                blockedFolders: typeof blockedFolders === 'function' ? blockedFolders() : blockedFolders,
                lookup: lookupImpl,
              });
            }
            if (!sess.closed && !cdp.closed) {
              await cdp.send('Fetch.continueRequest', { requestId }).catch(() => {});
            }
          } catch (err) {
            if (params?.resourceType === 'Document') {
              sess.lastBlockedNavigation = {
                url: reqUrl,
                message: err?.message || 'Navigation to blocked address was denied.',
              };
            }
            if (!sess.closed && !cdp.closed) {
              await cdp.send('Fetch.failRequest', { requestId, errorReason: 'AccessDenied' }).catch(() => {});
            }
          }
        })();
      });
      await sendStartup('Fetch.enable', { patterns: [{ urlPattern: '*', requestStage: 'Request' }] });

      await sendStartup('Emulation.setDeviceMetricsOverride', {
        width: sess.viewport.width,
        height: sess.viewport.height,
        deviceScaleFactor: 1,
        mobile: sess.viewport.preset !== 'desktop',
      });

      cdp.on('Runtime.consoleAPICalled', params => {
        if (sess.closed || cdp.closed) return;
        if (params.type === 'error') {
          const text = (params.args ?? []).map(a => a.value ?? a.description ?? '').filter(Boolean).join(' ').slice(0, 220);
          if (text) {
            sess.consoleErrors.push(text);
            if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
          }
        }
      });
      cdp.on('Runtime.exceptionThrown', params => {
        if (sess.closed || cdp.closed) return;
        const desc = params.exceptionDetails?.exception?.description || params.exceptionDetails?.text || '';
        if (desc) {
          sess.consoleErrors.push(String(desc).split('\n')[0].slice(0, 220));
          if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
        }
      });
      cdp.on('Page.screencastFrame', params => {
        if (sess.closed || !sess.active || cdp.closed) return;
        if (params.sessionId !== undefined) {
          cdp.send('Page.screencastFrameAck', { sessionId: params.sessionId }).catch(() => {});
        }
        if (params.data) {
          const now = Date.now();
          sess.frame = `data:image/jpeg;base64,${params.data}`;
          if (now - (sess.lastFrameEmitAt ?? 0) >= 90) {
            sess.lastFrameEmitAt = now;
            emit(sess, true);
          }
        }
      });

      assertNotAborted();
      await ensureScreencast(sess, signal);
      assertNotAborted();
    } catch (err) {
      await teardownSessionResources(sess);
      throw err;
    }
  }

  async function ensureSession(sessionId) {
    const id = String(sessionId || 'default');
    let sess = sessions.get(id);
    if (!sess) {
      while (sessions.size >= maxSessions) {
        const oldest = [...sessions.values()].sort((a, b) => a.updatedAt - b.updatedAt)[0];
        if (!oldest) break;
        await closeSession(oldest.sessionId);
      }
      sess = sessions.get(id);
    }
    if (!sess) {
      const stageToken = randomBytes(16).toString('hex');
      sess = {
        sessionId: id,
        stageToken,
        active: true,
        closed: false,
        status: 'browsing',
        url: 'about:blank',
        displayUrl: '',
        title: 'Live Browser',
        isLocalStage: false,
        stageHtml: null,
        viewport: { ...VIEWPORT_PRESETS.desktop },
        cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
        highlight: null,
        frame: null,
        steps: [],
        consoleErrors: [],
        updatedAt: Date.now(),
        lastFrameEmitAt: 0,
        cdp: null,
        proc: null,
        proxyServer: null,
        profileDir: null,
        idleTimer: null,
        screencastTimer: null,
        screencastActive: false,
        starting: null,
        startAbort: null,
        workspacePath: null,
        loopbackPolicy: 'all-non-forbidden',
        lastBlockedNavigation: null,
      };
      sessions.set(id, sess);
    }
    if (sess.closed) {
      throw createAbortError('Browser session was closed.');
    }
    sess.active = true;
    touchIdle(sess);
    if (!sess.cdp || sess.cdp.closed) {
      if (!sess.starting) {
        const startAbort = new AbortController();
        sess.startAbort = startAbort;
        const startPromise = spawnCdpSession(sess, startAbort.signal)
          .catch(err => {
            if (!sess.cdp || sess.cdp.closed) {
              if (sess.idleTimer) { clearTimeout(sess.idleTimer); sess.idleTimer = null; }
              if (sess.screencastTimer) { clearTimeout(sess.screencastTimer); sess.screencastTimer = null; }
              if (sessions.get(id) === sess) sessions.delete(id);
              stagePages.delete(sess.stageToken);
              sess.active = false;
              sess.closed = true;
            }
            throw err;
          })
          .finally(() => {
            if (sess.starting === startPromise) sess.starting = null;
            if (sess.startAbort === startAbort) sess.startAbort = null;
          });
        sess.starting = startPromise;
      }
      await sess.starting;
      if (sess.closed || sessions.get(id) !== sess || !sess.cdp || sess.cdp.closed) {
        throw createAbortError('Browser session was closed during startup.');
      }
    } else {
      await ensureScreencast(sess);
    }
    return sess;
  }

  async function captureFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return null;
    try {
      const shot = await sess.cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 78 }, 8000);
      if (shot?.data) {
        sess.frame = `data:image/jpeg;base64,${shot.data}`;
        sess.lastFrameEmitAt = Date.now();
        return sess.frame;
      }
    } catch { /* ignore transient navigation frame miss */ }
    return sess.frame;
  }

  async function captureLlmFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return sess.frame;
    try {
      const vw = Math.max(320, sess.viewport?.width || 1280);
      const vh = Math.max(320, sess.viewport?.height || 800);
      const scale = vw > 800 ? Math.round((800 / vw) * 100) / 100 : 1;
      const shot = await sess.cdp.send('Page.captureScreenshot', {
        format: 'jpeg',
        quality: 62,
        clip: { x: 0, y: 0, width: vw, height: vh, scale },
      }, 6000);
      if (shot?.data) return `data:image/jpeg;base64,${shot.data}`;
    } catch { /* fall back to standard frame */ }
    return sess.frame;
  }

  async function evaluate(sess, expression) {
    const res = await sess.cdp.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res?.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || 'Script evaluation error in browser.');
    }
    return res?.result?.value;
  }

  async function takeSnapshot(sess) {
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    if (snap) {
      sess.title = snap.title || sess.title;
      if (!sess.isLocalStage) {
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
    }
    await captureFrame(sess);
    emit(sess, true);
    return snap;
  }

  async function navigate(sess, url) {
    const first = !sess.navigated;
    sess.lastBlockedNavigation = null;
    try {
      const navRes = await sess.cdp.send('Page.navigate', { url }, first ? FIRST_NAVIGATE_TIMEOUT_MS : 20_000);
      sess.navigated = true;
      if (navRes?.errorText === 'net::ERR_ACCESS_DENIED' || sess.lastBlockedNavigation) {
        const reason = sess.lastBlockedNavigation?.message || 'Navigation to a blocked target was denied.';
        sess.lastBlockedNavigation = null;
        throw new Error(reason);
      }
    } catch (err) {
      const said = String(sess.browserLog || '').split(/\r?\n/).map(x => x.trim()).filter(x => x && !/DevTools listening/i.test(x)).slice(-4).join(' | ').slice(-400);
      if (said && /timed out/i.test(String(err?.message))) err.message += ` The browser said: ${said}`;
      throw err;
    }
  }

  async function waitForLoad(sess, timeoutMs = 8000) {
    const start = Date.now();
    await sleep(180);
    while (Date.now() - start < timeoutMs) {
      try {
        const state = await evaluate(sess, 'document.readyState');
        if (state === 'complete' || state === 'interactive') break;
      } catch { /* navigation in flight */ }
      await sleep(140);
    }
    await sleep(220);
  }

  async function resolveTarget(sess, { ref, x, y }) {
    if (ref) {
      const info = await evaluate(sess, resolveRefExpression(ref));
      if (!info) throw new Error(`Element @${String(ref).replace(/^@/, '')} is no longer on the page. Call browser_snapshot to refresh refs.`);
      return info;
    }
    if (typeof x === 'number' && typeof y === 'number') {
      return {
        ref: null,
        tag: 'point',
        type: '',
        label: `(${Math.round(x)}, ${Math.round(y)})`,
        rect: { x: Math.round(x - 14), y: Math.round(y - 14), width: 28, height: 28 },
        center: { x: Math.round(x), y: Math.round(y) },
      };
    }
    throw new Error('Provide either an element `ref` (e.g. "e2") from browser_snapshot or `x` and `y` coordinates.');
  }

  async function glideCursor(sess, target, actionLabel, tone = 'inspect') {
    const cx = Math.max(4, Math.min(sess.viewport.width - 4, target.center.x));
    const cy = Math.max(4, Math.min(sess.viewport.height - 4, target.center.y));
    const dist = sess.cursor.visible ? Math.hypot(cx - sess.cursor.x, cy - sess.cursor.y) : 0;
    if (!sess.cursor.visible || dist < 56) {
      const startX = Math.max(24, Math.min(sess.viewport.width - 24, cx > sess.viewport.width * 0.5 ? cx - 140 : cx + 140));
      const startY = Math.max(24, Math.min(sess.viewport.height - 24, cy > sess.viewport.height * 0.35 ? cy - 95 : cy + 95));
      sess.cursor = { ...sess.cursor, x: startX, y: startY, visible: true, label: null, clicking: false };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 130));
    }
    sess.cursor = {
      ...sess.cursor,
      x: cx,
      y: cy,
      visible: true,
      label: actionLabel,
      clicking: false,
    };
    sess.highlight = target.rect ? { ...target.rect, label: actionLabel, tone } : null;
    emit(sess, false);
    await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx, y: cy, button: 'none' }).catch(() => {});
    if (animationDelayMs > 0) await sleep(animationDelayMs);
    return { cx, cy };
  }

  function stageUrlFor(sess, title = 'Design Preview') {
    const port = Number(typeof hostPort === 'function' ? hostPort() : hostPort);
    return `http://127.0.0.1:${port}/api/visual-browser/stage/${sess.stageToken}?t=${Date.now()}#${encodeURIComponent(title)}`;
  }

  async function scanLoadedPage(sess, snap, label = 'Reading page') {
    const vw = sess.viewport.width || 1280;
    const vh = sess.viewport.height || 800;
    await captureFrame(sess);
    sess.cursor = {
      ...sess.cursor,
      x: Math.round(vw * 0.16),
      y: Math.round(vh * 0.14),
      visible: true,
      label,
      clicking: false,
    };
    emit(sess, true);
    if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 140));

    const visibleEls = Array.isArray(snap?.elements)
      ? snap.elements.filter(e => e.inViewport && e.rect?.width > 8 && e.rect?.height > 8)
      : [];
    const waypoints = [];
    waypoints.push({ x: Math.round(vw * 0.42), y: Math.round(vh * 0.25), label });
    const secondary = visibleEls.length >= 2 ? visibleEls[1] : null;
    if (secondary?.rect) {
      waypoints.push({
        x: Math.round(secondary.rect.x + Math.min(secondary.rect.width, 160) / 2),
        y: Math.round(secondary.rect.y + Math.min(secondary.rect.height, 44) / 2),
        label,
      });
    }
    for (const wp of waypoints) {
      sess.cursor = {
        ...sess.cursor,
        x: Math.max(16, Math.min(vw - 16, wp.x)),
        y: Math.max(16, Math.min(vh - 16, wp.y)),
        visible: true,
        label: wp.label,
        clicking: false,
      };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 340));
    }
  }

  async function openStageHtml(sess, { html, title = 'HTML Preview', filePath = null, stepLabel = 'Loaded HTML preview' }) {
    stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html: String(html), title });
    sess.isLocalStage = true;
    sess.loopbackPolicy = 'stage-only';
    sess.stageHtml = String(html);
    sess.displayUrl = filePath ? String(filePath) : `${title}.html`;
    sess.title = title;
    sess.status = 'browsing';
    sess.consoleErrors = [];
    sess.highlight = null;
    const url = stageUrlFor(sess, title);
    sess.url = url;
    addStep(sess, 'open', stepLabel, sess.displayUrl);
    emit(sess, false);
    await navigate(sess, url);
    await waitForLoad(sess, 6000);
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    await scanLoadedPage(sess, snap, `Viewing ${title}`);
    return snap;
  }

  async function closeSession(sessionId) {
    const id = String(sessionId);
    const sess = sessions.get(id);
    if (!sess) {
      const pendingClose = closingBySession.get(id);
      if (pendingClose) await pendingClose;
      return;
    }

    sess.closed = true;
    sessions.delete(id);
    stagePages.delete(sess.stageToken);
    if (sess.idleTimer) {
      clearTimeout(sess.idleTimer);
      sess.idleTimer = null;
    }
    if (sess.screencastTimer) {
      clearTimeout(sess.screencastTimer);
      sess.screencastTimer = null;
    }
    sess.screencastActive = false;
    sess.active = false;
    sess.status = 'idle';
    sess.highlight = null;
    sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
    const starting = sess.starting;
    try { sess.startAbort?.abort(); } catch {}

    const closePromise = (async () => {
      if (starting) {
        await starting.catch(() => {});
      }
      await teardownSessionResources(sess);
      emit(sess, false);
    })();

    inFlightCloses.add(closePromise);
    closingBySession.set(id, closePromise);
    closePromise.finally(() => {
      inFlightCloses.delete(closePromise);
      if (closingBySession.get(id) === closePromise) {
        closingBySession.delete(id);
      }
    });

    await closePromise;
  }

  return {
    available() {
      return findBrowserImpl();
    },

    getStagePage(stageToken) {
      return stagePages.get(String(stageToken)) ?? null;
    },

    getState(sessionId) {
      const sess = sessions.get(String(sessionId));
      return sess ? publicView(sess, true) : null;
    },

    async close(sessionId) {
      if (sessionId) await closeSession(sessionId);
      else await Promise.allSettled([...[...sessions.keys()].map(id => closeSession(id)), ...inFlightCloses]);
    },

    async search(sessionId, { query, maxResults = 8 }, signal) {
      const q = String(query ?? '').trim();
      if (!q) throw new Error('Provide a search query.');
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      addStep(sess, 'search', `Searching "${q.slice(0, 48)}"`);
      emit(sess, false);
      const found = await searcher.search({ query: q, maxResults }, signal);
      const sources = found.sources ?? [];
      const html = renderSearchResultsHtml(q, sources);
      stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html, title: `${q} — Search` });
      sess.isLocalStage = false;
      sess.loopbackPolicy = 'stage-only';
      sess.stageHtml = null;
      sess.displayUrl = `search://${q}`;
      sess.title = `${q} — Web Search`;
      sess.consoleErrors = [];
      await navigate(sess, stageUrlFor(sess, q));
      await waitForLoad(sess, 4000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      await scanLoadedPage(sess, snap, `Results for "${q.slice(0, 28)}"`);
      return {
        query: q,
        sources,
        snapshot: snap,
        text: formatSnapshotForModel(snap, sess.consoleErrors),
      };
    },

    async open(sessionId, { url, html, title, workspacePath = null, blockedFolders: callBlockedFolders = null }) {
      const activeBlockedFolders = callBlockedFolders != null
        ? callBlockedFolders
        : (typeof blockedFolders === 'function' ? blockedFolders() : blockedFolders);
      if (typeof html === 'string' && html.trim()) {
        const sess = await ensureSession(sessionId);
        sess.workspacePath = workspacePath;
        const snap = await openStageHtml(sess, { html, title: title || 'HTML Design', stepLabel: `Opened ${title || 'HTML preview'}` });
        return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
      }
      const raw = String(url ?? '').trim();
      if (workspacePath && raw && !/^https?:\/\//i.test(raw)) {
        const root = realpathSync(workspacePath);
        const candidate = resolve(root, raw);
        if (existsSync(candidate)) {
          const real = realpathSync(candidate);
          if ((real === root || real.startsWith(root + sep)) && /\.html?$/i.test(extname(real))) {
            const blocked = findBlockedFolderMatch(real, activeBlockedFolders) || findBlockedFolderMatch(candidate, activeBlockedFolders);
            if (blocked) {
              throw new Error(`Browser access inside blocked folder is blocked: ${blocked}`);
            }
            const sess = await ensureSession(sessionId);
            sess.workspacePath = workspacePath;
            const fileHtml = readFileSync(real, 'utf8');
            const snap = await openStageHtml(sess, { html: fileHtml, title: title || raw, filePath: raw, stepLabel: `Opened ${raw}` });
            return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
          }
        }
      }
      const checked = await validateBrowserTargetWithDns(raw, {
        hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
        forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
        workspacePath,
        blockedFolders: activeBlockedFolders,
        lookup: lookupImpl,
      });
      const sess = await ensureSession(sessionId);
      sess.workspacePath = workspacePath;
      sess.isLocalStage = false;
      sess.loopbackPolicy = checked.isLoopback ? 'all-non-forbidden' : 'none';
      sess.stageHtml = null;
      sess.url = checked.url;
      sess.displayUrl = checked.displayUrl;
      sess.status = 'browsing';
      sess.consoleErrors = [];
      sess.highlight = null;
      addStep(sess, 'open', `Opening ${checked.displayUrl.slice(0, 60)}`);
      emit(sess, false);
      await navigate(sess, checked.url);
      await waitForLoad(sess, 9000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      if (snap) {
        sess.title = snap.title || sess.title;
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
      await scanLoadedPage(sess, snap, 'Reading page');
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async snapshot(sessionId) {
      const sess = await ensureSession(sessionId);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors), frame: sess.frame };
    },

    async hover(sessionId, { ref, x, y }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      const target = await resolveTarget(sess, { ref, x, y });
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'hover', `Checking ${desc}`);
      await glideCursor(sess, target, `Checking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async click(sessionId, { ref, x, y, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref, x, y });
      if (mode === 'plan' && (target.tag === 'button' || target.type === 'submit') && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks submitting external buttons or forms.');
      }
      const prevUrl = sess.url;
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'click', `Clicking ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Clicking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      sess.cursor = { ...sess.cursor, clicking: true, clickSeq: (sess.cursor.clickSeq ?? 0) + 1 };
      emit(sess, false);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sleep(90);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (animationDelayMs > 50) await sleep(Math.min(animationDelayMs, 260));
      sess.cursor = { ...sess.cursor, clicking: false };
      await waitForLoad(sess, 4500);
      const snap = await takeSnapshot(sess);
      if (snap?.url && snap.url !== prevUrl && !sess.isLocalStage) {
        sess.highlight = null;
        await scanLoadedPage(sess, snap, null);
      }
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async type(sessionId, { ref, text, submit = false, clear = true, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      if (mode === 'plan' && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks typing into external web forms.');
      }
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref });
      if (target.type === 'password') {
        throw new Error('Typing into password fields is blocked for safety.');
      }
      const desc = target.label ? `"${target.label.slice(0, 28)}"` : `@${target.ref}`;
      addStep(sess, 'type', `Typing into ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Typing in ${desc}`, 'inspect');
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (clear && target.ref) {
        await evaluate(sess, `(() => {
          const el = document.querySelector('[data-strata-ref="${target.ref}"]');
          if (el && ('value' in el)) { el.focus(); el.value = ''; el.dispatchEvent(new Event('input', { bubbles: true })); }
        })()`);
      }
      await sess.cdp.send('Input.insertText', { text: String(text ?? '') });
      if (submit) {
        const enter = keySpec('Enter');
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...enter });
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...enter });
        await waitForLoad(sess, 5000);
      } else {
        await sleep(160);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async press(sessionId, { key }) {
      const sess = await ensureSession(sessionId);
      const spec = keySpec(key);
      if (/^(PageDown|PageUp|ArrowDown|ArrowUp|Home|End| )$/i.test(spec.key)) {
        sess.highlight = null;
      }
      addStep(sess, 'press', `Pressing ${spec.key}`);
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...spec });
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...spec });
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async scroll(sessionId, { direction = 'down', amount = 520, ref = null }) {
      const sess = await ensureSession(sessionId);
      if (ref) {
        const target = await resolveTarget(sess, { ref });
        addStep(sess, 'scroll', `Scrolling to @${target.ref}`);
        await glideCursor(sess, target, `Scrolled to @${target.ref}`, 'inspect');
      } else {
        sess.highlight = null;
        const dy = direction === 'up' ? -Math.abs(amount) : direction === 'top' ? -999999 : direction === 'bottom' ? 999999 : Math.abs(amount);
        addStep(sess, 'scroll', `Scrolling ${direction}`);
        await evaluate(sess, `window.scrollBy({ top: ${Number(dy)}, behavior: 'instant' })`);
        await sleep(200);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async setViewport(sessionId, { preset = 'desktop', width, height }) {
      const sess = await ensureSession(sessionId);
      const base = VIEWPORT_PRESETS[preset] ?? VIEWPORT_PRESETS.desktop;
      const w = Number.isInteger(width) && width >= 320 && width <= 1920 ? width : base.width;
      const h = Number.isInteger(height) && height >= 320 && height <= 1600 ? height : base.height;
      sess.viewport = { width: w, height: h, preset: VIEWPORT_PRESETS[preset] ? preset : 'custom' };
      addStep(sess, 'viewport', `Viewport ${w}×${h} (${sess.viewport.preset})`);
      await sess.cdp.send('Emulation.setDeviceMetricsOverride', {
        width: w,
        height: h,
        deviceScaleFactor: 1,
        mobile: preset === 'mobile' || preset === 'tablet' || w < 768,
      });
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async inspectDesign(sessionId) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      addStep(sess, 'inspect', `Auditing layout & contrast (${sess.viewport.width}×${sess.viewport.height})`);
      emit(sess, false);
      await evaluate(sess, SNAPSHOT_EXPRESSION);
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      const sweepTargets = [
        ...(audit?.issues ?? []).slice(0, 3).map(i => ({
          label: i.kind === 'low-contrast' ? 'Contrast issue' : i.kind === 'horizontal-overflow' ? 'Overflow detected' : 'Checking issue',
          tone: 'warn',
          rect: i.rect,
        })),
        ...(audit?.regions ?? []).slice(0, 3).map(r => ({
          label: `Checking ${r.label.toLowerCase()}`,
          tone: 'inspect',
          rect: r.rect,
        })),
      ].slice(0, 4);

      for (const item of sweepTargets) {
        if (!item.rect) continue;
        const center = {
          x: Math.round(item.rect.x + item.rect.width / 2),
          y: Math.round(item.rect.y + Math.min(item.rect.height, 140) / 2),
        };
        await glideCursor(sess, { rect: item.rect, center }, item.label, item.tone);
      }

      sess.highlight = audit?.issues?.[0]?.rect
        ? { ...audit.issues[0].rect, label: audit.issues[0].summary.slice(0, 48), tone: 'warn' }
        : { x: 16, y: 16, width: sess.viewport.width - 32, height: Math.min(80, sess.viewport.height - 32), label: 'Visual audit passed', tone: 'ok' };

      await captureFrame(sess);
      const llmFrame = await captureLlmFrame(sess);
      emit(sess, true);
      return {
        audit,
        frame: sess.frame,
        llmFrame,
        text: formatDesignAuditForModel(audit, sess.consoleErrors),
      };
    },

    async updateHtml(sessionId, { html, title = 'Improved Design', filePath = null, workspacePath = null, mode = 'manual', blockedFolders: callBlockedFolders = null }) {
      const content = String(html ?? '');
      if (!content.trim()) throw new Error('Provide the updated HTML content.');
      const requestedFilePath = filePath == null ? '' : String(filePath).trim();
      const activeBlockedFolders = callBlockedFolders != null
        ? callBlockedFolders
        : (typeof blockedFolders === 'function' ? blockedFolders() : blockedFolders);
      if (requestedFilePath && workspacePath && mode !== 'plan') {
        validateWorkspaceHtmlWriteTarget({
          workspacePath,
          filePath: requestedFilePath,
          blockedFolders: activeBlockedFolders,
        });
      }
      const sess = await ensureSession(sessionId);
      sess.status = 'updating';
      let savedRelative = null;
      if (requestedFilePath && workspacePath && mode !== 'plan') {
        const written = writeWorkspaceHtmlFile({
          workspacePath,
          filePath: requestedFilePath,
          content,
          blockedFolders: activeBlockedFolders,
        });
        savedRelative = written.relative;
      }
      const snap = await openStageHtml(sess, {
        html: content,
        title,
        filePath: savedRelative,
        stepLabel: `Updated ${savedRelative || title}`,
      });
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      await captureFrame(sess);
      emit(sess, true);
      return {
        snapshot: snap,
        audit,
        savedFile: savedRelative,
        frame: sess.frame,
        text: [
          `Live HTML updated in sidebar (${title}${savedRelative ? ` -> ${savedRelative}` : ''}).`,
          formatDesignAuditForModel(audit, sess.consoleErrors),
          '',
          formatSnapshotForModel(snap, sess.consoleErrors),
        ].join('\n'),
      };
    },
  };
}
