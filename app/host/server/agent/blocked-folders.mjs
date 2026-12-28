/**
 * Blocked folders (#5737, Settings -> Tools): the folders the assistant may not touch, in any mode, until the person removes them. The
 * approval gate (plugins/strata-gate.mjs blockedFolderIn) refuses every tool call whose arguments name a path inside one. This module
 * checks what the person enters and works out, once per folder, the spellings that reach the same place, so `D:\Private`,
 * `d:/private/`, `D:\PRIVAT~1`, `%USERPROFILE%\Secret`, `~/Secret` and `/mnt/d/private` are all caught.
 */
import { spawnSync } from 'node:child_process';
import { realpathSync } from 'node:fs';
import { homedir } from 'node:os';
import { resolve } from 'node:path';
import { utf8Script } from '../powershell-utf8.mjs';
import { pathForm } from './plugins/strata-gate.mjs';

export const MAX_BLOCKED = 50;

const SHORT_NAME_SCRIPT = utf8Script('(New-Object -ComObject Scripting.FileSystemObject).GetFolder($env:STRATA_SHORT_PATH).ShortPath');

/** A folder or drive as the person typed it, cleaned, or an error in plain words. Only full paths: a drive (D:), a folder on one, a
 * network share (\\server\share) or, off Windows, a path from /. */
export function checkFolder(raw, platform = process.platform) {
  let s = String(raw ?? '').trim().replace(/^"(.*)"$/, '$1').trim();
  if (!s || s.length > 1000 || /[\0\r\n]/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
  if (platform === 'win32') {
    if (/^[A-Za-z]:$/.test(s)) s += '\\';
    if (!/^[A-Za-z]:[\\/]/.test(s) && !/^\\\\[^\\]+\\[^\\]+/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
    if (/["<>|?*\x00-\x1f]/.test(s)) return { error: 'Enter the full path of a folder or a drive, for example D:\\Private or D:' };
    s = s.replace(/\//g, '\\');
    if (s.length > 3) s = s.replace(/\\+$/, '');
    return { folder: s[0].toUpperCase() + s.slice(1) };
  }
  if (!s.startsWith('/')) return { error: 'Enter the full path of a folder, for example /home/you/private' };
  return { folder: s.length > 1 ? s.replace(/\/+$/, '') : s };
}

/** The Windows short (8.3) name of a folder that exists, or null. */
export function shortName(folder, { spawn = spawnSync } = {}) {
  try {
    const r = spawn(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-Command', SHORT_NAME_SCRIPT],
      {
        encoding: 'utf8',
        windowsHide: true,
        shell: false,
        timeout: 5000,
        env: { ...process.env, STRATA_SHORT_PATH: folder },
      },
    );
    if (r?.status !== 0) return null;
    const out = (r.stdout ?? '').trim().split(/\r?\n/).pop();
    return out && /^[A-Za-z]:\\/.test(out) ? out : null;
  } catch { return null; }
}

/** Every spelling the gate compares (pathForm: lower case, forward slashes, no trailing slash except a drive's). */
export function blockedForms(folders, { platform = process.platform, home = homedir(), realpath = p => realpathSync.native(p), short = shortName } = {}) {
  return (folders ?? []).map(folder => {
    const names = new Set([folder]);
    try { names.add(realpath(folder)); } catch { /* not there (yet): its own name still counts */ }
    if (platform === 'win32') { const s = short(folder); if (s) names.add(s); }
    const forms = new Set();
    for (const name of names) {
      const f = pathForm(name).replace(/(.)\/+$/, '$1');
      const drive = /^([a-z]):(\/.*)?$/.exec(f);
      if (drive && !drive[2]) { forms.add(`${drive[1]}:`); forms.add(`/mnt/${drive[1]}`); continue; }   // a whole drive
      forms.add(f);
      if (drive) { forms.add(`/mnt/${drive[1]}${drive[2]}`); forms.add(`/${drive[1]}${drive[2]}`); }
      const h = pathForm(home).replace(/\/+$/, '');
      if (h && (f === h || f.startsWith(`${h}/`))) {
        const rest = f.slice(h.length);
        for (const prefix of ['~', '%userprofile%', '$env:userprofile', '$home', '${env:userprofile}']) forms.add(prefix + rest);
      }
    }
    return { shown: folder, forms: [...forms].filter(Boolean) };
  });
}

/** Normalize a path for blocked-folder comparison (lower case, forward slashes, no trailing slash except `/`). */
export function normalizeBlockedPath(p) {
  if (typeof p !== 'string' || !p.trim()) return '';
  return pathForm(p.trim()).replace(/(.)\/+$/, '$1');
}

function isAbsoluteLike(p) {
  return p.startsWith('/') || /^[A-Za-z]:(?:[\\/]|$)/.test(p) || /^\\\\/.test(p);
}

/**
 * Compile a fast matcher for `blockedForms(...)` entries or raw folder path strings.
 * Returns `(targetPath, { includeContaining = false, resolveRealpath = true } = {}) => string | null`
 * yielding the matched blocked folder's `shown` label or `null`.
 */
export function createBlockedFolderMatcher(blockedEntries = [], { realpath = p => realpathSync(p) } = {}) {
  if (!Array.isArray(blockedEntries) || !blockedEntries.length) return () => null;
  const compiled = [];
  const seen = new Set();
  const addForm = (shown, rawForm) => {
    const base = normalizeBlockedPath(rawForm);
    if (!base) return;
    const key = `${shown}\0${base}`;
    if (seen.has(key)) return;
    seen.add(key);
    compiled.push({ shown, base, prefix: base === '/' ? '/' : `${base}/` });
  };
  for (const entry of blockedEntries) {
    if (typeof entry === 'string') {
      for (const item of blockedForms([entry], { realpath })) {
        for (const f of item.forms) addForm(item.shown, f);
      }
      continue;
    }
    if (entry && typeof entry === 'object') {
      const shown = String(entry.shown ?? entry.path ?? entry.forms?.[0] ?? '');
      const forms = Array.isArray(entry.forms) ? entry.forms : (entry.path ? [entry.path] : (entry.shown ? [entry.shown] : []));
      for (const f of forms) {
        addForm(shown || String(f), f);
        if (typeof f === 'string' && isAbsoluteLike(f)) {
          try {
            const real = realpath(f);
            if (real) addForm(shown || String(f), real);
          } catch { /* folder may not exist */ }
        }
      }
    }
  }
  if (!compiled.length) return () => null;
  return function match(targetPath, { includeContaining = false, resolveRealpath = true } = {}) {
    const raw = String(targetPath ?? '').trim();
    if (!raw) return null;
    const candidates = new Set();
    if (isAbsoluteLike(raw)) {
      const rawNorm = normalizeBlockedPath(raw);
      if (rawNorm) candidates.add(rawNorm);
    }
    const resolved = resolve(raw);
    const resolvedNorm = normalizeBlockedPath(resolved);
    if (resolvedNorm) candidates.add(resolvedNorm);
    if (resolveRealpath) {
      try {
        const real = realpath(resolved);
        const realNorm = normalizeBlockedPath(real);
        if (realNorm) candidates.add(realNorm);
      } catch { /* fall back to resolved */ }
    }
    for (const cand of candidates) {
      const candPrefix = cand === '/' ? '/' : `${cand}/`;
      for (let i = 0; i < compiled.length; i++) {
        const { shown, base, prefix } = compiled[i];
        if (cand === base || cand.startsWith(prefix)) return shown;
        if (includeContaining && base.startsWith(candPrefix)) return shown;
      }
    }
    return null;
  };
}

/** Check whether `targetPath` (or its realpath) matches a blocked folder, optionally also rejecting parents of blocked folders. */
export function matchBlockedFolder(targetPath, blockedEntries = [], options = {}) {
  return createBlockedFolderMatcher(blockedEntries, options)(targetPath, options);
}