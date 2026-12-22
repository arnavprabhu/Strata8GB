/**
 * Copy a folder tree without fs.cpSync.
 *
 * #8466: with the Node 24.12 that ships in the app, `fs.cpSync(dir, dest, { recursive: true })` ends the whole process with a native fast-fail
 * (exit code 0xC0000409, no message, no JavaScript error) on Windows when the path of the source contains a non-Latin character anywhere
 * (a Chinese folder name, or a Windows user name in Chinese). Adding a workspace skill from such a folder killed the host, and the page said
 * "not connected to the engine". A copy written with readdir / mkdir / copyFile does not touch that code and behaves the same for the callers.
 */
import { copyFileSync, existsSync, lstatSync, mkdirSync, readdirSync, realpathSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';

const DEFAULT_MAX_DEPTH = 64;

function isInsideRoot(root, candidate, { allowRoot = false } = {}) {
  const rel = relative(root, candidate);
  if (rel === '') return allowRoot;
  return rel !== '..' && !rel.startsWith('..' + sep) && !isAbsolute(rel);
}

/**
 * `copyTree(from, to, { force, filter, maxDepth })`: the same arguments the callers gave cpSync. `force` (default true) overwrites a file that is there;
 * `filter(src, dest)` returns false to leave one entry (and what is under it) out. Symbolic links are skipped (matching `copySkillExtras`) so external
 * targets are never copied, preserved, or dereferenced, and directory traversal guards against cycles and unbounded depth.
 */
export function copyTree(from, to, { force = true, filter = null, maxDepth = DEFAULT_MAX_DEPTH } = {}) {
  if (filter && !filter(from, to)) return;
  const rootPath = resolve(from);
  const rootInfo = lstatSync(rootPath);
  if (rootInfo.isSymbolicLink()) return;
  const canonicalRoot = realpathSync(rootPath);
  const visited = new Set();
  walk(from, to, { force, filter, maxDepth, canonicalRoot, visited, depth: 0, isRoot: true });
}

function walk(from, to, ctx) {
  if (!ctx.isRoot && ctx.filter && !ctx.filter(from, to)) return;
  let info;
  try { info = lstatSync(ctx.isRoot ? resolve(from) : from); } catch { return; }
  if (info.isSymbolicLink()) return;

  let realCurrent;
  try { realCurrent = realpathSync(from); } catch { return; }
  if (!isInsideRoot(ctx.canonicalRoot, realCurrent, { allowRoot: ctx.isRoot })) return;

  if (info.isDirectory()) {
    if (ctx.depth > ctx.maxDepth) return;
    const dirKey = info.ino ? `${info.dev}:${info.ino}` : null;
    if (ctx.visited.has(realCurrent) || (dirKey && ctx.visited.has(dirKey))) return;
    ctx.visited.add(realCurrent);
    if (dirKey) ctx.visited.add(dirKey);

    mkdirSync(to, { recursive: true });
    for (const name of readdirSync(from)) {
      walk(join(from, name), join(to, name), { ...ctx, depth: ctx.depth + 1, isRoot: false });
    }
    return;
  }

  if (!info.isFile()) return;
  mkdirSync(dirname(to), { recursive: true });
  if (!ctx.force && existsSync(to)) return;
  copyFileSync(from, to);
}
