/**
 * Strata Cognitive Memory Store (Tier 2 Episodic & Procedural Memory).
 *
 * Backed by Node's built-in `node:sqlite` (WAL + FTS5 BM25) with 256-dim L2-normalized Int8
 * semantic feature-hashed embeddings, Reciprocal Rank Fusion (RRF), file-citation staleness
 * verification, deduplication, and post-turn procedural/episodic auto-consolidation.
 */
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { Worker } from 'node:worker_threads';
import { isInside } from './chat-files.mjs';

const WORKER_URL = new URL('./cognitive-memory-worker.mjs', import.meta.url);
const CLOSE_TIMEOUT_MS = 5000;

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_MEMORIES_PER_SCOPE = 500;
const VALID_SCOPES = new Set(['workspace', 'global']);
const VALID_KINDS = new Set(['convention', 'architecture', 'decision', 'bugfix', 'preference', 'fact']);

/** Domain concept groups so semantic paraphrases map onto shared latent dimensions alongside n-grams. */
const SYNONYM_CONCEPTS = [
  ['error', 'err', 'exception', 'failure', 'fault', 'code', 'prefix'],
  ['convention', 'rule', 'standard', 'style', 'naming', 'policy', 'must', 'always'],
  ['cache', 'lru', 'ttl', 'expire', 'expiry', 'evict', 'eviction', 'stale'],
  ['test', 'spec', 'verify', 'check', 'assert', 'fuzz', 'invariant', 'pytest'],
  ['auth', 'token', 'key', 'secret', 'bearer', 'permission', 'credential'],
  ['memory', 'remember', 'recall', 'persist', 'session', 'history', 'context'],
  ['review', 'audit', 'inspect', 'bug', 'defect', 'leak', 'boundary'],
  ['build', 'compile', 'bundle', 'package', 'deploy', 'release'],
  ['database', 'sqlite', 'sql', 'query', 'index', 'schema', 'table'],
  ['ui', 'sidebar', 'modal', 'button', 'header', 'theme', 'dark', 'light', 'css'],
];

const CONCEPT_LOOKUP = new Map();
SYNONYM_CONCEPTS.forEach((group, idx) => {
  for (const word of group) CONCEPT_LOOKUP.set(word, `concept:${idx}`);
});

export function normalizeWorkspaceKey(workspacePath) {
  if (!workspacePath || typeof workspacePath !== 'string' || !workspacePath.trim()) return '';
  const resolved = resolve(workspacePath.trim()).replace(/\\/g, '/').replace(/\/+$/, '');
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function tokenize(text) {
  return String(text ?? '')
    .toLowerCase()
    .match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
}

function lightStem(word) {
  if (word.length <= 4) return word;
  return word
    .replace(/(?:ing|tion|sion|ment|ness|able|ible)$/u, '')
    .replace(/(?:ies)$/u, 'y')
    .replace(/(?:es|ed|s)$/u, '');
}

function hashFeature(feature, seed = 0) {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < feature.length; i++) {
    h ^= feature.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/**
 * Deterministic 256-dim L2-normalized Int8 semantic embedding combining words, stems,
 * word bigrams, character 4-grams (for identifiers like `ERR_STRATA_KV_` / `ttl_lru`),
 * and domain concept clusters.
 */
export function embedTextInt8(text) {
  const accum = new Float32Array(VECTOR_DIM);
  const words = tokenize(text);
  const add = (feat, weight) => {
    const h1 = hashFeature(feat, 17);
    const h2 = hashFeature(feat, 131);
    const idx = h1 % VECTOR_DIM;
    const sign = (h2 & 1) === 0 ? 1 : -1;
    accum[idx] += sign * weight;
  };

  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    add(`w:${w}`, 2.0);
    const stem = lightStem(w);
    if (stem !== w) add(`s:${stem}`, 1.4);
    const concept = CONCEPT_LOOKUP.get(w) ?? CONCEPT_LOOKUP.get(stem);
    if (concept) add(concept, 1.8);
    if (i + 1 < words.length) add(`bi:${stem}_${lightStem(words[i + 1])}`, 1.2);
    if (w.length >= 4) {
      for (let j = 0; j <= Math.min(w.length - 4, 20); j++) {
        add(`g:${w.slice(j, j + 4)}`, 0.55);
      }
    }
  }

  let normSq = 0;
  for (let i = 0; i < VECTOR_DIM; i++) normSq += accum[i] * accum[i];
  const out = new Int8Array(VECTOR_DIM);
  if (normSq <= 1e-9) return out;
  const invNorm = 127 / Math.sqrt(normSq);
  for (let i = 0; i < VECTOR_DIM; i++) {
    out[i] = Math.max(-127, Math.min(127, Math.round(accum[i] * invNorm)));
  }
  return out;
}

export function cosineInt8(a, b) {
  if (!a || !b || a.length !== VECTOR_DIM || b.length !== VECTOR_DIM) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < VECTOR_DIM; i++) {
    const va = a[i], vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / Math.sqrt(na * nb);
}

function toFtsQuery(query) {
  const terms = [...new Set(tokenize(query).map(t => t.replace(/[^a-z0-9_]/gi, '')).filter(t => t.length >= 2))].slice(0, 16);
  if (!terms.length) return '';
  return terms.map(t => `"${t}"*`).join(' OR ');
}

const MAX_HASH_BYTES = 262144;
const PRIORITY_KIND = { convention: 0, preference: 1, architecture: 2, decision: 3, bugfix: 4, fact: 5 };

function normalizePathCheck(p) {
  return String(p ?? '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
}

function tryRealpath(p) {
  if (typeof p !== 'string' || !p.trim()) return null;
  try {
    return realpathSync(p);
  } catch {
    return null;
  }
}

function compileBlockedFolderMatcher(blockedFolders = []) {
  if (!Array.isArray(blockedFolders) || !blockedFolders.length) return null;
  const seen = new Set();
  const entries = [];
  for (const entry of blockedFolders) {
    const forms = Array.isArray(entry?.forms)
      ? entry.forms
      : typeof entry === 'string'
        ? [entry]
        : entry?.path
          ? [entry.path]
          : entry?.shown
            ? [entry.shown]
            : [];
    for (const f of forms) {
      const b = normalizePathCheck(f);
      if (b && !seen.has(b)) {
        seen.add(b);
        entries.push({ base: b, prefix: `${b}/` });
      }
      const realBlocked = tryRealpath(f);
      if (realBlocked) {
        const rb = normalizePathCheck(realBlocked);
        if (rb && !seen.has(rb)) {
          seen.add(rb);
          entries.push({ base: rb, prefix: `${rb}/` });
        }
      }
    }
  }
  if (!entries.length) return null;
  const matchesAny = norm => {
    if (!norm) return false;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (norm === e.base || norm.startsWith(e.prefix)) return true;
    }
    return false;
  };
  const isBlockedLexical = absPath => matchesAny(normalizePathCheck(absPath));
  const isBlockedCanonical = absPath => {
    const lexicalNorm = normalizePathCheck(absPath);
    if (matchesAny(lexicalNorm)) return true;
    const realTarget = tryRealpath(resolve(String(absPath ?? '')));
    if (realTarget) {
      const realNorm = normalizePathCheck(realTarget);
      if (realNorm && realNorm !== lexicalNorm && matchesAny(realNorm)) return true;
    }
    return false;
  };
  isBlockedCanonical.lexical = isBlockedLexical;
  isBlockedCanonical.matchesNorm = matchesAny;
  return isBlockedCanonical;
}

/**
 * Resolve a cited file path and verify it stays canonically inside `workspacePath`
 * and outside any configured `blockedFolders`. Returns the canonical path (or the
 * canonicalized missing path when a legitimate in-workspace file was deleted) or `null`
 * if the path is disallowed or cannot be verified inside the workspace.
 */
function resolveAllowedCitationPath(rawPath, workspacePath, blockedMatcher = null, resolvedWorkspace = null) {
  const raw = String(rawPath ?? '').trim();
  if (!raw) return null;
  const ws = typeof workspacePath === 'string' ? workspacePath.trim() : '';
  if (!ws) return null;

  const lexicalWorkspace = resolvedWorkspace?.lexical ?? resolve(ws);
  const realWorkspace = resolvedWorkspace?.real ?? tryRealpath(lexicalWorkspace);
  if (!realWorkspace) return null;

  const candidate = isAbsolute(raw) ? resolve(raw) : resolve(lexicalWorkspace, raw);
  if (blockedMatcher?.lexical(candidate)) return null;

  const realTarget = tryRealpath(candidate);
  if (realTarget) {
    if (!isInside(realWorkspace, realTarget)) return null;
    if (blockedMatcher?.matchesNorm(normalizePathCheck(realTarget))) return null;
    return realTarget;
  }

  // Reject broken symlinks so links pointing outside the workspace or into blocked folders
  // cannot act as deletion oracles when their targets are removed.
  try {
    if (lstatSync(candidate).isSymbolicLink()) return null;
  } catch { /* ENOENT or inaccessible */ }

  // For deleted/missing files, canonicalize the nearest existing ancestor directory and
  // verify both the ancestor and reconstructed path stay inside the workspace and unblocked.
  const missingParts = [];
  let current = candidate;
  while (true) {
    const parent = dirname(current);
    if (parent === current) return null;
    missingParts.unshift(basename(current));
    current = parent;
    const realParent = tryRealpath(current);
    if (realParent) {
      if (!isInside(realWorkspace, realParent)) return null;
      const resolvedMissing = resolve(realParent, ...missingParts);
      if (!isInside(realWorkspace, resolvedMissing)) return null;
      if (blockedMatcher?.matchesNorm(normalizePathCheck(realParent))) return null;
      if (blockedMatcher?.matchesNorm(normalizePathCheck(resolvedMissing))) return null;
      return resolvedMissing;
    }
  }
}

function snapshotFileCitation(filePath, workspacePath, io = {}, blockedMatcher = null, resolvedWorkspace = null) {
  const raw = String(filePath ?? '').trim();
  if (!raw) return null;
  const full = resolveAllowedCitationPath(raw, workspacePath, blockedMatcher, resolvedWorkspace);
  if (!full) return { path: raw, mtimeMs: null, size: null, hash: null };
  const statFn = io.statSyncImpl ?? statSync;
  const readFn = io.readFileSyncImpl ?? readFileSync;
  const hashFn = io.createHashImpl ?? createHash;
  try {
    const st = statFn(full);
    if (!st.isFile()) return { path: raw, mtimeMs: null, size: null, hash: null };
    const hash = st.size <= MAX_HASH_BYTES
      ? hashFn('sha256').update(readFn(full)).digest('hex').slice(0, 16)
      : null;
    return { path: raw, mtimeMs: Math.round(st.mtimeMs), size: st.size, hash };
  } catch {
    return { path: raw, mtimeMs: null, size: null, hash: null };
  }
}

export function verifyCitations(citedFiles, workspacePath, { fileCache = null, blockedFolders = [], blockedMatcher = null, statSyncImpl = statSync, readFileSyncImpl = readFileSync, createHashImpl = createHash } = {}) {
  if (!Array.isArray(citedFiles) || !citedFiles.length) return { stale: false, staleFiles: [] };
  const ws = typeof workspacePath === 'string' ? workspacePath.trim() : '';
  if (!ws) return { stale: false, staleFiles: [] };
  const lexicalWorkspace = resolve(ws);
  const realWorkspace = tryRealpath(lexicalWorkspace);
  if (!realWorkspace) return { stale: false, staleFiles: [] };
  const resolvedWorkspace = { lexical: lexicalWorkspace, real: realWorkspace };
  const matcher = blockedMatcher ?? compileBlockedFolderMatcher(blockedFolders);
  const cache = fileCache ?? new Map();
  const staleFiles = [];
  for (const cite of citedFiles) {
    if (!cite?.path) continue;
    const full = resolveAllowedCitationPath(cite.path, ws, matcher, resolvedWorkspace);
    if (!full) continue;

    let entry = cache.get(full);
    if (!entry) {
      try {
        const st = statSyncImpl(full);
        entry = st.isFile()
          ? { exists: true, isFile: true, mtimeMs: Math.round(st.mtimeMs), size: st.size, hash: undefined, hashError: false }
          : { exists: true, isFile: false };
      } catch (err) {
        entry = err?.code === 'ENOENT' ? { exists: false } : { unreadable: true };
      }
      cache.set(full, entry);
    }

    if (entry.unreadable) continue;
    if (!entry.exists) {
      if (cite.mtimeMs !== null && cite.mtimeMs !== undefined) staleFiles.push(`${cite.path} (deleted)`);
      continue;
    }
    if (!entry.isFile) continue;

    // Metadata fast-path: skip reading and hashing when mtimeMs and size match snapshot
    if (cite.mtimeMs !== null && cite.mtimeMs !== undefined && cite.size !== null && cite.size !== undefined && entry.mtimeMs === cite.mtimeMs && entry.size === cite.size) {
      continue;
    }

    if (cite.hash && entry.size <= MAX_HASH_BYTES) {
      if (entry.hash === undefined && !entry.hashError) {
        try {
          entry.hash = createHashImpl('sha256').update(readFileSyncImpl(full)).digest('hex').slice(0, 16);
        } catch {
          entry.hashError = true;
        }
      }
      if (!entry.hashError && entry.hash !== cite.hash) staleFiles.push(`${cite.path} (modified)`);
    } else if (cite.size !== null && cite.size !== undefined && entry.size !== cite.size) {
      staleFiles.push(`${cite.path} (modified)`);
    }
  }
  return { stale: staleFiles.length > 0, staleFiles };
}

export function createCognitiveMemoryStore({ dataDir, statSyncImpl = statSync, readFileSyncImpl = readFileSync, createHashImpl = createHash }) {
  const memoryDir = join(dataDir, 'memory');
  const dbPath = join(memoryDir, 'cognitive.db');
  const io = { statSyncImpl, readFileSyncImpl, createHashImpl };
  let db = null;
  let stmts = null;

  function ensureDb() {
    if (db && stmts) return stmts;
    mkdirSync(memoryDir, { recursive: true });
    db = new DatabaseSync(dbPath);
    db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_path TEXT NOT NULL,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        citations_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'tool',
        embedding BLOB NOT NULL,
        use_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_memories_scope_ws ON memories(scope, workspace_key);
      CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        id UNINDEXED,
        title,
        content,
        tags,
        kind
      );
    `);
    stmts = {
      stmtInsert: db.prepare(`
        INSERT INTO memories (id, scope, workspace_key, workspace_path, kind, title, content, tags_json, citations_json, source, embedding, use_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
      `),
      stmtUpdate: db.prepare(`
        UPDATE memories
        SET kind = ?, title = ?, content = ?, tags_json = ?, citations_json = ?, source = ?, embedding = ?, updated_at = ?
        WHERE id = ?
      `),
      stmtDelete: db.prepare(`DELETE FROM memories WHERE id = ?`),
      stmtDeleteFts: db.prepare(`DELETE FROM memories_fts WHERE id = ?`),
      stmtInsertFts: db.prepare(`INSERT INTO memories_fts (id, title, content, tags, kind) VALUES (?, ?, ?, ?, ?)`),
      stmtById: db.prepare(`SELECT * FROM memories WHERE id = ?`),
      stmtCandidates: db.prepare(`
        SELECT * FROM memories
        WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?)
        ORDER BY updated_at DESC
      `),
      stmtCandidatesLimited: db.prepare(`
        SELECT * FROM memories
        WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?)
        ORDER BY updated_at DESC
        LIMIT ?
      `),
      stmtFtsBm25: db.prepare(`
        SELECT id, bm25(memories_fts, 0.0, 3.0, 1.5, 2.0, 1.0) AS score
        FROM memories_fts
        WHERE memories_fts MATCH ?
        ORDER BY score ASC
        LIMIT 40
      `),
      stmtAll: db.prepare(`SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?`),
      stmtBumpUse: db.prepare(`UPDATE memories SET use_count = use_count + 1 WHERE id = ?`),
      stmtScopeRows: db.prepare(`
        SELECT id, source, use_count, updated_at FROM memories
        WHERE scope = ? AND workspace_key = ?
        ORDER BY CASE WHEN source = 'auto' THEN 0 ELSE 1 END ASC, use_count ASC, updated_at ASC
      `),
    };
    return stmts;
  }

  const hasDb = () => Boolean(db) || existsSync(dbPath);

  function hydrateRow(row, workspacePath = null, { fileCache = null, citationCheck = null, blockedMatcher = null } = {}) {
    if (!row) return null;
    let tags = [], citedFiles = [];
    try { tags = JSON.parse(row.tags_json); } catch { tags = []; }
    try { citedFiles = JSON.parse(row.citations_json); } catch { citedFiles = []; }
    const check = citationCheck ?? verifyCitations(citedFiles, workspacePath || row.workspace_path, { fileCache, blockedMatcher, ...io });
    return {
      id: row.id,
      scope: row.scope,
      workspacePath: row.workspace_path || null,
      kind: row.kind,
      title: row.title,
      content: row.content,
      tags,
      citedFiles: citedFiles.map(c => c.path),
      stale: check.stale,
      staleFiles: check.staleFiles,
      source: row.source,
      useCount: row.use_count,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  function enforceCap(scope, wsKey) {
    const { stmtScopeRows, stmtDelete, stmtDeleteFts } = ensureDb();
    const rows = stmtScopeRows.all(scope, wsKey);
    if (rows.length <= MAX_MEMORIES_PER_SCOPE) return;
    const excess = rows.length - MAX_MEMORIES_PER_SCOPE;
    for (let i = 0; i < excess; i++) {
      stmtDelete.run(rows[i].id);
      stmtDeleteFts.run(rows[i].id);
    }
  }

  function remember({
    title,
    content,
    kind = 'fact',
    scope = 'workspace',
    workspacePath = '',
    tags = [],
    citedFiles = [],
    blockedFolders = [],
    source = 'tool',
  }) {
    const cleanContent = String(content ?? '').trim().slice(0, 4000);
    if (!cleanContent) throw new Error('Memory content cannot be empty.');
    const { stmtCandidates, stmtUpdate, stmtDeleteFts, stmtInsertFts, stmtById, stmtInsert } = ensureDb();
    const cleanTitle = String(title ?? cleanContent.split(/\r?\n/)[0] ?? 'Note').trim().slice(0, 160) || 'Note';
    const normScope = VALID_SCOPES.has(scope) ? scope : (workspacePath ? 'workspace' : 'global');
    const wsKey = normScope === 'workspace' ? normalizeWorkspaceKey(workspacePath) : '';
    const finalScope = normScope === 'workspace' && !wsKey ? 'global' : normScope;
    const normKind = VALID_KINDS.has(kind) ? kind : 'fact';
    const cleanTags = Array.isArray(tags) ? [...new Set(tags.map(t => String(t ?? '').trim().slice(0, 48)).filter(Boolean))].slice(0, 12) : [];
    const blockedMatcher = compileBlockedFolderMatcher(blockedFolders);
    const trimmedWs = typeof workspacePath === 'string' ? workspacePath.trim() : '';
    const resolvedWorkspace = trimmedWs ? { lexical: resolve(trimmedWs), real: tryRealpath(resolve(trimmedWs)) } : null;
    const citations = Array.isArray(citedFiles)
      ? citedFiles.map(f => snapshotFileCitation(typeof f === 'string' ? f : f?.path, workspacePath, io, blockedMatcher, resolvedWorkspace)).filter(Boolean).slice(0, 12)
      : [];

    const combinedText = `${cleanTitle}\n${cleanContent}\n${cleanTags.join(' ')}`;
    const vec = embedTextInt8(combinedText);
    const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
    const now = new Date().toISOString();

    // Deduplicate identical title or near-identical vector in the same scope+workspace
    const existing = stmtCandidates.all(wsKey).filter(r => r.scope === finalScope && r.workspace_key === wsKey);
    let duplicate = null;
    for (const row of existing) {
      if (row.title.toLowerCase() === cleanTitle.toLowerCase()) { duplicate = row; break; }
      const rowVec = new Int8Array(row.embedding.buffer, row.embedding.byteOffset, Math.min(VECTOR_DIM, row.embedding.byteLength));
      if (row.content.trim().toLowerCase() === cleanContent.toLowerCase() || (rowVec.length === VECTOR_DIM && cosineInt8(vec, rowVec) >= 0.94)) {
        duplicate = row;
        break;
      }
    }

    if (duplicate) {
      const mergedSource = duplicate.source === 'user' || source === 'user' ? 'user' : source === 'tool' ? 'tool' : duplicate.source;
      stmtUpdate.run(normKind, cleanTitle, cleanContent, JSON.stringify(cleanTags), JSON.stringify(citations), mergedSource, vecBuf, now, duplicate.id);
      stmtDeleteFts.run(duplicate.id);
      stmtInsertFts.run(duplicate.id, cleanTitle, cleanContent, cleanTags.join(' '), normKind);
      return { action: 'updated', memory: hydrateRow(stmtById.get(duplicate.id), workspacePath, { citationCheck: { stale: false, staleFiles: [] } }) };
    }

    const id = `mem_${randomUUID().replace(/-/g, '').slice(0, 12)}`;
    stmtInsert.run(
      id,
      finalScope,
      wsKey,
      finalScope === 'workspace' ? String(workspacePath ?? '').trim() : '',
      normKind,
      cleanTitle,
      cleanContent,
      JSON.stringify(cleanTags),
      JSON.stringify(citations),
      source,
      vecBuf,
      now,
      now,
    );
    stmtInsertFts.run(id, cleanTitle, cleanContent, cleanTags.join(' '), normKind);
    enforceCap(finalScope, wsKey);
    return { action: 'created', memory: hydrateRow(stmtById.get(id), workspacePath, { citationCheck: { stale: false, staleFiles: [] } }) };
  }

  function rankStandingCandidates(candidates, maxOut) {
    return [...candidates]
      .sort((a, b) => (PRIORITY_KIND[a.kind] ?? 9) - (PRIORITY_KIND[b.kind] ?? 9) || b.updated_at.localeCompare(a.updated_at))
      .slice(0, maxOut);
  }

  function rankQueryCandidates(candidates, trimmedQuery, maxOut, stmtFtsBm25) {
    const candidateById = new Map(candidates.map(c => [c.id, c]));
    const rrf = new Map();
    const addRank = (id, rank, weight = 1.0) => {
      if (!candidateById.has(id)) return;
      rrf.set(id, (rrf.get(id) ?? 0) + weight / (RRF_K + rank));
    };

    // 1. Lexical FTS5 BM25 ranking
    const ftsQuery = toFtsQuery(trimmedQuery);
    if (ftsQuery) {
      try {
        const bm25Rows = stmtFtsBm25.all(ftsQuery);
        bm25Rows.forEach((r, idx) => addRank(r.id, idx + 1, 1.35));
      } catch { /* fallback to vector + substring */ }
    }

    // 2. Dense Int8 Semantic Vector ranking
    const qVec = embedTextInt8(trimmedQuery);
    const vecScored = candidates
      .map(row => {
        const rowVec = new Int8Array(row.embedding.buffer, row.embedding.byteOffset, Math.min(VECTOR_DIM, row.embedding.byteLength));
        const sim = rowVec.length === VECTOR_DIM ? cosineInt8(qVec, rowVec) : 0;
        return { id: row.id, sim };
      })
      .filter(x => x.sim > 0.08)
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 40);
    vecScored.forEach((x, idx) => addRank(x.id, idx + 1, 1.0 + x.sim * 0.5));

    // 3. Always surface standing project conventions/preferences with a mild baseline boost if relevant or workspace-scoped
    const qLower = trimmedQuery.toLowerCase();
    candidates.forEach((row, idx) => {
      if (row.title.toLowerCase().includes(qLower) || qLower.includes(row.title.toLowerCase())) {
        addRank(row.id, 1, 0.9);
      } else if (row.kind === 'convention' || row.kind === 'preference') {
        addRank(row.id, 25 + idx, 0.25);
      }
    });

    return [...rrf.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, maxOut)
      .map(([id, score]) => ({ row: candidateById.get(id), score }));
  }

  function recall({ query = '', workspacePath = '', kind = null, limit = 6, touch = true, blockedFolders = [] } = {}) {
    if (!hasDb()) return [];
    const { stmtCandidates, stmtFtsBm25, stmtBumpUse } = ensureDb();
    const wsKey = normalizeWorkspaceKey(workspacePath);
    const maxOut = Math.max(1, Math.min(25, Number(limit) || 6));
    const candidates = stmtCandidates.all(wsKey).filter(r => !kind || r.kind === kind);
    if (!candidates.length) return [];

    const fileCache = new Map();
    const blockedMatcher = compileBlockedFolderMatcher(blockedFolders);
    const trimmedQuery = String(query ?? '').trim();
    if (!trimmedQuery) {
      // Standing recall (e.g., conventions/preferences first, then most recently updated)
      const ranked = rankStandingCandidates(candidates, maxOut);
      return ranked.map(r => hydrateRow(r, workspacePath, { fileCache, blockedMatcher }));
    }

    const ranked = rankQueryCandidates(candidates, trimmedQuery, maxOut, stmtFtsBm25);
    return ranked.map(({ row, score }) => {
      if (touch) { try { stmtBumpUse.run(row.id); } catch { /* ignore */ } }
      return { ...hydrateRow(row, workspacePath, { fileCache, blockedMatcher }), score: Number(score.toFixed(4)) };
    });
  }

  function list({ workspacePath = '', includeAllWorkspaces = false, limit = 50, blockedFolders = [] } = {}) {
    if (!hasDb()) return [];
    const { stmtAll, stmtCandidatesLimited } = ensureDb();
    const cap = Math.max(1, Math.min(200, Number(limit) || 50));
    const fileCache = new Map();
    const blockedMatcher = compileBlockedFolderMatcher(blockedFolders);
    if (includeAllWorkspaces) return stmtAll.all(cap).map(r => hydrateRow(r, workspacePath, { fileCache, blockedMatcher }));
    const wsKey = normalizeWorkspaceKey(workspacePath);
    return stmtCandidatesLimited.all(wsKey, cap).map(r => hydrateRow(r, workspacePath, { fileCache, blockedMatcher }));
  }

  function forget({ id = null, query = null, workspacePath = '', blockedFolders = [] } = {}) {
    if (!hasDb()) return { removed: 0, ids: [] };
    const { stmtById, stmtDelete, stmtDeleteFts } = ensureDb();
    if (id) {
      const existing = stmtById.get(String(id));
      if (!existing) return { removed: 0, ids: [] };
      stmtDelete.run(existing.id);
      stmtDeleteFts.run(existing.id);
      return { removed: 1, ids: [existing.id] };
    }
    if (query && String(query).trim()) {
      const hits = recall({ query, workspacePath, limit: 1, touch: false, blockedFolders });
      if (!hits.length) return { removed: 0, ids: [] };
      stmtDelete.run(hits[0].id);
      stmtDeleteFts.run(hits[0].id);
      return { removed: 1, ids: [hits[0].id] };
    }
    return { removed: 0, ids: [] };
  }

  /**
   * Build a bounded (`<= 2200` chars) cache-safe memory note to attach to Turn 1's user message,
   * leaving the root `<|im_start|>system` prompt byte-identical across sessions.
   */
  function recallForFirstTurn({ message = '', workspacePath = '', maxChars = 2200, blockedFolders = [] } = {}) {
    if (!hasDb()) return { block: '', memories: [] };
    const { stmtCandidates, stmtFtsBm25, stmtBumpUse } = ensureDb();
    const wsKey = normalizeWorkspaceKey(workspacePath);
    const candidates = stmtCandidates.all(wsKey);
    if (!candidates.length) return { block: '', memories: [] };

    const standingRows = rankStandingCandidates(candidates, 4)
      .filter(r => r.kind === 'convention' || r.kind === 'preference' || r.kind === 'architecture');
    const trimmedMessage = String(message ?? '').trim();
    const queryRows = trimmedMessage
      ? rankQueryCandidates(candidates, trimmedMessage, 5, stmtFtsBm25)
      : [];

    for (const { row } of queryRows) {
      try { stmtBumpUse.run(row.id); } catch { /* ignore */ }
    }

    const seen = new Set();
    const mergedRows = [];
    for (const row of standingRows) {
      if (seen.has(row.id)) continue;
      seen.add(row.id);
      mergedRows.push(row);
    }
    for (const { row } of queryRows) {
      if (seen.has(row.id)) continue;
      seen.add(row.id);
      mergedRows.push(row);
    }
    if (!mergedRows.length) return { block: '', memories: [] };

    const fileCache = new Map();
    const blockedMatcher = compileBlockedFolderMatcher(blockedFolders);
    const merged = mergedRows.map(row => hydrateRow(row, workspacePath, { fileCache, blockedMatcher }));

    const lines = ['[Saved workspace & user memory — historical context; verify against current files if marked modified]'];
    const used = [];
    for (const m of merged) {
      const staleTag = m.stale ? ` [Verify: ${m.staleFiles.join(', ')}]` : '';
      const entry = `- (${m.kind}) ${m.title}: ${m.content.replace(/\s+/g, ' ').trim()}${staleTag}`;
      if (lines.join('\n').length + entry.length + 1 > maxChars) break;
      lines.push(entry);
      used.push({ id: m.id, title: m.title, kind: m.kind, stale: m.stale });
    }
    if (!used.length) return { block: '', memories: [] };
    return { block: lines.join('\n'), memories: used };
  }

  /**
   * Asynchronous post-turn procedural & episodic auto-consolidator:
   *  1. Captures explicit durable conventions/preferences stated by the user even when the model didn't call `memory_remember`.
   *  2. Captures verified multi-step bugfix/RSI resolutions (e.g. failed check -> edit -> green check) with file citations.
   */
  function consolidateTurn({ userMessage = '', assistantAnswer = '', tools = [], workspacePath = '', blockedFolders = [] } = {}) {
    const saved = [];
    const msg = String(userMessage ?? '').trim();
    if (msg && msg.length <= 2000 && !msg.startsWith('SCRIPT:')) {
      const conventionPatterns = [
        /(?:remember(?:\s+(?:our|this|the))?\s+(?:project\s+)?convention|project\s+convention|naming\s+convention|coding\s+rule)\s*[:\-–]?\s*([^\r\n]{8,280})/i,
        /\b(?:from now on|in this (?:repo|project|workspace),?\s+always|all\s+[a-z0-9_-]+\s+(?:codes?|names?|files?|functions?)\s+must\s+(?:start|end|use)\b)([^\r\n]{4,240})/i,
      ];
      for (const re of conventionPatterns) {
        const m = re.exec(msg);
        if (m) {
          const ruleText = m[0].replace(/^remember\s+(?:that\s+)?/i, '').trim().slice(0, 320);
          const alreadyCalledMemory = Array.isArray(tools) && tools.some(t => String(t?.name ?? '').includes('memory_remember'));
          if (!alreadyCalledMemory && ruleText.length >= 12) {
            const title = ruleText.slice(0, 72).replace(/[.:;,\s]+$/, '');
            const res = remember({
              title,
              content: ruleText,
              kind: 'convention',
              scope: workspacePath ? 'workspace' : 'global',
              workspacePath,
              source: 'auto',
            });
            saved.push(res.memory);
          }
          break;
        }
      }
    }

    // Episodic RSI / bugfix consolidation: if the turn modified files AND ran shell verification cleanly after >= 4 tool steps
    if (Array.isArray(tools) && tools.length >= 4 && workspacePath) {
      const editedFiles = [...new Set(
        tools
          .filter(t => (t?.name === 'edit' || t?.name === 'write') && t?.state === 'done' && t?.preview)
          .map(t => String(t.preview).trim())
          .filter(Boolean),
      )];
      const ranShellOk = tools.some(t => (t?.name === 'pwsh' || t?.name === 'bash') && t?.state === 'done');
      const answerSummary = String(assistantAnswer ?? '').trim();
      if (editedFiles.length > 0 && ranShellOk && answerSummary.length >= 24 && /(?:fixed|pass|resolved|added|updated|verified)/i.test(answerSummary)) {
        const firstSentence = answerSummary.replace(/\s+/g, ' ').slice(0, 260);
        const res = remember({
          title: `Updated ${editedFiles.slice(0, 2).join(', ')}`,
          content: firstSentence,
          kind: 'bugfix',
          scope: 'workspace',
          workspacePath,
          citedFiles: editedFiles.slice(0, 6),
          blockedFolders,
          source: 'auto',
        });
        saved.push(res.memory);
      }
    }
    return saved;
  }

  function forgetWorkspace(workspacePath) {
    if (!hasDb()) return { removed: 0 };
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return { removed: 0 };
    const { stmtDelete, stmtDeleteFts } = ensureDb();
    const rows = db.prepare(`SELECT id FROM memories WHERE scope = 'workspace' AND workspace_key = ?`).all(wsKey);
    if (!rows.length) return { removed: 0 };
    db.exec('BEGIN');
    try {
      for (const row of rows) {
        stmtDelete.run(row.id);
        stmtDeleteFts.run(row.id);
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }
    return { removed: rows.length };
  }

  function close() {
    try { db?.close(); } catch { /* ignore */ }
    db = null;
    stmts = null;
  }

  return { remember, recall, list, forget, forgetWorkspace, recallForFirstTurn, consolidateTurn, close, dbPath };
}

export function createCognitiveMemoryManager({ dataDir, closeTimeoutMs = CLOSE_TIMEOUT_MS }) {
  const effectiveCloseTimeoutMs = Number.isFinite(closeTimeoutMs) && closeTimeoutMs >= 0
    ? closeTimeoutMs
    : CLOSE_TIMEOUT_MS;
  const dbPath = join(dataDir, 'memory', 'cognitive.db');
  let worker = null;
  let nextId = 1;
  let closing = false;
  let closed = false;
  let closingPromise = null;
  const pending = new Map();

  function deserializeError(errInfo) {
    const err = new Error(errInfo?.message ?? 'Cognitive memory worker request failed.');
    if (errInfo?.name) err.name = errInfo.name;
    if (errInfo?.code !== undefined) err.code = errInfo.code;
    return err;
  }

  function updateWorkerRef(w) {
    if (!w) return;
    let hasPending = false;
    for (const entry of pending.values()) {
      if (entry.worker === w) {
        hasPending = true;
        break;
      }
    }
    if (hasPending) w.ref();
    else w.unref();
  }

  function rejectPendingForWorker(w, reason) {
    for (const [id, entry] of pending) {
      if (entry.worker !== w) continue;
      pending.delete(id);
      entry.reject(reason);
    }
    if (worker === w) {
      worker = null;
    }
  }

  function ensureWorker() {
    if (closing || closed) {
      throw new Error('Cognitive memory manager is closed.');
    }
    if (worker) return worker;
    const w = new Worker(WORKER_URL, {
      workerData: { dataDir },
    });
    w.unref();

    w.on('message', msg => {
      const entry = pending.get(msg?.id);
      if (!entry) return;
      pending.delete(msg.id);
      updateWorkerRef(w);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        entry.reject(deserializeError(msg.error));
      }
    });

    w.on('error', err => {
      const failure = err instanceof Error
        ? err
        : new Error(`Cognitive memory worker error: ${String(err)}`);
      rejectPendingForWorker(w, failure);
    });

    w.on('exit', code => {
      const reason = new Error(`Cognitive memory worker exited unexpectedly (code ${code}).`);
      rejectPendingForWorker(w, reason);
    });

    worker = w;
    return w;
  }

  function callWorker(op, payload, targetWorker = null) {
    if (!targetWorker && (closing || closed)) {
      return Promise.reject(new Error('Cognitive memory manager is closed.'));
    }
    const w = targetWorker ?? ensureWorker();
    const id = nextId++;
    return new Promise((resolvePromise, rejectPromise) => {
      pending.set(id, { worker: w, resolve: resolvePromise, reject: rejectPromise });
      w.ref();
      try {
        w.postMessage({ id, op, payload });
      } catch (err) {
        pending.delete(id);
        updateWorkerRef(w);
        rejectPromise(err);
      }
    });
  }

  function remember(params = {}) {
    return callWorker('remember', params);
  }

  function recall(params = {}) {
    return callWorker('recall', params);
  }

  function list(params = {}) {
    return callWorker('list', params);
  }

  function forget(params = {}) {
    return callWorker('forget', params);
  }

  function forgetWorkspace(workspacePath) {
    return callWorker('forgetWorkspace', { workspacePath });
  }

  function recallForFirstTurn(params = {}) {
    return callWorker('recallForFirstTurn', params);
  }

  function consolidateTurn(params = {}) {
    return callWorker('consolidateTurn', params);
  }

  async function close() {
    if (closingPromise) return closingPromise;
    if (closed) return;
    closing = true;
    const w = worker;
    worker = null;
    if (!w) {
      closing = false;
      closed = true;
      return;
    }

    closingPromise = (async () => {
      const keepAlive = setTimeout(() => {}, Math.max(5_000, effectiveCloseTimeoutMs + 5_000));
      let closeTimer = null;
      try {
        await Promise.race([
          callWorker('close', null, w).catch(() => {}),
          new Promise(resolveTimeout => {
            closeTimer = setTimeout(resolveTimeout, effectiveCloseTimeoutMs);
            closeTimer.unref?.();
          }),
        ]);
      } catch {
        // Worker may have already exited
      } finally {
        if (closeTimer) clearTimeout(closeTimer);
        try { await w.terminate(); } catch { /* ignore */ }
        clearTimeout(keepAlive);
        closing = false;
        closed = true;
        closingPromise = null;
      }
    })();
    return closingPromise;
  }

  return {
    remember,
    recall,
    list,
    forget,
    forgetWorkspace,
    recallForFirstTurn,
    consolidateTurn,
    close,
    dbPath,
    _getWorker: () => worker,
  };
}
