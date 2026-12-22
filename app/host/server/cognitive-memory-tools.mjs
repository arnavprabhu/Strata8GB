import { realpathSync } from 'node:fs';
import { resolve } from 'node:path';
import { isInside } from './chat-files.mjs';

function tryRealpath(p) {
  if (typeof p !== 'string' || !p.trim()) return null;
  try {
    return realpathSync(resolve(p.trim()));
  } catch {
    return null;
  }
}

/**
 * Resolve a workspace identifier or path to a canonical directory path inside one of the
 * registered workspaces (or the default workspace). Returns `null` if an explicit `wsPath`
 * does not exist on disk (including broken symlinks) or resolves outside all known workspaces.
 */
export function resolveKnownWorkspacePath(wsId, wsPath, { defaultWorkspace, workspaces = [], extraRoots = [] } = {}) {
  // The containment check uses canonical (realpath) forms, but the path handed back stays the lexical
  // resolve() form, as before: memories are keyed by that string, and the chat turn saves them under its
  // lexical folder, so returning the real path would split one workspace's memories in two.
  if (wsId) {
    const found = workspaces.find(w => w.id === wsId)?.path ?? defaultWorkspace;
    return typeof found === 'string' && found.trim() ? resolve(found.trim()) : null;
  }
  if (typeof wsPath === 'string' && wsPath.trim()) {
    const realTarget = tryRealpath(wsPath);
    if (!realTarget) return null;
    const roots = [defaultWorkspace, ...workspaces.map(w => w?.path), ...extraRoots];
    const allowed = roots.map(tryRealpath).filter(Boolean);
    if (allowed.some(base => isInside(base, realTarget))) return resolve(wsPath.trim());
    return null;
  }
  return typeof defaultWorkspace === 'string' && defaultWorkspace.trim() ? resolve(defaultWorkspace.trim()) : null;
}

/**
 * Create the executor for Strata's cognitive memory & workspace search MCP tools.
 * Every invocation validates `args.workspace_path` (or `fallbackWorkspace` when omitted)
 * through `resolveKnownWorkspace` (known workspaces plus the turn's own folder) before touching memory
 * or workspace search indexes. With no `workspace_path` the host-chosen `fallbackWorkspace` is used as is.
 */
export function createCognitiveMemoryToolExecutor({
  resolveKnownWorkspace,
  cognitiveMemoryStore,
  workspaceIndexManager,
  getBlockedFolders = () => [],
  defaultWorkspace,
}) {
  return async function executeCognitiveMemoryTool(name, args = {}, fallbackWorkspace = defaultWorkspace) {
    const requestedWsPath = typeof args.workspace_path === 'string' && args.workspace_path.trim()
      ? args.workspace_path.trim()
      : null;
    // The fallback is the folder the host chose for this turn (the chat's own folder, which the person may
    // have picked outside the registered workspaces), so it is trusted as is and also counts as an allowed
    // root for a model-supplied workspace_path.
    let wsPath = fallbackWorkspace;
    if (requestedWsPath) {
      wsPath = resolveKnownWorkspace(null, requestedWsPath, fallbackWorkspace ? [fallbackWorkspace] : []);
      if (!wsPath) throw new Error('That folder is not in your workspaces.');
    }

    const blockedFolders = getBlockedFolders() ?? [];

    if (name === 'memory_remember') {
      const out = await cognitiveMemoryStore.remember({
        title: args.title,
        content: args.content,
        kind: args.kind ?? 'convention',
        scope: args.scope ?? (wsPath ? 'workspace' : 'global'),
        workspacePath: wsPath,
        citedFiles: Array.isArray(args.cited_files) ? args.cited_files : [],
        blockedFolders,
        source: 'tool',
      });
      return { text: `${out.action === 'updated' ? 'Updated' : 'Saved'} memory [${out.memory.id}] (${out.memory.kind}, ${out.memory.scope}): ${out.memory.title}` };
    }
    if (name === 'memory_recall') {
      const hits = await cognitiveMemoryStore.recall({
        query: args.query ?? '',
        kind: args.kind ?? null,
        workspacePath: wsPath,
        limit: args.limit ?? 6,
        blockedFolders,
      });
      if (!hits.length) return { text: 'No matching saved memories found.' };
      const lines = hits.map(m => `[${m.id}] (${m.kind}, ${m.scope}${m.stale ? `, verify: ${m.staleFiles.join(', ')}` : ''}) ${m.title}\n  ${m.content}`);
      return { text: lines.join('\n\n') };
    }
    if (name === 'memory_list') {
      const items = await cognitiveMemoryStore.list({ workspacePath: wsPath, limit: args.limit ?? 20, blockedFolders });
      if (!items.length) return { text: 'No saved memories in this workspace or global scope.' };
      return { text: items.map(m => `[${m.id}] (${m.kind}, ${m.scope}) ${m.title}: ${m.content}`).join('\n') };
    }
    if (name === 'memory_forget') {
      const res = await cognitiveMemoryStore.forget({ id: args.id ?? null, query: args.query ?? null, workspacePath: wsPath, blockedFolders });
      return { text: res.removed ? `Removed memory ${res.ids.join(', ')}.` : 'No matching memory found to remove.' };
    }
    if (name === 'workspace_search') {
      const { stats, results } = await workspaceIndexManager.searchWorkspace({
        workspacePath: wsPath,
        query: args.query,
        pathFilter: args.path_filter ?? null,
        limit: args.limit ?? 6,
        blockedFolders,
      });
      if (!results.length) {
        return { text: `No matching code excerpts in ${stats.indexedFiles} indexed files.` };
      }
      const formatted = results.map((r, idx) => `[#${idx + 1}] ${r.header} (score ${r.score})\n${r.snippet}`).join('\n\n---\n\n');
      return { text: `Found ${results.length} hybrid match(es) across ${stats.indexedFiles} indexed files:\n\n${formatted}` };
    }
    throw new Error(`Unknown Strata memory tool: ${name}`);
  };
}
