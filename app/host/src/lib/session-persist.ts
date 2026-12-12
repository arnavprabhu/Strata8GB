import type { Session } from './types';

/**
 * Saving the chats: by the app host, as files (owner decision 11-04; #5192, #3604, #3603).
 *
 * The chats used to live in the browser's localStorage, which holds about 5 MB for a whole origin. To fit, the writer first cut
 * long fields and dropped old messages and chats (#5192), and after that fix a full storage meant chats that could not be saved
 * at all. Now the host keeps one file per chat in the profile's data folder (server/chat-store.mjs) and the page only sends the
 * chats that changed. The write side keeps the rules of the renderer-memory fix (#3604, #3603):
 *
 *  1. Coalesce: the newest state wins and at most one save happens per `delayMs`. The caller flushes when a turn ends or the
 *     page goes away.
 *  2. Only the chats that changed are serialised again (a chat is replaced by a new object when it changes, the store never
 *     mutates), so the previous JSON of every other chat is reused by object identity, and only those are sent.
 *
 * And, new with the files:
 *  - A chat is sent exactly as it is (JSON.stringify of the chat): no clipping, no dropped messages or chats.
 *  - A save the host refuses (disk full, no permission) or cannot be asked (the host is not answering) leaves the chat whole in
 *    memory and marked unsaved; it is tried again at the next change and on a timer, and the failure is reported through
 *    `onResult` so the caller can say so and offer the unsaved chats (`unsaved()`, `exportSessions`).
 *  - A chat removed from the list is removed on the host. Only chats this writer has seen are ever removed.
 *  - The writer does not save before `enable()` (the first read of the host's chats has to land first, so an older copy in the
 *    page never replaces a newer file).
 *
 * The browser's old storage is read once for the move to files (`readBrowserSessions`) and is never written or emptied again:
 * it stays as a fallback for one release.
 */

/** The old whole-list entry of the released versions (0.2.10 and before). */
export const LEGACY_SESSIONS_KEY = 'strata.sessions.v1';
/** The order of the chats in the short-lived per-chat browser layout (this branch before the files). */
export const SESSION_INDEX_KEY = 'strata.sessions.v2';
/** One chat per entry in that layout: this prefix plus the chat id. */
export const SESSION_KEY_PREFIX = 'strata.session.v2.';
/** Set when the browser's chats were handed to the host. After it, the host's files are the only truth. */
export const HOST_FLAG_KEY = 'strata.chats.host.v1';
/** Chats that were not yet on the host when the page went away (a last-moment copy, taken back at the next start). */
export const PENDING_KEY = 'strata.chats.pending.v1';

/** The part of `Storage` that is read from. */
export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
  key(index: number): string | null;
  readonly length: number;
}

/** The JSON text sent for one chat: the chat exactly as it is. */
export function serializeSession(session: Session): string {
  return JSON.stringify(session);
}

/** The chats as one JSON text, for keeping a copy by hand when they cannot be saved. */
export function exportSessions(sessions: Session[]): string {
  return JSON.stringify(sessions);
}

/* ------------------------------------------------------------- the browser's old storage (read only) */

function readIndex(storage: StorageLike): string[] {
  try {
    const raw = storage.getItem(SESSION_INDEX_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as { ids?: unknown };
    return Array.isArray(parsed.ids) ? parsed.ids.filter((id): id is string => typeof id === 'string') : [];
  } catch {
    return [];
  }
}

/**
 * Every chat in the browser's storage, from both layouts: one entry per chat (strata.session.v2.<id>) and the old whole list
 * (strata.sessions.v1). Where a chat is in both, the per-chat entry wins. Nothing is written, moved or removed.
 */
export function readBrowserSessions(storage: StorageLike): { sessions: Session[]; damaged: string[] } {
  const damaged: string[] = [];
  const found = new Map<string, Session>();
  try {
    const raw = storage.getItem(LEGACY_SESSIONS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as unknown;
      if (Array.isArray(parsed)) {
        parsed.forEach((entry, n) => {
          if (!entry || typeof entry !== 'object') return;
          const s = entry as Session;
          const id = typeof s.id === 'string' && s.id ? s.id : `legacy_${n}`;
          found.set(id, id === s.id ? s : { ...s, id });
        });
      } else damaged.push(LEGACY_SESSIONS_KEY);
    }
  } catch { damaged.push(LEGACY_SESSIONS_KEY); }
  try {
    const keys: string[] = [];
    for (let i = 0; i < storage.length; i++) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_KEY_PREFIX)) keys.push(key);
    }
    for (const key of keys) {
      try {
        const parsed = JSON.parse(storage.getItem(key) ?? 'null') as Session | null;
        if (parsed && typeof parsed === 'object' && typeof parsed.id === 'string') found.set(parsed.id, parsed);
        else damaged.push(key);
      } catch { damaged.push(key); }
    }
  } catch { /* storage not readable: nothing to load */ }
  const rank = new Map(readIndex(storage).map((id, i) => [id, i]));
  const sessions = [...found.values()].sort((a, b) => {
    const ra = rank.get(a.id), rb = rank.get(b.id);
    if (ra !== undefined && rb !== undefined) return ra - rb;
    if (ra !== undefined) return -1;
    if (rb !== undefined) return 1;
    return String(b.createdAt ?? '') < String(a.createdAt ?? '') ? -1 : 1;
  });
  return { sessions, damaged };
}

/* ------------------------------------------------------------- the host */

export class TransportError extends Error {
  constructor(message: string, readonly status: number, readonly code: string | undefined, readonly network = false) { super(message); this.name = 'TransportError'; }
}

export interface HostChatEntry {
  id: string;
  rev: number;
  createdAt?: string | null;
  updatedAt?: string | null;
  bytes?: number;
  title?: string;
  defaultTitle?: boolean;
  workspace?: string;
  pinned?: boolean;
  archived?: boolean;
  archivedAt?: string | null;
  lastReadAt?: string | null;
  messageCount?: number;
  lastMessagePreview?: string;
  hasRunningLoop?: boolean;
  hasActiveTimeSkip?: boolean;
  hasPendingReply?: boolean;
}

/** What the page asks of the host about chats (chat-sync.ts makes the real one; a test passes a fake). */
export interface ChatTransport {
  list(): Promise<{ chats: HostChatEntry[]; damaged?: string[]; newer?: string[] }>;
  get(id: string): Promise<{ rev: number; session: Session } | null>;
  put(id: string, text: string, baseRev: number | null, opts?: { durable?: boolean }): Promise<{ rev: number; conflict: boolean }>;
  /** `baseRev` is the revision this window saw: the host refuses the removal if another window saved a newer copy since. */
  remove(id: string, baseRev?: number | null): Promise<void>;
  importMany(sessions: Session[]): Promise<{ imported: string[]; skipped: string[]; failed: { id: string; error: string; code?: string }[] }>;
  search?(query: string, signal?: AbortSignal): Promise<{ ids: string[] }>;
}

export type FailureReason = 'disk-full' | 'permission' | 'offline' | 'other';

export interface SaveFailure {
  id: string;
  reason: FailureReason;
  message: string;
}

export interface SaveResult {
  ok: boolean;
  failed: SaveFailure[];
  /** How many chats were saved by this pass. */
  written: number;
  deleted: number;
}

export function failureReason(error: unknown): FailureReason {
  const e = error as Partial<TransportError> | null;
  if (e && e.name === 'TransportError') {
    if (e.network || e.status === 0 || e.status === 502 || e.status === 503 || e.status === 504) return 'offline';
    if (e.code === 'disk-full' || e.status === 507) return 'disk-full';
    if (e.code === 'permission' || e.status === 403) return 'permission';
  }
  return 'other';
}

/** A removal the host refused because another window saved a newer copy since this page last saw it. */
function staleRevision(error: unknown): boolean {
  const e = error as Partial<TransportError> | null;
  return !!e && e.name === 'TransportError' && e.status === 409 && e.code === 'stale-rev';
}

export interface SessionWriterOptions {
  transport: ChatTransport;
  delayMs?: number;
  /**
   * #5923: a scheduled save (a reply being written) waits long enough that the chats it rewrites average at most this many bytes a second;
   * never less than delayMs, never more than maxDelayMs. A turn's end and the page going away still save at once (flush).
   */
  bytesPerSecond?: number;
  maxDelayMs?: number;
  /** After a pass with failures the unsaved chats are tried again after this long. */
  retryMs?: number;
  /** Counts a serialisation of one chat; for tests. */
  onSerialize?: (session: Session) => void;
  /** Called after every pass, with what was saved and which chats the host did not take. */
  onResult?: (result: SaveResult) => void;
  /** The chats the host already has: [id, rev]. Only these (and chats this writer saved) are ever removed from it. */
  known?: Iterable<[string, number]>;
  /** Start saving at once. The page leaves it off until the host's chats have been read. */
  enabled?: boolean;
  /**
   * Called with the list a pass is about to save, at the moment it saves: returns the list to write. The page uses it to add the
   * reply text that is still only in its streaming overlay, so a checkpoint holds what the person sees when it is written, not when
   * it was scheduled. Must not change the list it is given.
   */
  prepare?: (sessions: Session[]) => Session[];
}

export interface SessionFingerprint {
  fp: string;
  chars: number;
}

/** Fast deterministic 128-bit content fingerprint + UTF-16 character length, so multi-MB session JSON strings are never pinned in RAM. */
export function sessionFingerprint(text: string): SessionFingerprint {
  let h1 = 0xdeadbeef ^ text.length;
  let h2 = 0x41c6ce57 ^ text.length;
  let h3 = 0x811c9dc5;
  let h4 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
    h3 = Math.imul(h3 ^ ch, 16777619);
    h4 = Math.imul(h4 + ch, 2246822519) ^ (h4 >>> 13);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  h3 = Math.imul(h3 ^ (h3 >>> 16), 0x85ebca6b);
  h4 = Math.imul(h4 ^ (h4 >>> 15), 0xc2b2ae35);
  const hex = (n: number) => (n >>> 0).toString(16).padStart(8, '0');
  return { fp: `${hex(h1)}${hex(h2)}${hex(h3)}${hex(h4)}`, chars: text.length };
}

function sameFingerprint(a: SessionFingerprint | undefined, b: SessionFingerprint): boolean {
  return !!a && a.chars === b.chars && a.fp === b.fp;
}

/** Remove migrated v1/v2 browser-storage chat entries once host file ownership (HOST_FLAG_KEY === '1') is confirmed. */
export function purgeMigratedBrowserSessions(storage: StorageLike): number {
  try {
    if (storage.getItem(HOST_FLAG_KEY) !== '1') return 0;
    const keys: string[] = [];
    if (storage.getItem(LEGACY_SESSIONS_KEY) !== null) keys.push(LEGACY_SESSIONS_KEY);
    if (storage.getItem(SESSION_INDEX_KEY) !== null) keys.push(SESSION_INDEX_KEY);
    for (let i = 0; i < storage.length; i++) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_KEY_PREFIX)) keys.push(key);
    }
    for (const key of keys) storage.removeItem(key);
    return keys.length;
  } catch {
    return 0;
  }
}

export function createSessionWriter(options: SessionWriterOptions) {
  const transport = options.transport;
  const delayMs = options.delayMs ?? 1_000;
  const retryMs = options.retryMs ?? 8_000;
  const bytesPerSecond = options.bytesPerSecond ?? 64 * 1024;
  const maxDelayMs = Math.max(delayMs, options.maxDelayMs ?? 5_000);
  let scheduled: Session[] = [];
  let enabled = options.enabled ?? true;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  let pending: Session[] | null = null;
  let lastSessions: Session[] = [];
  // The chats that were stubs when each list was scheduled. A list is a snapshot: a stub in it keeps its empty messages even after the
  // chat is loaded (or arrives from another window) while the list waits, so the snapshot's stubs are never written, whatever the stub
  // set says by the time it is sent. Only takeRemote takes a chat out of them: it puts the whole chat in place of the stub in those lists.
  let pendingStubs = new Set<string>();
  let lastStubs = new Set<string>();
  let running: Promise<SaveResult> | null = null;
  let rerun = false;
  let rerunDurable = false;
  let lastResult: SaveResult = { ok: true, failed: [], written: 0, deleted: 0 };
  let failures = 0;
  // Chat object -> compact fingerprint metadata. WeakMap: forgotten with its object, zero multi-MB JSON strings pinned.
  const cache = new WeakMap<Session, SessionFingerprint>();
  // Compact fingerprint of each chat as the host last confirmed it (or as it was read from the host).
  const sent = new Map<string, SessionFingerprint>();
  const revs = new Map<string, number>(options.known ?? []);
  const known = new Set<string>(revs.keys());
  const stubs = new Set<string>();
  const failedIds = new Set<string>();
  // Chats another window changed (or removed) while a pass was writing: that pass's list is older than them, so it leaves them alone.
  const remoteDuringPass = new Set<string>();

  const metaOf = (s: Session): SessionFingerprint => {
    let meta = cache.get(s);
    if (meta === undefined) {
      options.onSerialize?.(s);
      meta = sessionFingerprint(serializeSession(s));
      cache.set(s, meta);
    }
    return meta;
  };

  async function pass(durable = true): Promise<SaveResult> {
    const queued = pending;
    const frozen = pendingStubs;
    pending = null;
    pendingStubs = new Set();
    if (!queued) return lastResult;
    const sessions = options.prepare ? options.prepare(queued) : queued;
    remoteDuringPass.clear();
    lastSessions = sessions;
    lastStubs = frozen;
    const skip = (id: string) => stubs.has(id) || frozen.has(id);
    const ids = new Set(sessions.map(s => s.id));
    const failed: SaveFailure[] = [];
    let written = 0, deleted = 0;

    // Removed chats first (never delete an unhydrated stub absent from a partial list).
    for (const id of [...known]) {
      if (ids.has(id) || stubs.has(id) || remoteDuringPass.has(id)) continue;
      const expected = revs.get(id) ?? null;
      try {
        await transport.remove(id, expected);
        known.delete(id); sent.delete(id); revs.delete(id); failedIds.delete(id); deleted++;
        if (remoteDuringPass.has(id) && lastSessions.some(s => s.id === id)) {
          // Another window saved a newer copy of this chat while the removal was on its way, and the page took it back (takeRemote).
          // The removal landed after it, so the host lost that copy: write it back at once, as a chat the host does not have (no old
          // revision or fingerprint is kept), and durably, since it is the only copy left. The list keeps its frozen stubs.
          if (pending === null) { pending = lastSessions; pendingStubs = lastStubs; }
          rerunDurable = true;
        }
      }
      catch (error) {
        if (staleRevision(error)) {
          // Another window saved a newer copy while this removal was already on its way: the host kept it instead of deleting it.
          // Stop here, so an unopened chat is never lost by a delete that left before the reconnect brought it back. When this page
          // has not heard of that copy yet, keep the id covered as a stub: a later list must not try to delete it, and the next
          // reconnect (or the load of that stub) brings it in whole. A page that did register or adopt it meanwhile already has it.
          if ((revs.get(id) ?? null) === expected) {
            stubs.add(id);
            sent.delete(id);
          }
          failedIds.delete(id);
          continue;
        }
        failed.push({ id, reason: failureReason(error), message: error instanceof Error ? error.message : String(error) });
      }
    }
    for (const s of sessions) {
      if (skip(s.id) || remoteDuringPass.has(s.id)) continue;
      let meta = cache.get(s);
      let text: string | undefined;
      if (meta === undefined) {
        options.onSerialize?.(s);
        text = serializeSession(s);
        meta = sessionFingerprint(text);
        cache.set(s, meta);
      }
      if (sameFingerprint(sent.get(s.id), meta)) { failedIds.delete(s.id); continue; }
      text ??= serializeSession(s);
      try {
        const saved = await transport.put(s.id, text, revs.get(s.id) ?? null, durable ? undefined : { durable: false });
        if (remoteDuringPass.has(s.id)) {
          // Another window changed or removed this chat while this older copy was on its way. The host kept the newer one: it stays
          // recorded. This copy landed after it: record what the host now has, and write the other window's state back at once.
          if ((revs.get(s.id) ?? 0) >= saved.rev) { failedIds.delete(s.id); continue; }
          if (pending === null) { pending = lastSessions; pendingStubs = lastStubs; }
          rerunDurable = true;
        }
        revs.set(s.id, saved.rev); known.add(s.id); sent.set(s.id, meta); cache.set(s, meta); failedIds.delete(s.id);
        written++;
      } catch (error) {
        // The host keeps the last good file of this chat; the chat stays whole in memory and is tried again.
        failedIds.add(s.id);
        failed.push({ id: s.id, reason: failureReason(error), message: error instanceof Error ? error.message : String(error) });
      }
    }
    lastResult = { ok: failedIds.size === 0 && failed.length === 0, failed, written, deleted };
    if (retryTimer !== null) { clearTimeout(retryTimer); retryTimer = null; }
    if (!lastResult.ok) {
      // Tried again, a little later each time (up to a minute); the timer never keeps a closing page or process alive.
      failures = Math.min(failures + 1, 6);
      retryTimer = setTimeout(() => { retryTimer = null; if (pending === null) { pending = lastSessions; pendingStubs = lastStubs; } void flush(); }, Math.min(retryMs * 2 ** (failures - 1), 60_000));
      (retryTimer as unknown as { unref?: () => void }).unref?.();
    } else failures = 0;
    options.onResult?.(lastResult);
    return lastResult;
  }

  const flush = ({ durable = true }: { durable?: boolean } = {}): Promise<SaveResult> => {
    if (timer !== null) { clearTimeout(timer); timer = null; }
    if (!enabled) return Promise.resolve(lastResult);
    // Nothing new, but a chat the host refused earlier: a flush tries it again.
    if (pending === null && failedIds.size) { pending = lastSessions; pendingStubs = lastStubs; }
    if (running) { rerun = true; rerunDurable = rerunDurable || durable; return running; }
    running = (async () => {
      let result = lastResult;
      let nextDurable = durable;
      do {
        const runDurable = nextDurable || rerunDurable;
        rerun = false;
        rerunDurable = false;
        nextDurable = false;
        result = await pass(runDurable);
      } while (rerun || pending !== null || rerunDurable);
      return result;
    })().finally(() => { running = null; });
    return running;
  };

  /**
   * #5923: each save rewrites a changed chat whole, so a reply streamed into a 1 MB chat wrote about 1 MB a second, growing with the chat. The
   * wait before a scheduled save grows with the size of the chats that changed (their last saved size): a small chat still saves within a
   * second; a chat of about 330 KB or more every 5 s (at most 5 s of a streaming reply to lose if the app crashes; a turn's end saves at once).
   */
  const delayFor = (sessions: Session[]): number => {
    const before = new Map(scheduled.map(s => [s.id, s] as const));
    let bytes = 0;
    for (const s of sessions) if (before.get(s.id) !== s) bytes += sent.get(s.id)?.chars ?? 0;
    return Math.max(delayMs, Math.min(maxDelayMs, Math.round((bytes / bytesPerSecond) * 1000)));
  };
  const schedule = (sessions: Session[]) => {
    const wait = timer === null ? delayFor(sessions) : 0;
    scheduled = sessions;
    pending = sessions;
    pendingStubs = new Set(sessions.filter(s => stubs.has(s.id)).map(s => s.id));
    if (enabled && timer === null) timer = setTimeout(() => { timer = null; void flush({ durable: false }); }, wait);
  };

  return {
    schedule,
    flush,
    hasPending: () => pending !== null || running !== null,
    /**
     * True when a list is waiting to be saved by a timer (or waits for enable()): a newer change then needs no schedule of its own. A
     * timer whose list a pass already took (a save that was running when the list was scheduled writes it as soon as it ends) waits
     * for nothing: a change after that pass needs a schedule of its own, or it is never written.
     */
    isScheduled: () => pending !== null && (timer !== null || !enabled),
    /** Start saving (the host's chats have been read). Whatever was scheduled meanwhile is saved now. */
    enable() { enabled = true; if (pending !== null) void flush(); },
    /** The chats whose newest state is not on the host. */
    unsaved: (): Session[] => lastSessions.filter(s => failedIds.has(s.id)),
    /** A chat that was read from the host (or arrived from another window): its fingerprint and revision are what the host has. */
    adopt(session: Session, rev: number | null) {
      const meta = metaOf(session);
      stubs.delete(session.id);
      known.add(session.id);
      if (rev === null) revs.delete(session.id); else revs.set(session.id, rev);
      sent.set(session.id, meta);
      failedIds.delete(session.id);
    },
    /** Register an unhydrated metadata stub from index.json without serializing or fingerprinting; stubs are never written or auto-deleted. */
    registerStub(id: string, rev: number | null) {
      known.add(id);
      stubs.add(id);
      if (rev === null) revs.delete(id); else revs.set(id, rev);
      sent.delete(id);
      failedIds.delete(id);
    },
    /** A stub the person deleted: no longer protected, so the next save removes it on the host (and tries again if that fails). */
    releaseStub(id: string) { stubs.delete(id); },
    /** True while this chat id is tracked as an unhydrated metadata stub. */
    isStub: (id: string) => stubs.has(id),
    /** A chat the host no longer has (removed from another window). */
    forget(id: string) { known.delete(id); stubs.delete(id); revs.delete(id); sent.delete(id); failedIds.delete(id); },
    /**
     * Another window changed this chat (`session`, already adopted) or removed it (null, already forgotten). Every list still waiting to
     * be written (scheduled, kept for a retry, or being written now) takes this state of the chat, so an older snapshot of the page can
     * neither write the old version back over it nor remove a chat it did not know of yet. The other chats in those lists are left as
     * they are (the page's own changes still go), and no timer is moved: the save happens when it was going to.
     */
    takeRemote(id: string, session: Session | null) {
      const patch = (list: Session[]): Session[] => {
        const at = list.findIndex(s => s.id === id);
        if (session === null) return at < 0 ? list : list.filter(s => s.id !== id);
        if (at < 0) return [...list, session];
        const next = list.slice();
        next[at] = session;
        return next;
      };
      if (pending !== null) pending = patch(pending);
      lastSessions = patch(lastSessions);
      scheduled = patch(scheduled);
      // Those lists now hold the whole chat, not the empty stub they were scheduled with, so their frozen stub sets no longer cover it:
      // a removal of this window's that lands after it is then written back whole, not skipped as a stub. Still a stub here (not
      // adopted): it stays covered. New sets, never changed in place: a pass under way keeps its own, which matches the list it sends.
      if (session !== null && !stubs.has(id)) {
        const without = (set: Set<string>) => { if (!set.has(id)) return set; const next = new Set(set); next.delete(id); return next; };
        pendingStubs = without(pendingStubs);
        lastStubs = without(lastStubs);
      }
      if (running !== null) remoteDuringPass.add(id);
    },
    rev: (id: string) => revs.get(id) ?? 0,
    /** Compact fingerprint metadata currently recorded for a confirmed chat id (never retains full JSON). */
    sentInfo: (id: string): SessionFingerprint | null => sent.get(id) ?? null,
    /** True when the page holds a newer state of this chat than the host has (scheduled, in flight or refused). */
    dirty(session: Session) { if (stubs.has(session.id)) return false; return !sameFingerprint(sent.get(session.id), metaOf(session)); },
    /** The chats not confirmed by the host right now: what to keep if the page goes away this instant. */
    notOnHost(): Session[] {
      const list = pending ?? lastSessions;
      const frozen = pending ? pendingStubs : lastStubs;
      return list.filter(s => !stubs.has(s.id) && !frozen.has(s.id) && !sameFingerprint(sent.get(s.id), metaOf(s)));
    },
  };
}
