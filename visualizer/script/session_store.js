// session_store.js — what the browser keeps; nothing leaves it, and without storage nothing is kept or fails. A tab's uploaded files are kept for
// reloads in IndexedDB under a sessionStorage id (shared by a duplicated tab), and entries older than a day are removed on open. Trace notes
// stay in localStorage until removed.
'use strict';

export const DB_NAME = 'skevu-session';
export const STORE   = 'uploads';
export const SESSION_KEY = 'skevu-session-id';
export const MAX_AGE_MS  = 24 * 60 * 60 * 1000;

/** The id of this tab's session (made the first time). */
export function sessionId(storage, makeId) {
  let id = null;
  try { id = storage.getItem(SESSION_KEY); } catch (e) { /* no storage */ }
  if (!id) {
    id = makeId();
    try { storage.setItem(SESSION_KEY, id); } catch (e) { /* no storage: the id lasts until the page does */ }
  }
  return id;
}

function request(req) {
  return new Promise((resolve, reject) => { req.onsuccess = () => resolve(req.result); req.onerror = () => reject(req.error); });
}

function open(idb) {
  return new Promise((resolve, reject) => {
    const req = idb.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'sid' });
    req.onsuccess = () => resolve(req.result);
    req.onerror   = () => reject(req.error);
  });
}

/**
 * The store of a session: { save({trace, cpp, zip}), restore(), forget() }. `idb` is an IDBFactory, `now` a clock (for the tests).
 * Every call resolves (to null or nothing) when the database cannot be used.
 */
export function createSessionStore(idb, sid, now = Date.now) {
  let db = null;
  async function store(mode) {
    if (!db) {
      const opened = await open(idb);
      opened.onversionchange = () => { opened.close(); db = null; };   // the database is being deleted (clear_state.js)
      db = opened;
      // what is older than a day is not any tab's any more
      const all = db.transaction(STORE, 'readwrite').objectStore(STORE);
      const records = await request(all.getAll());
      for (const r of records) if (now() - r.saved > MAX_AGE_MS) all.delete(r.sid);
    }
    return db.transaction(STORE, mode).objectStore(STORE);
  }
  const safe = async (fn) => { try { return await fn(); } catch (e) { return null; } };
  return {
    save: (files) => safe(async () => { await request((await store('readwrite')).put({ sid, saved: now(), ...files })); }),
    restore: () => safe(async () => (await request((await store('readonly')).get(sid))) ?? null),
    forget: () => safe(async () => { await request((await store('readwrite')).delete(sid)); }),
  };
}

// ── Notes ────────────────────────────────────────────────────────────────────

const NOTES_KEY = 'skevu-notes:';

/**
 * Changes to the notes of trace files, by file mark (notes.js: traceMark): { uid: note, or null if removed }. Kept in `storage()`, shared by
 * tabs, and in the page where storage refuses them.
 */
export function createNoteStore(storage) {
  const here = new Map();
  const unwritten = new Set();   // marks whose changes storage did not take
  function changes(mark) {
    if (!unwritten.has(mark)) {
      try { return { ...JSON.parse(storage().getItem(NOTES_KEY + mark))?.changes }; } catch (e) { /* no storage, or not an entry */ }
    }
    return { ...here.get(mark) };
  }
  return {
    /** The changes to a trace, or null. */
    kept(mark) {
      const all = changes(mark);
      return Object.keys(all).length ? all : null;
    },
    /** Keeps a change; the removal of a note that the file does not have leaves nothing to keep. */
    keep({ mark, uid, note, inFile }) {
      const all = changes(mark);
      if (note === null && !inFile) delete all[uid]; else all[uid] = note;
      here.set(mark, all);
      try {
        if (Object.keys(all).length) storage().setItem(NOTES_KEY + mark, JSON.stringify({ changes: all }));
        else storage().removeItem(NOTES_KEY + mark);
        unwritten.delete(mark);
      } catch (e) { unwritten.add(mark); }   // no storage, or full
    },
    /** Whether storage has all that has been kept. */
    complete: () => !unwritten.size,
  };
}

/** That of this browser. */
export const noteStore = createNoteStore(() => localStorage);
