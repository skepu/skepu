// clear_state.js — removes what SkeVU and the designer keep in the browser: for View › Clear All State and Data, and for `?reset` in the address of a
// page. A classic script ahead of the page's others, so that `?reset` works where they fail.
(function() {
  // the origin can be shared with other sites: only keys of these names are removed
  var PREFIXES = ['skevu-', 'skepu-visualizer-'];
  var DB_NAME = 'skevu-session', STORE = 'uploads';   // as session_store.js
  var WAIT_MS = 1000;   // for the database, which a browser can leave unanswered while a background tab has it open
  var QUESTION = 'Clear all settings, layouts, notes, Designer designs and loaded files from this browser?';

  function removeKeys() {
    [function() { return localStorage; }, function() { return sessionStorage; }].forEach(function(storage) {
      try {
        var store = storage();
        for (var i = store.length - 1; i >= 0; i--) {
          var key = store.key(i);
          if (PREFIXES.some(function(p) { return key.indexOf(p) === 0; })) store.removeItem(key);
        }
      } catch (e) { /* no storage: nothing is kept */ }
    });
  }

  /**
   * Empties the database of the kept files; resolves when it has, or after WAIT_MS. It is deleted only if it lacks its store: a deletion waits for
   * every page that has the database open.
   */
  function removeFiles() {
    return new Promise(function(resolve) {
      setTimeout(resolve, WAIT_MS);
      try {
        var req = indexedDB.open(DB_NAME);
        req.onupgradeneeded = function() { req.transaction.abort(); };   // there was none: none is made
        req.onerror = function(event) { event.preventDefault(); resolve(); };
        req.onsuccess = function() {
          var db = req.result;
          if (!db.objectStoreNames.contains(STORE)) {
            db.close();
            var gone = indexedDB.deleteDatabase(DB_NAME);
            gone.onsuccess = gone.onerror = function() { resolve(); };
            return;
          }
          var all = db.transaction(STORE, 'readwrite');
          all.objectStore(STORE).clear();
          all.oncomplete = all.onabort = function() { db.close(); resolve(); };
        };
      } catch (e) { resolve(); }
    });
  }

  window.menuClearAll = function() {
    if (!confirm(QUESTION)) return Promise.resolve();
    // the keys last: the page can write until it is left
    return removeFiles().then(function() {
      removeKeys();
      location.replace(location.pathname);   // without the example of the address
    });
  };

  var query = new URLSearchParams(location.search);
  if (!query.has('reset')) return;
  // asked, as any link can have `?reset`
  if (confirm(QUESTION)) {
    removeKeys();    // before the page's scripts read them
    removeFiles();
  }
  query.delete('reset');   // a reload does not ask again
  var rest = query.toString();
  history.replaceState(history.state, '', location.pathname + (rest ? '?' + rest : '') + location.hash);
})();
