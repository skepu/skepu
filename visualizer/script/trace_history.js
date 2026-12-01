// trace_history.js — the entries of the browser's history on the beta page: the start screen and each trace that was loaded. What is shown of a
// trace is not part of them. An entry (history.state) is { view: 'start' }, { view: 'example', slug, backend } or { view: 'files', id }.

export const START = Object.freeze({ view: 'start' });

export const sameEntry = (a, b) => !!a && !!b && a.view === b.view && a.slug === b.slug && a.backend === b.backend && a.id === b.id;

/**
 * Whether `entry`, which is now shown, goes after the `current` one as a new entry; else it takes its place, as in a page that was just opened.
 * Two uploads do not follow each other: only the files of the last one are there to go back to.
 */
export const isNewEntry = (current, entry) => !!current?.view && !sameEntry(current, entry) && !(current.view === 'files' && entry.view === 'files');
