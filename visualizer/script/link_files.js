// link_files.js — the link of files to load: pure, no DOM. The hash of the address names traces and sources by URL,
//   #trace=/t/rank0.json&trace=/t/rank1.json&source=/s/main.cpp&source=dir/util.hpp|/s/util.hpp
// Any number of each: several traces are the processes of an MPI program. A source is its URL, or NAME|URL when the name that the trace
// has for the file is not the end of the URL. A trace is a trace of the page that the URL is served to: a URL of another origin needs CORS.
'use strict';

const nameOf = url => decodeURIComponent(String(url).split(/[?#]/)[0].split('/').pop() ?? '');

function entry(value, withName) {
  const bar = withName ? value.indexOf('|') : -1;
  const url = bar < 0 ? value : value.slice(bar + 1);
  return { url, name: bar < 0 ? nameOf(url) : value.slice(0, bar) };
}

/** { traces: [{ url, name }], sources: [{ url, name }] } of a hash, or null if it names no trace. */
export function decodeFileLinks(hash) {
  const p = new URLSearchParams(String(hash ?? '').replace(/^#/, ''));
  const traces = p.getAll('trace').filter(Boolean).map(v => entry(v, false));
  if (!traces.length) return null;
  return { traces, sources: p.getAll('source').filter(Boolean).map(v => entry(v, true)) };
}

/** The hash for { traces, sources }, each a URL or { url, name }: an empty string if there is no trace. */
export function encodeFileLinks({ traces = [], sources = [] } = {}) {
  if (!traces.length) return '';
  const p = new URLSearchParams();
  for (const t of traces) p.append('trace', typeof t === 'string' ? t : t.url);
  for (const s of sources) p.append('source', typeof s === 'string' ? s : `${s.name}|${s.url}`);
  return '#' + p.toString();
}
