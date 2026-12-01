// start_screen.js — index-beta.html with no trace loaded (class start-screen on <html>: early.js, worker-loader.js): files dropped on the page
// or chosen are loaded as soon as a trace is among them (ready), and the tiles open examples.
import { menuToggle } from './menu.js';
import { placeSubmenusAt } from './menu_place.js';

const SOURCE = /\.(cpp|hpp|py)$/i, TRACE = /\.(json|skevu)$/i, ZIP = /\.zip$/i;
const COMMAND = 'make TRACE=1 run/';   // the program's name is typed after it
const LABELS = { trace: 'Traces', cpp: 'Sources', zip: 'Snapshots' };
// what the button of a kind chooses, and a click beside them
const PICKERS = {
  trace: { accept: '.json,.skevu',   multiple: true },
  cpp:   { accept: '.cpp,.hpp,.py',  multiple: true },
  zip:   { accept: '.zip',           multiple: false },
  any:   { accept: '.json,.skevu,.cpp,.hpp,.py,.zip', multiple: true },
};

/** Files by what they are. Several traces: those of the processes of an MPI program. */
export function sortFiles(files) {
  const all = Array.from(files);
  return {
    traces: all.filter(f => TRACE.test(f.name)),
    cpp:    all.filter(f => SOURCE.test(f.name)),
    zip:    all.find(f => ZIP.test(f.name)) ?? null,
    other:  all.filter(f => !TRACE.test(f.name) && !SOURCE.test(f.name) && !ZIP.test(f.name)),
  };
}

/** The files that wait to be loaded, after `added`: a source replaces the one of its name, traces and an archive those before. */
export function collect(waiting, added) {
  const cpp = new Map([...waiting.cpp, ...added.cpp].map(f => [f.name, f]));
  return { traces: added.traces.length ? added.traces : waiting.traces, cpp: [...cpp.values()], zip: added.zip ?? waiting.zip };
}

/**
 * Whether the files that wait are loaded now that `added` is among them. A trace chosen by the button of the traces (`byTraceButton`) waits
 * for sources, which are seldom in its directory.
 */
export const ready = (waiting, added, byTraceButton) =>
  waiting.traces.length > 0 && (waiting.cpp.length > 0 || (!byTraceButton && added.traces.length > 0));

const nothing = () => ({ traces: [], cpp: [], zip: null });

const GIVES_WAY = ['no-logo', 'no-examples'];   // on a screen that is too small, in this order

/** Leaves out one part more at a time until `fits()`; `leaveOut(name, on)` does. */
export function fit(leaveOut, fits) {
  for (const name of GIVES_WAY) leaveOut(name, false);
  for (const name of GIVES_WAY) {
    if (fits()) return;
    leaveOut(name, true);
  }
}

function init(screen) {
  const html = document.documentElement;
  const shown = () => html.classList.contains('start-screen');
  const input = document.getElementById('start-files');
  let waiting = nothing(), loading = false;

  const loadRow = screen.querySelector('.start-load-row');
  const refit = () => fit((name, on) => screen.classList.toggle(name, on), () => screen.scrollHeight <= screen.clientHeight && screen.scrollWidth <= screen.clientWidth);
  new ResizeObserver(refit).observe(screen);
  new MutationObserver(refit).observe(screen.querySelector('.start-guide'), { attributes: true, attributeFilter: ['hidden'] });   // the guide is found later

  function mark() {
    const counts = { trace: waiting.traces.length, cpp: waiting.cpp.length, zip: waiting.zip ? 1 : 0 };
    const wanted = { trace: !counts.trace && (counts.cpp > 0 || counts.zip > 0), cpp: counts.trace > 0 && !counts.cpp, zip: false };
    for (const [kind, label] of Object.entries(LABELS)) {
      const item = screen.querySelector(`[data-kind="${kind}"]`);
      item.classList.toggle('done', counts[kind] > 0);
      item.classList.toggle('wanted', wanted[kind]);
      item.querySelector('.start-label').textContent = kind !== 'zip' && counts[kind] ? `${label} (${counts[kind]})` : label;
    }
    loadRow.hidden = !counts.trace;
    refit();
  }

  async function load() {
    if (loading) return;
    loading = true;
    screen.classList.add('loading');
    const { traces, cpp, zip } = waiting;
    await window.loadFiles(null, null, { trace: traces.length > 1 ? traces : traces[0], cpp, zip });
    loading = false;
    screen.classList.remove('loading');
    if (shown()) { waiting = { ...waiting, traces: [] }; mark(); }   // it did not load: another trace can be chosen
  }

  function add(files, byTraceButton = false) {
    if (loading) return;
    const sorted = sortFiles(files);
    if (sorted.other.length) window.showAlert?.('Not a trace, source or snapshot file: ' + sorted.other.map(f => f.name).join(', '));
    else window.clearAlert?.();
    waiting = collect(waiting, sorted);
    mark();
    if (ready(waiting, sorted, byTraceButton)) load();
  }

  let picking = 'any';
  document.getElementById('start-drop').addEventListener('click', e => {
    if (e.target.closest('.start-load-row')) { if (e.target.closest('#start-load')) load(); return; }
    picking = e.target.closest('.start-kind')?.dataset.kind ?? 'any';
    Object.assign(input, PICKERS[picking]);
    input.click();
  });
  input.addEventListener('change', () => { const files = Array.from(input.files); input.value = ''; add(files, picking === 'trace'); });

  // the whole page takes a drop; without this the browser would open the file in place of the page
  const dragged = e => shown() && Array.from(e.dataTransfer?.types ?? []).includes('Files');
  const over = on => html.classList.toggle('start-dragging', on);
  document.addEventListener('dragover', e => { if (dragged(e)) { e.preventDefault(); over(true); } });
  document.addEventListener('dragleave', e => { if (!e.relatedTarget) over(false); });
  document.addEventListener('drop', e => { if (dragged(e)) { e.preventDefault(); over(false); add(e.dataTransfer.files); } });

  const copy = document.getElementById('start-copy');
  copy.addEventListener('click', () => {
    navigator.clipboard?.writeText(COMMAND).then(() => {
      copy.classList.add('done');
      setTimeout(() => copy.classList.remove('done'), 1500);
    }, () => {});
  });

  screen.querySelectorAll('[data-example]').forEach(tile => tile.addEventListener('click', async () => {
    await window.loadExampleBySlug(tile.dataset.example, tile.dataset.backend);
    if (!shown() && tile.dataset.view) window.openView(tile.dataset.view);   // still shown: it did not load
  }));

  // All: the Examples submenu of the Trace menu
  document.getElementById('start-all').addEventListener('click', e => {
    const bar = document.getElementById('menubar');
    if (bar.classList.contains('menubar-collapsed')) window.toggleMenubar();
    const examples = document.getElementById('menu-examples');
    if (!examples) return;
    menuToggle(e, examples.closest('.menu').querySelector('.menu-title'));
    // from the outermost submenu: a narrow bar has the Trace menu as one (menu.js)
    const path = [];
    for (let s = examples; s; s = s.parentElement.closest('.submenu')) path.unshift(s);
    for (const s of path) {
      s.classList.add('menu-hot');
      placeSubmenusAt(s.querySelector(':scope > .submenu-title'));
    }
  });

  // the menus that need a trace take no focus either
  // and the files that wait are forgotten when a trace is shown
  const sync = () => {
    document.querySelectorAll('#menubar [data-trace-menu]').forEach(menu => { menu.inert = shown(); });
    if (!shown() && (waiting.traces.length || waiting.cpp.length || waiting.zip)) { waiting = nothing(); mark(); }
  };
  new MutationObserver(sync).observe(html, { attributes: true, attributeFilter: ['class'] });
  sync();
}

const screen = globalThis.document?.getElementById('start-screen');
if (screen) init(screen);
