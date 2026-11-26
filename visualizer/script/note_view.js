// note_view.js — notes on the beta page: the Notes menu and the floating editor, which opens by a note, clear of the info panel.
'use strict';

import { NOTE_TINTS, noteFirstLine } from './graph_style.js';
import { enableMenuItem } from './menu.js';
import { noteStore } from './session_store.js';
import { windowSpot } from './note_place.js';

const SLIDE_MS = 250;   // the info panel has slid in

const title = name => name[0].toUpperCase() + name.slice(1);

/** Gives `el` the look of a tint: the style sheet picks the colors of the theme. */
function tinted(el, name) {
  const { fill, stroke } = NOTE_TINTS[name];
  el.classList.add('note-tint');
  el.title = title(name);
  [fill[0], stroke[0], fill[1], stroke[1]].forEach((color, i) => el.style.setProperty(['--fill', '--stroke', '--fill-dark', '--stroke-dark'][i], color));
  return el;
}

/** Disables a menu item that would do nothing, and says why. */
function offer(item, on, why) {
  enableMenuItem(item, on);
  item.title = on ? '' : why;
}

function download(fileName, content) {
  const url = URL.createObjectURL(new Blob([content], { type: fileName.endsWith('.md') ? 'text/markdown' : 'application/json' }));
  Object.assign(document.createElement('a'), { href: url, download: fileName }).click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/**
 * `view`: GraphView; `call(payload)`: the worker's 'note'; `notes()`: [{ id, anchor_id, of, text, tint }]; `onChange()`: added or removed;
 * `onAdd(note)`; `onEdit(id, changes)` (null: removed); `onPick(note, source, iterIdx)`: icon clicked. Returns { add(ele, at),
 * addAt(nodeId, point, source, iterIdx), items(nodeId, point, source, iterIdx), open(ele), pick(id, rect, source, iterIdx), remove(id),
 * close(), entry(note) }, or null without the window and menu.
 */
export function initNotes({ view, call, notes, onChange, onAdd, onEdit, onPick, onError }) {
  const box = document.getElementById('note-box'), head = document.getElementById('note-head');
  const heading = document.getElementById('note-heading'), text = document.getElementById('note-text');
  const tints = document.getElementById('note-tints');
  if (!box || !head || !heading || !text || !tints || !document.getElementById('menu-notes')) return null;
  let shown = null;    // the id of the note in the window
  let target = null;   // () => the box of what it was opened by, in the page, while it is where it was opened

  let pending = 0;   // changes that the worker has not answered
  /** A call that changes the notes: the change is kept. */
  const edit = payload => {
    pending++;
    return call(payload).then(result => { if (result.kept) noteStore.keep(result.kept); return result; }).finally(() => pending--);
  };
  // the browser asks before the page is left only while a change is not kept
  window.addEventListener('beforeunload', e => {
    if (!pending && noteStore.complete()) return;
    e.preventDefault();
    e.returnValue = '';
  });

  const swatches = Object.keys(NOTE_TINTS).map(name => {
    const swatch = tinted(document.createElement('button'), name);
    swatch.setAttribute('aria-label', title(name));
    swatch.dataset.tint = name;
    swatch.addEventListener('click', () => { change({ tint: name }); mark(name); });
    return swatch;
  });
  tints.replaceChildren(...swatches);
  tints.addEventListener('pointerdown', e => e.preventDefault());   // the text keeps the focus

  const mark = tint => swatches.forEach(s => s.setAttribute('aria-pressed', String(s.dataset.tint === tint)));

  /** `changes`: { text } or { tint } of the note in the window. */
  function change(changes) {
    view.setNote(shown, changes);
    onEdit(shown, changes);
    edit({ action: 'set', noteId: shown, ...changes }).then(({ found }) => { if (!found) close(); }).catch(onError);
  }

  /** Moves the window to (x, y), inside the page. */
  function moveTo(x, y) {
    box.style.left = Math.max(0, Math.min(x, window.innerWidth - box.offsetWidth)) + 'px';
    box.style.top = Math.max(0, Math.min(y, window.innerHeight - box.offsetHeight)) + 'px';
  }

  function close() {
    shown = target = null;
    box.hidden = true;
  }

  const info = document.getElementById('info_window');
  let clearOf = [];   // ids of views that the open window does not cover either
  const covered = () => [...(info?.classList.contains('info-open') ? [info.firstElementChild] : []), ...clearOf.map(id => document.getElementById(id))].map(e => e.getBoundingClientRect());

  /** Moves the window beside what `by()` is the box of, clear of the info panel. */
  function placeBy(by) {
    const { x, y } = windowSpot(by(), { w: box.offsetWidth, h: box.offsetHeight }, { width: window.innerWidth, height: window.innerHeight }, covered());
    moveTo(x, y);
  }

  // the panel opens after the window, which then gets out of its way, unless it has been dragged
  if (info) {
    let wasOpen = false;
    new MutationObserver(() => {
      const isOpen = info.classList.contains('info-open');
      if (isOpen && !wasOpen) setTimeout(() => { if (target) placeBy(target); }, SLIDE_MS);
      wasOpen = isOpen;
    }).observe(info, { attributes: true, attributeFilter: ['class'] });
  }

  /** Opens the window of a note beside what `by()` is the box of, and clear of the views `keep`. */
  function openBy(note, by, keep = []) {
    clearOf = keep;
    shown = note.id;
    heading.textContent = note.of ? 'Note: ' + note.of : 'Note';
    text.value = note.text;
    mark(note.tint);
    box.hidden = false;
    target = by;
    placeBy(by);
    text.focus();
  }

  /** Opens the window beside the node of a note in the graph. */
  function open(ele) {
    openBy({ id: ele.data('note_id'), of: ele.data('of'), text: ele.data('text'), tint: ele.data('tint') }, () => {
      const at = ele.renderedBoundingBox(), graph = ele.cy().container().getBoundingClientRect();
      return { left: graph.left + at.x1, top: graph.top + at.y1, right: graph.left + at.x2, bottom: graph.top + at.y2 };
    });
  }

  /** A click on the icon of a note at `rect`: as a click on the note in the graph. */
  function pick(id, rect, source, iterIdx) {
    const note = notes().find(n => n.id === id);
    if (!note) return;
    onPick(note, source, iterIdx);
    openBy(note, () => rect, source === 'gantt' ? ['gantt-pane'] : []);   // the bars around the icon stay in sight
  }

  /** Makes a note of a node, or of the program (`nodeId` null), which the graph puts at `at` if it has no other place. Resolves with its id. */
  function create(nodeId, at) {
    return edit({ action: 'add', nodeId }).then(({ node, edge }) => {
      view.addNote(node, edge, at);
      const { note_id: id, anchor_id, of, text: noteText, tint } = node.data;
      onAdd({ id, anchor_id, of, text: noteText, tint });
      onChange();
      return id;
    });
  }

  /** Adds a note to a node of the graph, or to the program (`ele` null) at the place `at` of the graph, and opens its window. */
  function add(ele, at) {
    create(ele ? ele.id() : null, at).then(id => view.revealNote(id, open, true)).catch(onError);
  }

  /** Adds a note from the view `source`, and opens its window at `point` of the page. */
  function addAt(nodeId, point, source, iterIdx) {
    const rect = { left: point.x, right: point.x, top: point.y, bottom: point.y };
    create(nodeId).then(id => pick(id, rect, source, iterIdx)).catch(onError);
  }

  /** The menu's Add Note. Circle Packing has no node for a note: the window opens by its icon, or by the menu. */
  function addToTarget() {
    const { ele, why } = view.noteTarget();
    if (why) return;
    if (view.settings.get('graph-mode') !== 'circle-packing') { add(ele); return; }
    create(null).then(id => pick(id, view.hierarchyView.noteRect(id) ?? menu.getBoundingClientRect(), 'treemap')).catch(onError);
  }

  /** The items of the menu of a node in the view `source`. */
  const items = (nodeId, point, source, iterIdx) => [{ label: 'Add Note', onClick: () => addAt(nodeId, point, source, iterIdx) }];

  function remove(id) {
    edit({ action: 'remove', noteId: id }).then(() => {
      view.removeNote(id);
      onEdit(id, null);
      if (shown === id) close();
      onChange();
    }).catch(onError);
  }

  text.addEventListener('input', () => change({ text: text.value }));
  document.getElementById('note-close')?.addEventListener('click', close);
  document.getElementById('note-delete')?.addEventListener('click', () => remove(shown));
  box.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); close(); } });
  // a press outside closes it, except in the info panel; captured, as views stop the event
  document.addEventListener('pointerdown', e => { if (!box.hidden && !box.contains(e.target) && !info?.contains(e.target)) close(); }, true);
  window.addEventListener('blur', () => { if (document.activeElement?.tagName === 'IFRAME') close(); });   // a press in a frame (the user guide)

  // dragged by the heading
  let grab = null;
  head.addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.target.closest('button')) return;
    e.preventDefault();
    target = null;
    const b = box.getBoundingClientRect();
    grab = { x: e.clientX - b.left, y: e.clientY - b.top };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener('pointermove', e => { if (grab) moveTo(e.clientX - grab.x, e.clientY - grab.y); });
  const release = () => { grab = null; };
  head.addEventListener('pointerup', release);
  head.addEventListener('pointercancel', release);
  window.addEventListener('resize', () => { if (!box.hidden) moveTo(box.offsetLeft, box.offsetTop); });

  // ── The Notes menu ──

  const menu = document.getElementById('menu-notes'), list = document.getElementById('menu-note-list');
  const [addItem, removeItem, traceItem, markdownItem] = ['add', 'remove', 'save-trace', 'save-markdown'].map(name => document.getElementById('menu-note-' + name));

  /** The entry of a note in a list: its tint and first line; a note that the graph does not show cannot be picked. */
  function entry({ id, text: noteText, tint }) {
    const item = Object.assign(document.createElement('button'), { className: 'note-entry' });
    const line = noteFirstLine(noteText);
    item.append(tinted(document.createElement('span'), tint),
      Object.assign(document.createElement('span'), { className: line ? 'note-entry-text' : 'note-entry-text empty', textContent: line || 'Empty note' }));
    offer(item, !!view.noteElement(id), 'Not in the graph');
    item.addEventListener('click', () => view.revealNote(id, open));
    return item;
  }

  /** The item of the menu's list, which also names the node. */
  function listItem(note) {
    const item = entry(note);
    item.classList.add('menu-action');
    item.append(Object.assign(document.createElement('span'), { className: 'note-entry-of', textContent: note.of }));
    return item;
  }

  function fillList() {
    call({ action: 'list' }).then(({ notes, fileDiffers }) => {
      const none = Object.assign(document.createElement('button'), { className: 'menu-action', textContent: 'No notes', disabled: true });
      list.replaceChildren(...(notes.length ? notes.map(listItem) : [none]));
      offer(traceItem, fileDiffers, 'No notes');
      offer(markdownItem, notes.length > 0, 'No notes');
    }).catch(onError);
  }

  menu.addEventListener('menuopen', () => {
    const { why } = view.noteTarget();
    offer(addItem, !why, why);
    offer(removeItem, !!view.highlightedNote(), 'Select a note');
    fillList();
  });
  addItem.addEventListener('click', addToTarget);
  removeItem.addEventListener('click', () => { const ele = view.highlightedNote(); if (ele) remove(ele.data('note_id')); });
  for (const [item, action] of [[traceItem, 'saveTrace'], [markdownItem, 'saveMarkdown']])
    item.addEventListener('click', () => call({ action }).then(({ fileName, content }) => download(fileName, content)).catch(onError));

  return { add, addAt, items, open, pick, remove, close, entry };
}
