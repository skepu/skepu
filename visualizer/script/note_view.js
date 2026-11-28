// note_view.js — notes on the beta page: the Notes menu and the editor (note_window.js), whose changes the worker makes and the store keeps.
'use strict';

import { createNoteWindow, noteEntry, noteListItem, noNotes, offer } from './note_window.js';
import { noteStore } from './session_store.js';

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
  const menu = document.getElementById('menu-notes'), list = document.getElementById('menu-note-list');
  if (!menu) return null;
  const editor = createNoteWindow({ onChange: change, onDelete: remove });
  if (!editor) return null;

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

  /** `changes`: { text } or { tint } of the note `id`. */
  function change(id, changes) {
    view.setNote(id, changes);
    onEdit(id, changes);
    edit({ action: 'set', noteId: id, ...changes }).then(({ found }) => { if (!found) editor.close(); }).catch(onError);
  }

  /** Opens the window beside the node of a note in the graph. */
  function open(ele) {
    editor.open({ id: ele.data('note_id'), of: ele.data('of'), text: ele.data('text'), tint: ele.data('tint') }, () => {
      const at = ele.renderedBoundingBox(), graph = ele.cy().container().getBoundingClientRect();
      return { left: graph.left + at.x1, top: graph.top + at.y1, right: graph.left + at.x2, bottom: graph.top + at.y2 };
    });
  }

  /** A click on the icon of a note at `rect`: as a click on the note in the graph. */
  function pick(id, rect, source, iterIdx) {
    const note = notes().find(n => n.id === id);
    if (!note) return;
    onPick(note, source, iterIdx);
    editor.open(note, () => rect, source === 'gantt' ? ['gantt-pane'] : []);   // the bars around the icon stay in sight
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
      if (editor.shown === id) editor.close();
      onChange();
    }).catch(onError);
  }

  // ── The Notes menu ──

  const [addItem, removeItem, traceItem, markdownItem] = ['add', 'remove', 'save-trace', 'save-markdown'].map(name => document.getElementById('menu-note-' + name));

  /** The entry of a note in the info panel; one that the graph does not show cannot be picked. */
  const entry = note => shownOnly(noteEntry(note, () => view.revealNote(note.id, open)), note.id);

  function shownOnly(item, id) {
    offer(item, !!view.noteElement(id), 'Not in the graph');
    return item;
  }

  function fillList() {
    call({ action: 'list' }).then(({ notes, fileDiffers }) => {
      const items = notes.map(note => shownOnly(noteListItem(note, () => view.revealNote(note.id, open)), note.id));
      list.replaceChildren(...(items.length ? items : [noNotes()]));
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

  return { add, addAt, items, open, pick, remove, close: editor.close, entry };
}
