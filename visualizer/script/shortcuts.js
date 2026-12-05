// shortcuts.js — the keyboard shortcuts of the viewer in a dialog (from the ? of the menu bar, or the key ?). The list is made from the menus, where an
// item has its key (`.menu-key`): the dialog cannot be out of date with them; what the menus do not say (keys without an item, the mouse) is below.
'use strict';

/** What the keys do that no menu item says, and the mouse and the trackpad. Groups of { keys, label }; `handles` names the keys (event.key) that the page handles for it. */
export const EXTRA_SHORTCUTS = [
  { group: 'General', keys: '?', label: 'Show shortcuts', handles: ['?'] },
  { group: 'General', keys: 'Esc', label: 'Close dialog or pop-up', handles: ['Escape'] },
  { group: 'General', keys: 'X', label: 'Close pop-up', handles: ['x'] },
  { group: 'View', keys: 'G', label: 'Show or hide the timeline', handles: ['g'] },
  { group: 'View', keys: 'H', label: 'Hide or show the menu bar', handles: ['h'] },
  { group: 'Actions', keys: 'P', label: 'Play or pause', handles: ['p'], page: 'beta' },
  { group: 'Actions', keys: 'Tab', label: 'Next source tab', handles: ['Tab'], only: 'web', page: 'beta' },
  { group: 'Actions', keys: 'Shift+Tab', label: 'Previous source tab', handles: [], only: 'web' },
  { group: 'Actions', keys: '←, →', label: 'Previous / next simulation step or heat map iteration', handles: ['ArrowLeft', 'ArrowRight'] },
  { group: 'Actions', keys: '+, −', label: 'Expand / collapse or dive into / out of the selected region', handles: ['+', '-'] },
  { group: 'Mouse and trackpad', keys: 'Scroll, swipe', label: 'Pan', zoomLabel: 'Zoom' },
  { group: 'Mouse and trackpad', keys: 'Shift+scroll', label: 'Pan sideways' },
  { group: 'Mouse and trackpad', keys: 'Ctrl or ⌘+scroll, pinch', label: 'Zoom' },
  { group: 'Mouse and trackpad', keys: 'Drag in the timeline', label: 'Pan' },
  { group: 'Mouse and trackpad', keys: 'Shift+drag in the timeline', label: 'Zoom to the range' },
  { group: 'Mouse and trackpad', keys: 'Click a node', label: 'Show in info pane, timeline and source' },
  { group: 'Mouse and trackpad', keys: 'Shift+click a call', label: 'Also show the skeleton instance' },
  { group: 'Mouse and trackpad', keys: 'Alt+click a call', label: 'Also show a user function (repeat: the next)' },
  { group: 'Mouse and trackpad', keys: 'Right-click a node', label: 'Context menu' },
];

/** Groups of items, in the order of their first appearance: [{ group, entries: [{ keys, label }] }]. */
export function groupShortcuts(items) {
  const groups = [];
  for (const item of items) {
    let g = groups.find(x => x.group === item.group);
    if (!g) { g = { group: item.group, entries: [] }; groups.push(g); }
    g.entries.push({ keys: item.keys, label: item.label });
  }
  return groups;
}

const BETA_COLUMNS = [['View', 'Edges'], ['Nodes'], ['General', 'Actions']];
const BETA_WIDE = 'Mouse and trackpad';

/** The groups in the columns of the beta dialog, and the one that spans them below: { columns, wide }. A group without a place ends the last column. */
export function arrangeShortcuts(groups, names = BETA_COLUMNS) {
  const columns = names.map(column => column.map(name => groups.find(g => g.group === name)).filter(Boolean));
  const placed = new Set(names.flat().concat(BETA_WIDE));
  columns[columns.length - 1].push(...groups.filter(g => !placed.has(g.group)));
  return { columns, wide: groups.find(g => g.group === BETA_WIDE) };
}

function text(el) {
  const clone = el.cloneNode(true);
  clone.querySelectorAll('.menu-key, .menu-icon').forEach(function(n) { n.remove(); });
  return clone.textContent.replace(/\s+/g, ' ').trim();
}

/** The extra shortcuts of a variant of the page ('web' or 'editor') and of its profile; `page`: only that profile's menus have no item for the key. */
export const extraShortcuts = (variant, profile) => EXTRA_SHORTCUTS.filter(e => (!e.only || e.only === variant) && (!e.page || e.page === profile));

/** An entry with a `zoomLabel` has that label while the wheel zooms. */
const asScrolled = (entries, wheelZooms) => entries.map(e => wheelZooms && e.zoomLabel ? { ...e, label: e.zoomLabel } : e);

/** The shortcuts of the menus of the page (a menu is a group), and the extra ones. */
export function collectShortcuts(root, editor) {
  const variant = (editor === undefined ? document.documentElement.classList.contains('editor') : editor) ? 'editor' : 'web';
  const items = [];
  (root || document).querySelectorAll('.menu-key').forEach(function(key) {
    const button = key.closest('button');
    const menu = key.closest('.menu');
    // a menu folded into the "…" menu has its title on a submenu (menu.js)
    const folded = key.closest('.menu-overflow > .dropdown > .submenu');
    const title = folded ? folded.querySelector(':scope > .submenu-title > span') : menu && menu.querySelector(':scope > .menu-title');
    if (!button || !title || button.matches('#help-shortcuts, [data-click~="showShortcuts"]')) return;   // the dialog's own key is among the general ones
    const only = button.closest('[data-only]');
    if (only && only.dataset.only !== variant) return;
    items.push({ group: text(title), keys: key.textContent.trim(), label: text(button) });
  });
  const extras = _page.extras ?? extraShortcuts(variant, document.documentElement.dataset.profile);
  return groupShortcuts(items.concat(asScrolled(extras, _page.wheelZooms?.())));
}

// ── The dialog ────────────────────────────────────────────────────────────────

let _previousFocus = null;
let _page = {};   // { wheelZooms() }, and of a page other than the viewer { extras, columns }: its keys without a menu item, and the groups of its columns

/** A group of the dialog; with `rows`, each key and its label are wrapped in a row. */
function sectionOf(g, rows) {
  const section = document.createElement('section');
  const h = document.createElement('h3');
  h.textContent = g.group;
  section.appendChild(h);
  const dl = document.createElement('dl');
  g.entries.forEach(function(e) {
    const dt = document.createElement('dt');
    e.keys.split(/,\s*/).forEach(function(k, i) {
      if (i) dt.appendChild(document.createTextNode(' '));
      const kbd = document.createElement('kbd');
      kbd.textContent = k;
      dt.appendChild(kbd);
    });
    const dd = document.createElement('dd');
    dd.textContent = e.label;
    const parent = rows ? dl.appendChild(document.createElement('div')) : dl;
    parent.appendChild(dt);
    parent.appendChild(dd);
  });
  section.appendChild(dl);
  return section;
}

function build(modal) {
  const body = modal.querySelector('.shortcuts-body');
  body.textContent = '';
  if (document.documentElement.dataset.profile !== 'beta') {
    collectShortcuts().forEach(function(g) { body.appendChild(sectionOf(g, false)); });
    return;
  }
  const arranged = arrangeShortcuts(collectShortcuts(), _page.columns);
  arranged.columns.forEach(function(groups) {
    const column = body.appendChild(document.createElement('div'));
    groups.forEach(function(g) { column.appendChild(sectionOf(g, true)); });
  });
  if (arranged.wide) body.appendChild(sectionOf(arranged.wide, true)).classList.add('shortcuts-wide');
}

function modalEl() { return document.getElementById('shortcuts-modal'); }

export function shortcutsOpen() {
  const m = modalEl();
  return !!m && !m.hidden;
}

export function showShortcuts() {
  const m = modalEl();
  if (!m || !m.hidden) return;
  if (typeof window.menuClose === 'function') window.menuClose();
  build(m);
  _previousFocus = document.activeElement;
  m.hidden = false;
  const close = m.querySelector('.shortcuts-close');
  if (close) close.focus();
}

export function hideShortcuts() {
  const m = modalEl();
  if (!m || m.hidden) return;
  m.hidden = true;
  if (_previousFocus && typeof _previousFocus.focus === 'function') _previousFocus.focus();
  _previousFocus = null;
}

export function toggleShortcuts() {
  if (shortcutsOpen()) hideShortcuts(); else showShortcuts();
}

/** Closing: the backdrop, Esc, and the button. (Call once, when the page is made.) `page`: see _page. */
export function installShortcuts(page = {}) {
  _page = page;
  const m = modalEl();
  if (!m) return;
  m.addEventListener('click', function(event) { if (event.target === m) hideShortcuts(); });
  window.addEventListener('keydown', function(event) {
    if (event.key === 'Escape' && shortcutsOpen()) { event.preventDefault(); hideShortcuts(); }
  });
  window.showShortcuts   = showShortcuts;
  window.hideShortcuts   = hideShortcuts;
  window.toggleShortcuts = toggleShortcuts;
}
