// view_menu.js — index-beta.html: a right click on a view opens its View menu entry: the view's items for that place, the entry's submenu (moved
// into the popup and back, keeping ids, checks, locks and actions) or a Hide item, then the guide section.
import { State } from './state.js';
import { menuClose } from './menu.js';
import { hideContextMenu } from './context_menu.js';
import { clearPlaces } from './menu_place.js';
import { hideTooltip } from './tooltip.js';
import { guidePage, guideShown, openGuide } from './guide_links.js';

const help = anchor => () => guidePage('skevu', anchor);

// the first that holds the pointer counts. `entry`: the ids of the View menu item, one per variant of the page; `help`: the guide's section on the view;
// `items(x, y)`: those for a place, { label, onClick }
export const VIEWS = [
  { within: '#info_window',                entry: ['menu-check-info-web', 'menu-check-info'], name: 'Info Panel', help: help('sec-info') },
  { within: '#legend-box',                 entry: ['menu-check-legend'],       name: 'Legend', help: help('sec-legend-marks') },
  { within: '#playback-box',               entry: ['menu-check-progress'],     name: 'Playback', help: help('sec-playback') },
  { within: '#treemap-box, #pin-treemap',  entry: ['menu-check-treemap'],      name: 'Time-Spent Diagram',
    help: () => guidePage('skevu', document.querySelector('#memory-overlay:not([hidden])') ? 'sec-memory-overlay' : 'sec-hierarchy') },
  { within: '#guide-box, #pin-guide',      entry: ['menu-check-guide'],        name: 'User Guide' },
  // after the tabs that are in it
  { within: '#right_pane',                 entry: ['menu-check-source-title'], name: 'Source Browser', help: help('sec-source') },
  { within: '#gantt-pane, #gantt-resizer', entry: ['menu-check-timeline'],     name: 'Timeline', help: help('sec-timeline') },
  { within: '#visualization',              entry: ['menu-check-graph'],        name: 'Graph', shown: () => State.settings.get('graph-mode') !== 'none',
    items: (x, y) => State.graphView?.backgroundItems(x, y) ?? [],
    help: () => guidePage('skevu', State.settings.get('graph-mode') === 'circle-packing' ? 'sec-hierarchy' : 'sec-graph') },
];

/** Whether the point is in one of the rectangles. */
export const inRects = (x, y, rects) => Array.from(rects).some(r => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom);

function onSelection(x, y) {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed) return false;
  for (let i = 0; i < selection.rangeCount; i++) if (inRects(x, y, selection.getRangeAt(i).getClientRects())) return true;
  return false;
}

let withSubmenu = null;

/**
 * Shows `items` [{ label, onClick }] at (x, y), with the menu bar's `submenu` below, lent until the menu closes. False on pages without these menus.
 */
export function showMenuWith(x, y, items, submenu) {
  if (!withSubmenu || !submenu) return false;
  withSubmenu(x, y, items, submenu);
  return true;
}

export function initViewMenu() {
  if (document.documentElement.dataset.profile !== 'beta') return;
  const popup = document.createElement('div');
  popup.className = 'menu view-context';   // an open .menu: submenus and the closing by a click behave as in the menu bar
  document.body.appendChild(popup);
  let restore = null;
  popup.addEventListener('menuclose', () => { if (restore) restore(); restore = null; });

  const line = () => Object.assign(document.createElement('div'), { className: 'menu-sep' });
  /** A menu item; `indented`: in a list with check marks. */
  const action = (label, onClick, indented) => {
    const item = Object.assign(document.createElement('button'), { className: 'menu-action' });
    item.innerHTML = indented ? '<span class="menu-icon"></span>' : '';
    item.append(label);
    item.addEventListener('click', onClick);
    return item;
  };
  function clear() {
    hideContextMenu();
    menuClose();
    hideTooltip();
  }
  /** Shows `list` at (x, y); `giveBack` undoes what was done to it, when the menu closes. */
  function show(list, x, y, giveBack) {
    popup.appendChild(list);
    popup.classList.add('open');
    popup.style.left = Math.max(0, Math.min(x, window.innerWidth  - list.offsetWidth  - 2)) + 'px';
    popup.style.top  = Math.max(0, Math.min(y, window.innerHeight - list.offsetHeight - 2)) + 'px';
    list.scrollTop = 0;
    restore = giveBack;
  }

  withSubmenu = (x, y, items, submenu) => {
    clear();
    const home = submenu.parentElement, next = submenu.nextSibling;
    const list = Object.assign(document.createElement('div'), { className: 'dropdown' });
    clearPlaces(submenu.querySelector(':scope > .dropdown'));   // from the menu bar
    list.append(...items.map(i => action(i.label, i.onClick)), line(), submenu);
    show(list, x, y, () => {
      clearPlaces(list);
      home.insertBefore(submenu, next);
      list.remove();
    });
  };

  function open(view, x, y) {
    clear();
    const entry = view.entry.map(id => document.getElementById(id)).find(Boolean);
    if (!entry) return;
    const home = entry.classList.contains('submenu-title') ? entry.parentElement : null;
    const list = home ? home.querySelector(':scope > .dropdown') : Object.assign(document.createElement('div'), { className: 'dropdown' });
    const own = (view.items?.(x, y) ?? []).map(i => action(i.label, i.onClick, home));
    const hide = action(`${!view.shown || view.shown() ? 'Hide' : 'Show'} ${view.name}`, () => entry.click(), home);
    const added = [...(own.length ? [...own, line()] : []), hide, ...(home ? [line()] : [])];
    clearPlaces(list);   // from the menu bar
    list.prepend(...added);
    if (view.help && guideShown()) {
      const last = [...(home ? [line()] : []), action('Help', () => openGuide(view.help()), home)];
      list.append(...last);
      added.push(...last);
    }
    show(list, x, y, () => {
      added.forEach(el => el.remove());
      clearPlaces(list);
      if (home) home.appendChild(list); else list.remove();
    });
  }

  const isOpen = () => popup.classList.contains('open');
  const close = () => { if (isOpen()) menuClose(); };
  // as they are at the press: the browser may select a word after it
  let onSelected = false, hadSelection = false;
  document.addEventListener('pointerdown', e => {
    if (!popup.contains(e.target)) close();
    if (e.button !== 2 && !e.ctrlKey) return;
    // a menu of an earlier click goes: one that is open at 'contextmenu' is of this click
    if (!(e.target.closest && e.target.closest('#context-menu'))) hideContextMenu();
    onSelected = onSelection(e.clientX, e.clientY);
    hadSelection = !!window.getSelection() && !window.getSelection().isCollapsed;
  }, true);
  document.addEventListener('contextmenu', e => {
    const target = e.target.closest ? e.target : e.target.parentElement;
    if (popup.contains(target)) { e.preventDefault(); return; }
    const view = VIEWS.find(v => target.closest(v.within));
    // a node of the graph and the colour scale of the legend have menus of their own
    if (!view || document.querySelector('#context-menu.open')) return;
    // the browser's menu, for Copy and the like
    if (onSelected || target.closest('input, textarea, select, a[href], [contenteditable="true"]')) return;
    e.preventDefault();
    if (!hadSelection) window.getSelection()?.removeAllRanges();
    open(view, e.clientX, e.clientY);
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  document.addEventListener('wheel', e => { if (!popup.contains(e.target)) close(); }, { passive: true, capture: true });
  window.addEventListener('resize', close);
  window.addEventListener('blur', close);
}
