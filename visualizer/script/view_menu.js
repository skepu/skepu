// view_menu.js — index-beta.html: a right click on a view opens its entry of the View menu. The submenu of the entry is moved into the popup and back when the
// popup closes, so its items keep their ids, check marks, locks and actions. An entry without a submenu gets the item that hides the view. Help, the view's
// section of the user guide, is last.
import { State } from './state.js';
import { menuClose } from './menu.js';
import { hideContextMenu } from './context_menu.js';
import { hideTooltip } from './tooltip.js';
import { guidePage, guideShown, openGuide } from './guide_links.js';

const help = anchor => () => guidePage('skevu', anchor);

// the first that holds the pointer counts. `entry`: the ids of the View menu item, one per variant of the page; `help`: the guide's section on the view
export const VIEWS = [
  { within: '#info_window',                entry: ['menu-check-info-web', 'menu-check-info'], name: 'Info Panel', help: help('sec-info') },
  { within: '#right_pane',                 entry: ['menu-check-source-title'], name: 'Source Browser', help: help('sec-source') },
  { within: '#legend-box',                 entry: ['menu-check-legend'],       name: 'Legend', help: help('sec-legend-marks') },
  { within: '#playback-box',               entry: ['menu-check-progress'],     name: 'Playback', help: help('sec-playback') },
  { within: '#treemap-box',                entry: ['menu-check-treemap'],      name: 'Time-Spent Diagram',
    help: () => guidePage('skevu', document.querySelector('#memory-overlay:not([hidden])') ? 'sec-memory-overlay' : 'sec-hierarchy') },
  { within: '#guide-box',                  entry: ['menu-check-guide'],        name: 'User Guide' },
  { within: '#gantt-pane, #gantt-resizer', entry: ['menu-check-timeline'],     name: 'Timeline', help: help('sec-timeline') },
  { within: '#visualization',              entry: ['menu-check-graph'],        name: 'Graph', shown: () => State.settings.get('graph-mode') !== 'none',
    help: () => guidePage('skevu', State.settings.get('graph-mode') === 'circle-packing' ? 'sec-hierarchy' : 'sec-graph') },
];

/**
 * Where a submenu goes that would leave the window: `rect` is it as it opens, to the right of the item `parent`. It opens to the left if it does not fit,
 * or its menu opens that way already, and there is room; `up` is how far it moves up.
 */
export function submenuPlace(rect, parent, leftward, win) {
  return {
    left: (leftward || rect.right > win.width) && parent.left >= rect.width + 2,
    up: Math.max(0, Math.min(rect.bottom - win.height, rect.top)),
  };
}

/** Whether the point is in one of the rectangles. */
export const inRects = (x, y, rects) => Array.from(rects).some(r => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom);

function onSelection(x, y) {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed) return false;
  for (let i = 0; i < selection.rangeCount; i++) if (inRects(x, y, selection.getRangeAt(i).getClientRects())) return true;
  return false;
}

function placeSubmenus(list) {
  const menus = Array.from(list.querySelectorAll('.submenu > .dropdown'));
  const win = { width: window.innerWidth, height: window.innerHeight };
  menus.forEach(m => { m.style.display = 'block'; });   // measured while open; a menu comes before its submenus
  for (const menu of menus) {
    const parent = menu.parentElement.getBoundingClientRect();
    const place = submenuPlace(menu.getBoundingClientRect(), parent, !!menu.parentElement.closest('.opens-left'), win);
    menu.classList.toggle('opens-left', place.left);
    if (place.up) menu.style.marginTop = -place.up + 'px';
  }
  menus.forEach(m => { m.style.display = ''; });
}

export function initViewMenu() {
  if (document.documentElement.dataset.profile !== 'beta') return;
  const popup = document.createElement('div');
  popup.className = 'menu view-context';   // an open .menu: submenus and the closing by a click behave as in the menu bar
  document.body.appendChild(popup);
  let restore = null;
  popup.addEventListener('menuclose', () => { if (restore) restore(); restore = null; });

  function open(view, x, y) {
    hideContextMenu();
    menuClose();
    hideTooltip();
    const entry = view.entry.map(id => document.getElementById(id)).find(Boolean);
    if (!entry) return;
    const home = entry.classList.contains('submenu-title') ? entry.parentElement : null;
    const list = home ? home.querySelector(':scope > .dropdown') : Object.assign(document.createElement('div'), { className: 'dropdown' });
    const hide = Object.assign(document.createElement('button'), { className: 'menu-action' });
    hide.innerHTML = home ? '<span class="menu-icon"></span>' : '';
    hide.append(`${!view.shown || view.shown() ? 'Hide' : 'Show'} ${view.name}`);
    hide.addEventListener('click', () => entry.click());
    const line = () => Object.assign(document.createElement('div'), { className: 'menu-sep' });
    const added = home ? [hide, line()] : [hide];
    list.prepend(...added);
    if (view.help && guideShown()) {
      const item = Object.assign(document.createElement('button'), { className: 'menu-action' });
      item.innerHTML = home ? '<span class="menu-icon"></span>' : '';
      item.append('Help');
      item.addEventListener('click', () => openGuide(view.help()));
      const last = home ? [line(), item] : [item];
      list.append(...last);
      added.push(...last);
    }
    popup.appendChild(list);
    popup.classList.add('open');
    popup.style.left = Math.max(0, Math.min(x, window.innerWidth  - list.offsetWidth  - 2)) + 'px';
    popup.style.top  = Math.max(0, Math.min(y, window.innerHeight - list.offsetHeight - 2)) + 'px';
    placeSubmenus(list);
    restore = () => {
      added.forEach(el => el.remove());
      list.querySelectorAll('.submenu > .dropdown').forEach(m => { m.classList.remove('opens-left'); m.style.marginTop = ''; });
      if (home) home.appendChild(list); else list.remove();
    };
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
