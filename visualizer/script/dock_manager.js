// dock_manager.js — one layout for the docked views of index-beta.html (dock_layout.js), so that none covers another. A view places itself where its dock has
// it, then asks for the layout, which moves the docked views that are in each other's way. A floating view takes no part and may cover anything.
//
// The setting 'dock-order' has the views by priority: the first keeps its place. A view that is dragged or has just been shown goes last. One that is sized where
// its dock has it goes first, so that the others give way along their edges; its size stops where they have no room left.
import { State } from './state.js';
import { GAP } from './legend_place.js';
import { freeArea } from './float_area.js';
import { resolveDocks, largestFit, preferredRect } from './dock_layout.js';

const views = new Map();   // id -> { item(free): the layout's item without its id, or null; apply(rect) }
let sizing = null;         // the view that is sized now
let running = false;

/** `item()` is null for a view that is hidden or floating; `apply` moves the view to its rectangle in the container. */
export function registerDock(id, view) { views.set(id, view); }

function order() {
  const stored = State.settings.get('dock-order').split(',').filter(id => views.has(id));
  return [...stored, ...[...views.keys()].filter(id => !stored.includes(id))];
}

function reorder(id, first) {
  const rest = order().filter(other => other !== id);
  State.settings.set('dock-order', (first ? [id, ...rest] : [...rest, id]).join(','));
}

/** The view gives way to the others from now on. */
export function dockLast(id) { reorder(id, false); }

/** The view is sized: it stays where it is, and the others give way without changing their size. */
export function beginDockSizing(id) {
  const container = document.querySelector('.outer_container');
  if (!container) return;
  const free = freeArea(container), list = items(free), item = list.find(i => i.id === id);
  if (item && !item.fixed) {
    const wanted = preferredRect(item, free), at = resolveDocks(list, free, GAP).get(id);
    if (Math.abs(at.x - wanted.x) <= 1 && Math.abs(at.y - wanted.y) <= 1) reorder(id, true);   // one that has given way would move back over what it gave way to
  }
  sizing = id;
}
export function endDockSizing() { sizing = null; layoutDocks(); }

function items(free, replaced) {
  return order().map(id => {
    const item = replaced && replaced.id === id ? replaced : views.get(id).item(free);
    return item && { ...item, id, shrink: item.shrink && (!sizing || sizing === id) };
  }).filter(Boolean);
}

export function layoutDocks() {
  const container = document.querySelector('.outer_container');
  if (running || !container) return;
  running = true;
  try {
    const free = freeArea(container);
    for (const [id, rect] of resolveDocks(items(free), free, GAP)) views.get(id).apply?.(rect);
  } finally { running = false; }
}

/** How far each view that is not stretched lies from where its dock alone would have it: id -> { dx, dy }. */
function givenWay(list, placed, free) {
  return new Map(list.filter(item => !item.fixed && !item.dock.edge).map(item => {
    const wanted = preferredRect(item, free), at = placed.get(item.id);
    return [item.id, { dx: at.x - wanted.x, dy: at.y - wanted.y }];
  }));
}

/** Whether a view that had given way by `was` and now by `now` is where it may be: the sized one where it was, another one along the same direction. */
function keeps(was, now, sized) {
  if (!was) return true;
  const sameX = Math.abs(now.dx - was.dx) <= 1, sameY = Math.abs(now.dy - was.dy) <= 1;
  if (sized) return sameX && sameY;
  if (Math.abs(was.dy) > 1) return sameX;
  return Math.abs(was.dx) > 1 ? sameY : true;
}

/**
 * The size, from `from` toward `to` ({ w, h }), that the view `id` can be given: every docked view has room, the sized one stays where it is, and one that
 * gives way does so up or down, or sideways, as it already has; `itemAt(size)` is its item at a size. `to` if it is not docked.
 */
export function fitDockSize(id, from, to, itemAt) {
  const container = document.querySelector('.outer_container');
  if (!itemAt(to) || !container) return to;
  const free = freeArea(container);
  const trial = size => {
    const list = items(free, { ...itemAt(size), id }), placed = resolveDocks(list, free, GAP);
    return { room: [...placed.values()].every(rect => !rect.overlap), moved: givenWay(list, placed, free) };
  };
  const start = trial(from);
  const fits = size => {
    const t = trial(size);
    return t.room && [...t.moved].every(([view, now]) => keeps(start.moved.get(view), now, view === id));
  };
  return start.room ? largestFit(from, to, fits) : to;
}
