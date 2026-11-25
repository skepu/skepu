// legend_float.js — the legend of index-beta.html is dragged anywhere on it out of its place at the bottom left and stays where it is dropped. Near the
// left edge of the window the whole legend turns to stand vertically along it. The place is the setting 'legend-float': "x,y,v" (px in the container,
// v 1: vertical), a corner, an edge or a side of the free area (legend_place.js), empty: its own place. Docked, it keeps clear of the other views (dock_manager.js).
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { GAP, parsePlace, formatPlace, clampPlace, decideDock, decideSide, dockKey, dockSpan, dockPlace } from './legend_place.js';
import { registerDock, layoutDocks, dockLast, beginDockSizing, endDockSizing, fitDockSize } from './dock_manager.js';
import { freeArea as freeAreaOf } from './float_area.js';

const SNAP_IN = 48;      // the pointer this near the left edge: vertical
const SNAP_OUT = 96;     // and horizontal again beyond this
const CORNER_IN = 60;    // a corner of the legend this near the same corner of the free area: docked there
const CORNER_OUT = 90;   // and free again beyond this
const SIDE_IN = 24, SIDE_OUT = 40;   // the same for a side, away from the corners
const MIN_W = 160;       // the legend, at least
const DRAG_PX = 5;       // the pointer moves this far before a press on the legend is a drag and not a click

const isDocked = place => !!place && !!(place.corner || place.edge || place.side);

export function initLegendFloat() {
  const box = document.getElementById('legend-box');
  const container = document.querySelector('.outer_container');
  const legend = document.getElementById('legend');
  const widthLine = document.getElementById('legend-width-line');
  if (!box || !legend || !widthLine || !container) return;
  const customWidth = () => State.settings.get('legend-width') > 0;
  let current = null;   // the place applied now

  // the box as it lies on the page
  const extent = vertical => vertical ? { w: box.offsetHeight, h: box.offsetWidth } : { w: box.offsetWidth, h: box.offsetHeight };

  const freeArea = () => freeAreaOf(container);

  // the end of the legend that the width line is at: the right one, or (the line on the left, which a vertical legend has at the bottom) where the legend
  // is held at the other end
  const flipped = place => !!place && !!place.corner && (place.vertical ? place.corner === 'tl' : place.corner[1] === 'r');

  function widthStyle() {
    const w = +State.settings.get('legend-width');
    box.style.width = w > 0 ? w + 'px' : '';
  }

  function apply(place) {
    current = place;
    box.classList.toggle('floating', !!place);
    box.classList.toggle('vertical', !!place && place.vertical);
    box.classList.toggle('dock-right', flipped(place));
    box.classList.toggle('spanned', !!place && !!place.edge);
    box.dataset.dock = place && place.corner ? 'corner:' + place.corner : place && place.edge ? 'edge:' + place.edge : place && place.side ? 'side:' + place.side : '';   // panzoom.js: the graph keeps clear of a docked one
    if (!(place && place.edge)) widthStyle();
    if (!place) { for (const p of ['left', 'top', 'maxWidth', 'transform']) box.style[p] = ''; return; }
    if (!isDocked(place)) box.style.maxWidth = customWidth() ? '' : (place.vertical ? container.clientHeight - 2 * GAP : container.clientWidth * 0.6) + 'px';
    box.style.left = place.x + 'px';
    box.style.top = place.y + 'px';
    box.style.transform = place.vertical ? `translateY(${box.offsetWidth}px) rotate(-90deg)` : '';
  }

  function place(raw) {
    if (isDocked(raw)) {
      // measured as it lies there: floating, which sizes it differently from its place in the column
      const free = freeArea();
      const span = dockSpan(raw, free);
      box.classList.add('floating');
      box.style.transform = '';
      if (span) box.style.width = span + 'px'; else widthStyle();
      const room = raw.vertical ? free.y2 - free.y1 : free.x2 - free.x1;
      box.style.maxWidth = span || customWidth() ? '' : room + 'px';
      const pos = dockPlace(raw, free, box.offsetWidth, box.offsetHeight);
      apply({ ...pos, vertical: !!raw.vertical, corner: raw.corner, edge: raw.edge, side: raw.side, at: raw.at });
    } else {
      const { w, h } = extent(raw.vertical);
      apply(clampPlace(raw, w, h, container.clientWidth, container.clientHeight));
    }
    layoutDocks();
  }

  // The legend in the layout of the docked views: in its own place at the bottom left it does not move; docked it gives way but keeps its size, except
  // along an edge that it is stretched on
  function layoutItem() {
    if (!box.offsetWidth) return null;   // closed
    if (!current) {
      const c = container.getBoundingClientRect(), b = box.getBoundingClientRect();
      return { fixed: { x: b.left - c.left, y: b.top - c.top, w: b.width, h: b.height } };
    }
    if (!isDocked(current)) return null;
    const { w, h } = extent(current.vertical);
    return { dock: current, w, h, minW: current.vertical ? w : MIN_W, minH: current.vertical ? MIN_W : h, shrink: false };
  }
  function layoutApply(rect) {
    if (!isDocked(current)) return;
    if (current.edge) box.style.width = Math.round(current.vertical ? rect.h : rect.w) + 'px';
    box.style.left = rect.x + 'px';
    box.style.top = rect.y + 'px';
    box.style.transform = current.vertical ? `translateY(${box.offsetWidth}px) rotate(-90deg)` : '';
  }

  function applyWidth() {
    widthStyle();
    if (current) place(current);
  }

  function dockHome() { apply(null); layoutDocks(); }
  function restore() { const p = parsePlace(State.settings.get('legend-float')); if (p) place(p); else dockHome(); }

  // The legend is moved by a drag anywhere on it. `grab` is where it was taken, in the legend's own (unturned) coordinates, and stays under the pointer.
  let press = null, start = false, moved = false;
  const grabPoint = e => {
    const b = box.getBoundingClientRect(), dx = e.clientX - b.left, dy = e.clientY - b.top;
    return current && current.vertical ? { x: box.offsetWidth - dy, y: dx } : { x: dx, y: dy };
  };
  legend.addEventListener('pointerdown', e => {
    if (e.button !== 0 || (e.target.closest && e.target.closest('input, select, button'))) return;
    e.preventDefault();   // no text selection while dragging
    press = { x: e.clientX, y: e.clientY, id: e.pointerId, grab: grabPoint(e) };
    // on the document: a quick move leaves the legend before the first event is seen there
    document.addEventListener('pointermove', onMove);
    document.addEventListener('pointerup', end);
    document.addEventListener('pointercancel', end);
  });
  function onMove(e) {
    if (!press) return;
    if (!start) {
      if (Math.hypot(e.clientX - press.x, e.clientY - press.y) < DRAG_PX) return;
      const c = container.getBoundingClientRect(), b = box.getBoundingClientRect();
      if (!current) apply({ x: b.left - c.left, y: b.top - c.top, vertical: false });
      start = moved = true;
      dockLast('legend');
      document.body.style.cursor = 'grabbing';
    }
    const c = container.getBoundingClientRect();
    const px = e.clientX - c.left, py = e.clientY - c.top;
    const vertical = current.vertical ? px < SNAP_OUT : px < SNAP_IN;
    box.style.transform = '';   // measured unturned
    const w = box.offsetWidth, h = box.offsetHeight, free = freeArea();
    // the legend as it would lie under the pointer (a vertical one is held at the left edge); the same dock is kept until it is further than CORNER_OUT
    const x = vertical ? GAP : px - press.grab.x, y = vertical ? py - w + press.grab.x : py - press.grab.y;
    let dock = decideDock(x, y, vertical ? h : w, vertical ? w : h, free, CORNER_IN, vertical);
    if (!dock && (current.corner || current.edge)) {
      const kept = decideDock(x, y, vertical ? h : w, vertical ? w : h, free, CORNER_OUT, vertical);
      if (kept && dockKey(kept) === dockKey(current)) dock = kept;
    }
    if (!dock) {
      const sides = vertical ? ['left'] : ['top', 'bottom'];
      const side = decideSide(x, y, vertical ? h : w, vertical ? w : h, free, SIDE_IN, sides)
        || (current.side && sides.includes(current.side) ? decideSide(x, y, vertical ? h : w, vertical ? w : h, free, SIDE_OUT, [current.side]) : null);
      if (side) dock = { ...side, vertical };
    }
    if (dock) { place(dock); return; }
    place(vertical ? { x: GAP, y: py - w + press.grab.x, vertical } : { x: px - press.grab.x, y: py - press.grab.y, vertical });
  }
  function end() {
    const was = start;
    document.removeEventListener('pointermove', onMove);
    document.removeEventListener('pointerup', end);
    document.removeEventListener('pointercancel', end);
    press = null;
    start = false;
    document.body.style.cursor = '';
    if (!was) return;
    if (current.corner === 'bl' && !current.vertical) dockHome();   // the legend's own place, in the column above the timeline
    State.settings.set('legend-float', formatPlace(current));
    saveSettings();
    setTimeout(() => { moved = false; }, 0);   // the click that ends a drag is not a click on an entry
  }
  legend.addEventListener('click', e => { if (moved) { e.stopPropagation(); e.preventDefault(); } }, true);
  legend.addEventListener('dblclick', e => {
    if (e.target.closest && e.target.closest('.legend-item')) return;
    dockHome(); State.settings.set('legend-float', ''); saveSettings();
  });

  // The width line is on the right edge of the legend, which a vertical legend has at the top: dragging up widens it and the bottom edge stays
  let sizing = null;
  widthLine.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    if (current) beginDockSizing('legend');
    const c = container.getBoundingClientRect(), b = box.getBoundingClientRect();
    sizing = { x: e.clientX, y: e.clientY, width: legend.offsetWidth, place: current && { ...current }, free: freeArea(),
      start: b.left - c.left, end: b.bottom - c.top };   // the ends that stay on a side: the left one, a vertical legend's bottom
    widthLine.setPointerCapture(e.pointerId);
    document.body.style.cursor = current && current.vertical ? 'row-resize' : 'col-resize';
  });
  widthLine.addEventListener('pointermove', e => {
    if (!sizing) return;
    const p = sizing.place, vertical = p && p.vertical;
    const room = !p ? box.parentElement.clientWidth
        : p.corner || p.side ? (vertical ? sizing.free.y2 - sizing.free.y1 : sizing.free.x2 - sizing.free.x1)
        : vertical ? sizing.width + p.y - GAP
        : container.clientWidth - p.x - GAP;
    const toward = vertical ? sizing.y - e.clientY : e.clientX - sizing.x;   // away from the line's own end, which the legend is held at
    const drag = flipped(p) ? -toward : toward;
    let width = Math.round(Math.max(MIN_W, Math.min(sizing.width + drag, room)));
    // on a side it grows away from its start, which stays
    const placeAt = length => {
      if (p.corner) return { corner: p.corner, vertical: !!vertical };
      if (p.side) {
        const f = sizing.free, travel = (vertical ? f.y2 - f.y1 : f.x2 - f.x1) - length;
        const from = vertical ? sizing.end - length - f.y1 : sizing.start - f.x1;
        return { side: p.side, vertical: !!vertical, at: travel > 0 ? Math.max(0, Math.min(1, from / travel)) : 0 };
      }
      return vertical ? { ...p, y: p.y - (length - sizing.width) } : p;
    };
    if (p) {
      const thick = box.offsetHeight, sized = length => vertical ? { w: thick, h: length } : { w: length, h: thick };
      const fit = fitDockSize('legend', sized(legend.offsetWidth), sized(width), size => {
        const dock = placeAt(vertical ? size.h : size.w);
        return isDocked(dock) ? { dock, w: size.w, h: size.h, minW: size.w, minH: size.h, shrink: false } : null;
      });
      width = Math.round(vertical ? fit.h : fit.w);   // it stops where a neighbour has no more room to give
    }
    box.style.maxWidth = '';
    box.style.width = width + 'px';
    State.settings.set('legend-width', width);
    if (p) place(placeAt(width));
  });
  const endSizing = () => {
    if (!sizing) return;
    sizing = null;
    document.body.style.cursor = '';
    endDockSizing();
    if (current) State.settings.set('legend-float', formatPlace(current));
    saveSettings();
  };
  widthLine.addEventListener('pointerup', endSizing);
  widthLine.addEventListener('pointercancel', endSizing);
  widthLine.addEventListener('dblclick', () => { State.settings.set('legend-width', 0); applyWidth(); saveSettings(); });

  // the legend changes size with its content, and the window with the user
  const refit = () => { if (!start && !sizing) { if (current) place(current); else layoutDocks(); } };
  if (typeof ResizeObserver !== 'undefined') {
    // a docked legend follows the views that bound the free area
    const observer = new ResizeObserver(refit);
    [box, container, ...['menubar', 'right_pane', 'gantt-pane'].map(id => document.getElementById(id))].forEach(el => el && observer.observe(el));
  }
  window.addEventListener('resize', refit);
  // the views at the first load slide in with a translation, which the free area is measured with until it ends
  new MutationObserver(refit).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  State.settings.onChange(keys => {
    if (start || sizing) return;
    if (keys.includes('legend-width')) applyWidth();
    if (keys.includes('legend-float')) restore();
  });
  registerDock('legend', { item: layoutItem, apply: layoutApply });
  applyWidth();
  restore();
}
