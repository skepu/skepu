// info_float.js — the info panel of index-beta.html floats over the graph: it is dragged by its heading, docks in the corners and edges of the free area like
// the legend (legend_place.js), and is sized by the grip at the corner away from the one it is docked to. It does not turn. Settings 'info-float' and 'info-size'.
// Dragged over the lower part of the source browser it fuses to the bottom of it ('pane'): as wide as the browser, with a height that a bar on its top edge sets;
// the code above gives way for it.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { GAP, clampPlace, decideDock, decideSide, dockKey, dockPlace, parseDockSetting, formatDockSetting } from './legend_place.js';
import { freeArea } from './float_area.js';
import { registerDock, layoutDocks, dockLast, beginDockSizing, endDockSizing, fitDockSize } from './dock_manager.js';
import { MIN_W, MIN_H, parseSize, sizeIn, gripCorner, paneDrag, paneHeight } from './info_place.js';

const DEFAULT_PLACE = { corner: 'br', vertical: false };
const DEFAULT_SIZE = { w: 340, h: 260 };
const DRAG_PX = 5;
const DOCK_IN = 60, DOCK_OUT = 90;
const SIDE_IN = 24, SIDE_OUT = 40;   // a side, away from the corners
const SIDES = ['top', 'bottom', 'left', 'right'];
const isDocked = place => !!(place.corner || place.edge || place.side);
const SLIDE_MS = 150;   // as --pane-slide
const CODE_MIN = 120;   // of the source browser's height, left for the code above a fused panel

export function initInfoFloat() {
  const el = document.getElementById('info_window');
  const head = document.getElementById('info-head');
  const grip = document.getElementById('info-resize');
  const container = document.querySelector('.outer_container');
  if (!el || !head || !grip || !container) return;

  let size = parseSize(State.settings.get('info-size')) || DEFAULT_SIZE;
  let current = parseDockSetting(State.settings.get('info-float')) || DEFAULT_PLACE;   // with x, y once applied
  const free = () => freeArea(container);

  const browser = () => {
    const b = document.getElementById('right_pane').getBoundingClientRect();
    return b.width > 0 && b.height > 0 ? b : null;   // closed: there is nothing to fuse to
  };

  function place(raw) {
    const fused = raw.pane ? browser() : null;
    const asked = raw;
    if (raw.pane) raw = fused ? raw : DEFAULT_PLACE;   // without the browser it floats at the default place, and is fused again when the browser is back
    const area = free();
    let { w, h } = sizeIn(raw, size, area);
    let pos;
    if (fused) {
      const c = container.getBoundingClientRect();
      w = Math.round(fused.width);
      h = paneHeight(size.h, fused.height, CODE_MIN);
      pos = { x: Math.round(fused.left - c.left), y: Math.round(fused.bottom - c.top - h) };
    } else pos = isDocked(raw) ? dockPlace(raw, area, w, h) : clampPlace(raw, w, h, container.clientWidth, container.clientHeight);
    current = { ...asked, x: pos.x, y: pos.y };
    el.classList.toggle('in-pane', !!fused);
    document.documentElement.classList.toggle('info-in-pane', !!fused && el.classList.contains('info-open'));
    document.documentElement.style.setProperty('--info-pane-h', fused ? h + 'px' : '0px');
    el.dataset.dock = fused ? 'pane' : raw.corner ? 'corner:' + raw.corner : raw.edge ? 'edge:' + raw.edge : raw.side ? 'side:' + raw.side : '';   // panzoom.js: the graph keeps clear of a docked one
    el.style.width = w + 'px';
    el.style.height = h + 'px';
    el.style.left = pos.x + 'px';
    el.style.top = pos.y + 'px';
    const corner = gripCorner(raw);
    for (const c of ['tl', 'tr', 'bl', 'br']) el.classList.toggle('grip-' + c, c === corner);
    el.classList.toggle('held-wide', raw.edge === 'top' || raw.edge === 'bottom');
    el.classList.toggle('held-high', raw.edge === 'left' || raw.edge === 'right');
    layoutDocks();
  }
  // in the layout of the docked views while it is open, unless it floats or is fused to the source browser
  registerDock('info', {
    item: area => el.classList.contains('info-open') && isDocked(current) ? { dock: current, ...sizeIn(current, size, area), minW: MIN_W, minH: MIN_H, shrink: true } : null,
    apply: rect => Object.assign(el.style, { left: rect.x + 'px', top: rect.y + 'px', width: rect.w + 'px', height: rect.h + 'px' }),
  });

  let saving = false;   // the change listener below is for changes from elsewhere (Restore Defaults)
  const save = () => {
    saving = true;
    State.settings.set('info-float', formatDockSetting(current));
    State.settings.set('info-size', `${size.w},${size.h}`);
    saving = false;
    saveSettings();
  };

  // dragged by a press anywhere on it, as the legend is, except on what has a use of its own: its controls, links and grips, and the scroll bars; `grab` stays under the pointer
  let press = null, dragging = false;
  el.addEventListener('pointerdown', e => {
    const t = e.target;
    if (e.button !== 0 || (t.closest && t.closest('button, a, input, select, textarea, .info-link, #info-resize, #info-resizer'))) return;
    if (t.scrollHeight > t.clientHeight && e.offsetX > t.clientWidth || t.scrollWidth > t.clientWidth && e.offsetY > t.clientHeight) return;   // the scroll bar of what is under the pointer
    e.preventDefault();   // no text selection while dragging
    const b = el.getBoundingClientRect();
    // fused, the panel is as wide as the browser: out of it, it has its own width, and the pointer keeps its place along it
    press = { x: e.clientX, y: e.clientY, grab: { x: (e.clientX - b.left) * (current.pane ? Math.min(1, size.w / b.width) : 1), y: e.clientY - b.top } };
    document.addEventListener('pointermove', onMove);
    document.addEventListener('pointerup', end);
    document.addEventListener('pointercancel', end);
  });
  function onMove(e) {
    if (!press) return;
    if (!dragging) {
      if (Math.hypot(e.clientX - press.x, e.clientY - press.y) < DRAG_PX) return;
      dragging = true;
      dockLast('info');
      document.body.style.cursor = 'grabbing';
    }
    const c = container.getBoundingClientRect();
    const x = e.clientX - c.left - press.grab.x, y = e.clientY - c.top - press.grab.y;
    const { w, h } = current.pane ? size : { w: el.offsetWidth, h: el.offsetHeight };
    const box = browser();
    if (paneDrag(e.clientX, e.clientY, box, !!current.pane)) { place({ pane: true, vertical: false }); return; }
    const area = free();
    let dock = decideDock(x, y, w, h, area, DOCK_IN, false, true);
    if (!dock && (current.corner || current.edge)) {
      const kept = decideDock(x, y, w, h, area, DOCK_OUT, false, true);
      if (kept && dockKey(kept) === dockKey(current)) dock = kept;
    }
    if (!dock) {
      const side = decideSide(x, y, w, h, area, SIDE_IN, SIDES) || (current.side ? decideSide(x, y, w, h, area, SIDE_OUT, [current.side]) : null);
      if (side) dock = { ...side, vertical: false };
    }
    place(dock || { x, y, vertical: false });
  }
  function end() {
    document.removeEventListener('pointermove', onMove);
    document.removeEventListener('pointerup', end);
    document.removeEventListener('pointercancel', end);
    const was = dragging;
    press = null;
    dragging = false;
    document.body.style.cursor = '';
    if (was) { moved = true; setTimeout(() => { moved = false; }, 0); save(); }
  }
  // a drag does not end in a click on what was under the pointer
  let moved = false;
  el.addEventListener('click', e => { if (moved) { e.stopPropagation(); e.preventDefault(); } }, true);
  head.addEventListener('dblclick', e => {
    if (e.target.closest && e.target.closest('button')) return;
    size = DEFAULT_SIZE;
    place(DEFAULT_PLACE);
    save();
  });

  // The grip is at the corner away from the one the panel is held at, so a drag outwards enlarges it: left or up at a left or top grip
  let sizing = null;
  grip.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    beginDockSizing('info');
    const c = container.getBoundingClientRect(), b = el.getBoundingClientRect();
    sizing = { x: e.clientX, y: e.clientY, w: el.offsetWidth, h: el.offsetHeight, left: b.left - c.left, top: b.top - c.top, place: { ...current }, area: free() };
    grip.setPointerCapture(e.pointerId);
  });
  grip.addEventListener('pointermove', e => {
    if (!sizing) return;
    const corner = gripCorner(sizing.place), a = sizing.area;
    const dx = (e.clientX - sizing.x) * (corner[1] === 'r' ? 1 : -1), dy = (e.clientY - sizing.y) * (corner[0] === 'b' ? 1 : -1);
    const wide = sizing.place.edge === 'top' || sizing.place.edge === 'bottom', high = sizing.place.edge === 'left' || sizing.place.edge === 'right';
    const wanted = {
      w: wide ? sizing.w : Math.round(Math.max(MIN_W, Math.min(sizing.w + dx, a.x2 - a.x1))),
      h: high ? sizing.h : Math.round(Math.max(MIN_H, Math.min(sizing.h + dy, a.y2 - a.y1))),
    };
    // on a side it grows away from its start, which stays (the grip is at the other end)
    const placeAt = to => {
      const p = sizing.place;
      if (p.side) {
        const flat = p.side === 'top' || p.side === 'bottom';
        const travel = flat ? a.x2 - a.x1 - to.w : a.y2 - a.y1 - to.h, from = flat ? sizing.left - a.x1 : sizing.top - a.y1;
        return { side: p.side, at: travel > 0 ? Math.max(0, Math.min(1, from / travel)) : 0, vertical: false };
      }
      return p.corner || p.edge ? { corner: p.corner, edge: p.edge, vertical: false } : p;
    };
    const fit = fitDockSize('info', { w: sizing.w, h: sizing.h }, wanted, to => {
      const dock = placeAt(to);
      return isDocked(dock) ? { dock, w: to.w, h: to.h, minW: MIN_W, minH: MIN_H, shrink: false } : null;
    });   // it stops where a neighbour has no more room to give
    size = { w: wide ? size.w : Math.round(fit.w), h: high ? size.h : Math.round(fit.h) };
    place(placeAt(fit));
  });
  const endSizing = () => { if (!sizing) return; sizing = null; endDockSizing(); save(); };
  grip.addEventListener('pointerup', endSizing);
  grip.addEventListener('pointercancel', endSizing);

  document.getElementById('info-close')?.addEventListener('click', () => window.setInfoEnabled && window.setInfoEnabled(false));   // a click on the background only closes it

  // fused, the bar on its top edge sets its height: a drag up makes it higher
  const bar = document.getElementById('info-resizer');
  let sizingHeight = null;
  if (bar) {
    bar.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !current.pane) return;
      e.preventDefault();
      sizingHeight = { y: e.clientY, h: el.offsetHeight };
      document.documentElement.classList.add('info-sizing');   // the browser follows the pointer at once
      bar.setPointerCapture(e.pointerId);
      document.body.style.cursor = 'ns-resize';
    });
    bar.addEventListener('pointermove', e => {
      if (!sizingHeight) return;
      size = { ...size, h: Math.max(MIN_H, Math.round(sizingHeight.h + sizingHeight.y - e.clientY)) };
      place(current);
    });
    const endHeight = () => { if (!sizingHeight) return; sizingHeight = null; document.body.style.cursor = ''; document.documentElement.classList.remove('info-sizing'); save(); };
    bar.addEventListener('pointerup', endHeight);
    bar.addEventListener('pointercancel', endHeight);
  }

  let sliding = false;   // a fused panel is opening or closing (below)
  // docked, it follows the views that bound the free area
  const refit = () => { if (!press && !sizing && !sizingHeight && !sliding) place(current); };
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(refit);
    [container, ...['menubar', 'right_pane', 'gantt-pane'].map(id => document.getElementById(id))].forEach(node => node && observer.observe(node));
  }
  window.addEventListener('resize', refit);
  // the views at the first load slide in with a translation, which the free area is measured with until it ends; and the panel was placed while it was closed
  new MutationObserver(refit).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  // opening and closing: a fused panel makes room in the browser only while it is open, and slides up from the bottom of the browser and down into it
  let wasOpen = el.classList.contains('info-open'), slideTimer = null;
  const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  function slide(open) {
    clearTimeout(slideTimer);
    sliding = true;   // the places that the slide goes through are not undone by a refit
    const final = { height: el.style.height, top: el.style.top }, bottom = parseFloat(final.top) + parseFloat(final.height);
    el.classList.remove('info-sliding');
    if (!open) el.classList.add('info-closing');   // still shown while it goes
    const from = open ? { height: '0px', top: bottom + 'px' } : final, to = open ? final : { height: '0px', top: bottom + 'px' };
    Object.assign(el.style, from);
    void el.offsetHeight;   // the transition starts from here
    el.classList.add('info-sliding');
    Object.assign(el.style, to);
    slideTimer = setTimeout(() => {
      sliding = false;
      el.classList.remove('info-sliding', 'info-closing');
      place(current);
    }, SLIDE_MS + 40);
  }
  new MutationObserver(() => {
    const open = el.classList.contains('info-open');
    if (sliding && open === wasOpen) return;   // the slide's own classes
    if (open === wasOpen || press || sizing || sizingHeight) { wasOpen = open; return refit(); }
    wasOpen = open;
    if (open) dockLast('info');   // a panel that opens moves none of the others
    refit();
    if (current.pane && browser() && !reducedMotion()) slide(open);
  }).observe(el, { attributes: true, attributeFilter: ['class'] });
  State.settings.onChange(keys => {
    if (saving || press || sizing || sizingHeight || !(keys.includes('info-float') || keys.includes('info-size'))) return;
    size = parseSize(State.settings.get('info-size')) || DEFAULT_SIZE;
    place(parseDockSetting(State.settings.get('info-float')) || DEFAULT_PLACE);
  });
  place(current);
}
