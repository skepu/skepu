// info_float.js — floating info panel of index-beta.html: dragged and docked as the legend (legend_place.js), resized by the grip opposite its
// dock; it does not turn. Settings 'info-float' and 'info-size'; the size is a maximum, as #info-card fits its content. Dragged over the lower
// part of the source browser it fuses to its bottom ('pane'), at the browser's width and a height set by its top bar.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { GAP, clampPlace, decideDock, decideSide, dockKey, dockPlace, parseDockSetting, formatDockSetting } from './legend_place.js';
import { freeArea } from './float_area.js';
import { registerDock, layoutDocks, dockLast, beginDockSizing, endDockSizing, fitDockSize } from './dock_manager.js';
import { MIN_W, MIN_H, parseSize, sizeIn, gripCorner, lowAnchored, paneDrag, paneHeight } from './info_place.js';

const FLOATING_PLACE = { corner: 'br', vertical: false };
const HOME_PLACE = { pane: true, vertical: false };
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
  const card = document.getElementById('info-card');
  const head = document.getElementById('info-head');
  const grip = document.getElementById('info-resize');
  const container = document.querySelector('.outer_container');
  if (!el || !card || !head || !grip || !container) return;

  let size = parseSize(State.settings.get('info-size')) || DEFAULT_SIZE;
  let current = parseDockSetting(State.settings.get('info-float')) || FLOATING_PLACE;   // with x, y once applied
  const free = () => freeArea(container);
  const page = () => ({ w: container.clientWidth - 2 * GAP, h: container.clientHeight - 2 * GAP });   // for a floating one
  let shownHeight = 0;   // of the card, when it was last open

  const browser = () => {
    const b = document.getElementById('right_pane').getBoundingClientRect();
    return b.width > 0 && b.height > 0 ? b : null;   // closed: there is nothing to fuse to
  };

  function place(raw) {
    const fused = raw.pane ? browser() : null;
    const asked = raw;
    if (raw.pane) raw = fused ? raw : FLOATING_PLACE;   // without the browser it floats, and is fused again when the browser is back
    const area = free();
    let { w, h } = sizeIn(raw, size, area, page());
    let pos;
    if (fused) {
      const c = container.getBoundingClientRect();
      w = Math.round(fused.width);
      h = paneHeight(size.h, fused.height, CODE_MIN);
      pos = { x: Math.round(fused.left - c.left), y: Math.round(fused.bottom - c.top - h) };
    } else pos = isDocked(raw) ? dockPlace(raw, area, w, h) : clampPlace(raw, w, h, container.clientWidth, container.clientHeight);
    el.classList.toggle('in-pane', !!fused);
    el.classList.toggle('low', lowAnchored(raw));
    el.dataset.dock = fused ? 'pane' : raw.corner ? 'corner:' + raw.corner : raw.edge ? 'edge:' + raw.edge : raw.side ? 'side:' + raw.side : '';   // panzoom.js: the graph keeps clear of a docked one
    el.style.width = w + 'px';
    el.style.height = h + 'px';
    el.style.left = pos.x + 'px';
    el.style.top = pos.y + 'px';
    const corner = gripCorner(raw);
    for (const c of ['tl', 'tr', 'bl', 'br']) el.classList.toggle('grip-' + c, c === corner);
    el.classList.toggle('held-wide', raw.edge === 'top' || raw.edge === 'bottom');
    el.classList.toggle('held-high', raw.edge === 'left' || raw.edge === 'right');
    const open = el.classList.contains('info-open'), height = (open && card.offsetHeight) || h;
    if (open) shownHeight = height;
    const floating = !fused && !isDocked(raw);
    // a floating card may go down by its own height; the requested place is kept for when it grows
    if (floating) el.style.top = clampPlace(raw, w, height, container.clientWidth, container.clientHeight).y + 'px';
    current = { ...asked, x: pos.x, y: floating ? asked.y : pos.y };
    document.documentElement.classList.toggle('info-in-pane', !!fused && open);
    document.documentElement.style.setProperty('--info-pane-h', fused ? height + 'px' : '0px');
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

  // dragged from anywhere but controls, links, grips and scroll bars; `grab` stays under the pointer
  let press = null, dragging = false;
  el.addEventListener('pointerdown', e => {
    const t = e.target;
    if (e.button !== 0 || (t.closest && t.closest('button, a, input, select, textarea, .info-link, #info-resize, #info-resizer'))) return;
    if (t.scrollHeight > t.clientHeight && e.offsetX > t.clientWidth || t.scrollWidth > t.clientWidth && e.offsetY > t.clientHeight) return;   // the scroll bar of what is under the pointer
    e.preventDefault();   // no text selection while dragging
    const b = card.getBoundingClientRect();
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
    const { w, h } = current.pane ? size : { w: card.offsetWidth, h: card.offsetHeight };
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
    if (!was) return;
    if (!current.pane && !isDocked(current)) current.y = el.offsetTop;
    moved = true;
    setTimeout(() => { moved = false; }, 0);
    save();
  }
  // a drag does not end in a click on what was under the pointer
  let moved = false;
  el.addEventListener('click', e => { if (moved) { e.stopPropagation(); e.preventDefault(); } }, true);
  head.addEventListener('dblclick', e => {
    if (e.target.closest && e.target.closest('button')) return;
    size = DEFAULT_SIZE;
    place(HOME_PLACE);
    save();
  });

  // the grip is opposite the held corner: dragging outwards enlarges
  let sizing = null;
  grip.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    beginDockSizing('info');
    const c = container.getBoundingClientRect(), b = el.getBoundingClientRect();
    // `tall`: the height is being set; a card that is lower than its box starts that only with a drag that is mostly up or down
    sizing = { x: e.clientX, y: e.clientY, w: el.offsetWidth, h: card.offsetHeight, full: el.offsetHeight, tall: card.offsetHeight >= el.offsetHeight - 1, left: b.left - c.left, top: b.top - c.top, place: { ...current }, area: free() };
    grip.setPointerCapture(e.pointerId);
  });
  grip.addEventListener('pointermove', e => {
    if (!sizing) return;
    const corner = gripCorner(sizing.place), a = sizing.area;
    const dx = (e.clientX - sizing.x) * (corner[1] === 'r' ? 1 : -1), dy = (e.clientY - sizing.y) * (corner[0] === 'b' ? 1 : -1);
    const wide = sizing.place.edge === 'top' || sizing.place.edge === 'bottom', high = sizing.place.edge === 'left' || sizing.place.edge === 'right';
    sizing.tall ||= Math.abs(dy) > DRAG_PX && Math.abs(dy) >= Math.abs(dx);
    el.classList.toggle('info-sizing-height', sizing.tall);   // the card shows the height that is set
    const wanted = {
      w: wide ? sizing.w : Math.round(Math.max(MIN_W, Math.min(sizing.w + dx, a.x2 - a.x1))),
      h: high || !sizing.tall ? sizing.full : Math.round(Math.max(MIN_H, Math.min(sizing.h + dy, a.y2 - a.y1))),
    };
    // on a side it grows away from its start, which stays (the grip is at the other end)
    const placeAt = to => {
      const p = sizing.place;
      if (p.side) {
        const flat = p.side === 'top' || p.side === 'bottom';
        const travel = flat ? a.x2 - a.x1 - to.w : a.y2 - a.y1 - to.h, from = flat ? sizing.left - a.x1 : sizing.top - a.y1;
        return { side: p.side, at: p.at > 0 && travel > 0 ? Math.max(0, Math.min(1, from / travel)) : 0, vertical: false };
      }
      return p.corner || p.edge ? { corner: p.corner, edge: p.edge, vertical: false } : p;
    };
    const fit = fitDockSize('info', { w: sizing.w, h: sizing.full }, wanted, to => {
      const dock = placeAt(to);
      return isDocked(dock) ? { dock, w: to.w, h: to.h, minW: MIN_W, minH: MIN_H, shrink: false } : null;
    });   // it stops where a neighbour has no more room to give
    size = { w: wide ? size.w : Math.round(fit.w), h: high || !sizing.tall ? size.h : Math.round(fit.h) };
    place(placeAt(fit));
  });
  const endSizing = () => {
    if (!sizing) return;
    sizing = null;
    el.classList.remove('info-sizing-height');
    endDockSizing();
    place(current);
    save();
  };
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
      sizingHeight = { y: e.clientY, h: card.offsetHeight };
      document.documentElement.classList.add('info-sizing');   // the browser follows the pointer at once
      bar.setPointerCapture(e.pointerId);
      document.body.style.cursor = 'ns-resize';
    });
    bar.addEventListener('pointermove', e => {
      if (!sizingHeight || e.clientY === sizingHeight.y && !el.classList.contains('info-sizing-height')) return;
      el.classList.add('info-sizing-height');
      size = { ...size, h: Math.max(MIN_H, Math.round(sizingHeight.h + sizingHeight.y - e.clientY)) };
      place(current);
    });
    const endHeight = () => {
      if (!sizingHeight) return;
      sizingHeight = null;
      document.body.style.cursor = '';
      el.classList.remove('info-sizing-height');
      place(current);
      document.documentElement.classList.remove('info-sizing');
      save();
    };
    bar.addEventListener('pointerup', endHeight);
    bar.addEventListener('pointercancel', endHeight);
  }

  let sliding = false;   // a fused panel is opening or closing (below)
  // docked, it follows the views that bound the free area
  const refit = () => { if (!press && !sizing && !sizingHeight && !sliding) place(current); };
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(refit);
    [container, card, ...['menubar', 'right_pane', 'gantt-pane'].map(id => document.getElementById(id))].forEach(node => node && observer.observe(node));
  }
  window.addEventListener('resize', refit);
  // refit after the first load's slide-in, which offsets the measured free area, and for a panel placed while closed
  new MutationObserver(refit).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  // a fused panel takes room in the browser only while open, and slides from and into its bottom
  let wasOpen = el.classList.contains('info-open'), slideTimer = null;
  const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  function slide(open) {
    clearTimeout(slideTimer);
    sliding = true;   // the places that the slide goes through are not undone by a refit
    const bottom = parseFloat(el.style.top) + parseFloat(el.style.height);
    const final = { height: shownHeight + 'px', top: bottom - shownHeight + 'px' };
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
    place(parseDockSetting(State.settings.get('info-float')) || FLOATING_PLACE);
  });
  place(current);
}
