// float_window.js — floating window of index.html (Time-Spent Diagram, user guide): dragged by its heading, docks as the legend does
// (legend_place.js), resized by the grip opposite its dock; it does not turn. Dropped on the source tab strip it becomes a tab ('tab';
// source_pins.js): it then lies over the code area without moving in the DOM, which would reload a frame.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { GAP, clampPlace, decideDock, decideSide, dockKey, dockPlace, parseDockSetting, formatDockSetting } from './legend_place.js';
import { freeArea } from './float_area.js';
import { registerDock, layoutDocks, dockLast, beginDockSizing, endDockSizing, fitDockSize } from './dock_manager.js';
import { MIN_W, MIN_H, parseSize, sizeIn, gripCorner } from './info_place.js';
import { dockPin, showPin, pinnedView, onPinChange, onCall, keepPin } from './source_pins.js';
import { shortcutsOpen } from './shortcuts.js';

const DRAG_PX = 5;
const DOCK_IN = 60, DOCK_OUT = 90;
const SIDE_IN = 24, SIDE_OUT = 40;   // a side, away from the corners
const SIDES = ['top', 'bottom', 'left', 'right'];
const STRIP_REACH = 6;   // above and below the tab strip
const isDocked = place => !!(place.corner || place.edge || place.side);

/**
 * `name`: the page has the elements `name`-box, -head, -resize and -close, and the settings `name`-open, -float and -size. options.size: the default
 * { w, h }; options.home(free, w, h): the default place; options.shows(): whether an open window can be shown; options.onShow(open): after it is shown
 * or hidden; options.fit (a value or a function): as wide as the default size and as high as its content, not resized; options.height(): the height
 * of its content or null, which a window that is not fitted then has, as far as there is room (the width is the user's); options.minHeight: the least
 * height that docking shortens it to. Returns { refresh(), refit() }: refresh shows or hides it again, at its default place if the user has not
 * placed it; refit places it again after its content has changed height.
 *
 * With an element `name`-fill the window can fill the page (class `filled`) until the button or Esc restores it, or it closes; unfill() restores it
 * and returns whether it filled the page.
 */
export function initFloatingWindow(name, { size: defaultSize, home, shows = () => true, onShow = () => {}, fit: fitted = false, height = () => null, minHeight = MIN_H }) {
  const el = document.getElementById(name + '-box');
  const head = document.getElementById(name + '-head');
  const grip = document.getElementById(name + '-resize');
  const container = document.querySelector('.outer_container');
  if (!el || !head || !grip || !container) return null;
  const openKey = name + '-open', placeKey = name + '-float', sizeKey = name + '-size';
  const pin = document.getElementById('pin-' + name), browser = document.getElementById('right_pane'), code = document.getElementById('cpp_tab_panes');

  let size = parseSize(State.settings.get(sizeKey)) || defaultSize;
  let current = parseDockSetting(State.settings.get(placeKey)) || { fresh: true, vertical: false };   // fresh: not placed yet
  const free = () => freeArea(container);
  const page = () => ({ w: container.clientWidth - 2 * GAP, h: container.clientHeight - 2 * GAP });   // for a floating one

  // open, or sliding closed with the view in it
  const browserShown = () => !!pin && !!browser && !!code && !browser.classList.contains('pane-closed')
    && (State.settings.get('source-open') || browser.classList.contains('pane-sliding'));

  const away = place => !!place.tab && !browserShown();
  const wanted = () => !!State.settings.get(openKey) && shows();
  const isFit = () => typeof fitted === 'function' ? fitted() : fitted;

  /** The size at `place` in the free area `area`. */
  function sizeAt(place, area) {
    if (!isFit()) {
      const s = sizeIn(place, size.h ? size : defaultSize, area, page()), own = height();   // a size stored while the window was fitted has no height
      return own ? { w: s.w, h: Math.min(own, isDocked(place) ? area.y2 - area.y1 : page().h) } : s;
    }
    el.style.width = defaultSize.w + 'px';
    el.style.height = 'auto';
    return { w: defaultSize.w, h: el.offsetHeight };
  }

  // ── Filling the page: the heading is level with the menu bar, which lies over its left end ──
  const filler = document.getElementById(name + '-fill');
  const bar = () => document.getElementById('bar-group') ?? document.getElementById('menubar');
  const clearBar = () => el.style.setProperty('--bar-width', `${bar()?.offsetWidth ?? 0}px`);
  // a class of the root: `:has(.float-open.filled)` there is matched again over the whole page at every DOM change
  const markFilled = () => document.documentElement.classList.toggle('float-filled', !!document.querySelector('.float-open.filled'));
  function fill(on) {
    if (!filler) return;
    if (on) clearBar();
    el.classList.toggle('filled', on);
    markFilled();
    filler.setAttribute('aria-pressed', String(on));
    filler.title = on ? 'Restore' : 'Fill the window';
  }
  if (filler) {
    filler.addEventListener('click', () => fill(!el.classList.contains('filled')));
    // one press does one thing: the shortcuts dialog is closed first, and what is in the window stays open
    document.addEventListener('keydown', e => {
      if (e.key !== 'Escape' || e.defaultPrevented || shortcutsOpen() || !el.classList.contains('filled')) return;
      e.preventDefault();
      fill(false);
    });
    // the bar folds and unfolds, and its menus come and go
    if (typeof ResizeObserver !== 'undefined' && bar()) new ResizeObserver(() => { if (el.classList.contains('filled')) clearBar(); }).observe(bar());
  }

  function place(raw) {
    if (away(raw)) { current = raw; show(); return; }
    const tab = !!raw.tab, area = free();
    let { w, h } = sizeAt(raw, area);
    if (raw.fresh) raw = { vertical: false, ...home(area, w, h) };
    // as high as its content, it lies on a side, where docking shortens it; a corner would move it sideways and an edge stretch it
    const sideways = !isFit() && height() ? (raw.corner ? (raw.corner[1] === 'l' ? 'left' : 'right') : /^(left|right)$/.test(raw.edge) ? raw.edge : null) : null;
    if (sideways) raw = { side: sideways, at: raw.corner?.[0] === 'b' ? 1 : 0, vertical: false };
    let pos;
    if (tab) {
      const c = container.getBoundingClientRect(), r = code.getBoundingClientRect();
      pos = { x: r.left - c.left, y: r.top - c.top };
      w = r.width;
      h = r.height;
    } else pos = isDocked(raw) ? dockPlace(raw, area, w, h) : clampPlace(raw, w, h, container.clientWidth, container.clientHeight);
    current = { ...raw, x: pos.x, y: pos.y };
    el.classList.toggle('in-tab', tab);
    dockPin(name, tab && el.classList.contains('float-open'));
    syncShown();
    // a docked view gets its rectangle from layoutDocks below: the preferred one can be larger, and what is scrolled in the view would move back
    if (tab || !isDocked(raw)) Object.assign(el.style, { width: w + 'px', height: h + 'px', left: pos.x + 'px', top: pos.y + 'px' });
    el.dataset.dock = raw.corner ? 'corner:' + raw.corner : raw.edge ? 'edge:' + raw.edge : raw.side ? 'side:' + raw.side : '';   // panzoom.js: the graph keeps clear of a docked one
    const corner = gripCorner(raw);
    for (const c of ['tl', 'tr', 'bl', 'br']) el.classList.toggle('grip-' + c, c === corner);
    el.classList.toggle('held-wide', raw.edge === 'top' || raw.edge === 'bottom');
    el.classList.toggle('held-high', raw.edge === 'left' || raw.edge === 'right' || (!isFit() && !!height()));   // only the width is sized
    layoutDocks();
  }
  function syncShown() { el.classList.toggle('pin-hidden', el.classList.contains('in-tab') && pinnedView() !== name); }
  onPinChange(syncShown);
  keepPin(State.settings, saveSettings, () => window.openSourcePane(true));
  onCall(called => { if (called === name) refit(); });   // before what called it goes on
  // in the layout of the docked views while it is open and docked
  registerDock(name, {
    item: area => el.classList.contains('float-open') && isDocked(current) ? { dock: current, ...sizeAt(current, area), minW: MIN_W, minH: minHeight, shrink: !isFit() } : null,
    apply: rect => Object.assign(el.style, { left: rect.x + 'px', top: rect.y + 'px', width: rect.w + 'px', height: rect.h + 'px' }),
  });

  let saving = false;   // the change listener below is for changes from elsewhere (Restore Defaults)
  const save = () => {
    saving = true;
    State.settings.set(placeKey, formatDockSetting(current));
    State.settings.set(sizeKey, `${size.w},${size.h}`);
    saving = false;
    saveSettings();
  };

  function show() {
    const open = wanted() && !away(current);
    el.classList.toggle('float-open', open);
    if (!open) fill(false);
    markFilled();
    if (open) place(current); else { dockPin(name, false); layoutDocks(); }   // sized before its content is drawn
    onShow(open);
    if (typeof window.syncExternalMenuIcons === 'function') window.syncExternalMenuIcons();
  }

  // dragged by the heading, or by its tab; `grab` stays under the pointer
  let press = null, dragging = false, moved = false;
  function start(e, grab) {
    e.preventDefault();
    press = { x: e.clientX, y: e.clientY, grab };
    document.addEventListener('pointermove', onMove);
    document.addEventListener('pointerup', end);
    document.addEventListener('pointercancel', end);
  }
  head.addEventListener('pointerdown', e => {
    if (e.button !== 0 || el.classList.contains('filled') || (e.target.closest && e.target.closest('button, a'))) return;
    const b = el.getBoundingClientRect();
    start(e, { x: e.clientX - b.left, y: e.clientY - b.top });
  });
  pin?.addEventListener('pointerdown', e => { if (e.button === 0) start(e, { x: 40, y: 12 }); });
  pin?.addEventListener('click', () => { if (!moved) showPin(name); });
  const overStrip = (x, y) => {
    if (!browserShown()) return false;
    const r = document.getElementById('cpp_tab_strip').getBoundingClientRect();
    return x >= r.left && x <= r.right && y >= r.top - STRIP_REACH && y <= r.bottom + STRIP_REACH;
  };
  function onMove(e) {
    if (!press) return;
    if (!dragging) {
      if (Math.hypot(e.clientX - press.x, e.clientY - press.y) < DRAG_PX) return;
      dragging = true;
      dockLast(name);
      document.body.style.cursor = 'grabbing';
    }
    if (overStrip(e.clientX, e.clientY)) { place({ tab: true, vertical: false }); showPin(name); return; }
    // out of the tab it has its own size again
    const area = free(), out = current.tab ? sizeIn({}, size, area, page()) : null;
    const { w, h } = out || { w: el.offsetWidth, h: el.offsetHeight };
    press.grab.x = Math.min(press.grab.x, w - 30);
    const c = container.getBoundingClientRect();
    const x = e.clientX - c.left - press.grab.x, y = e.clientY - c.top - press.grab.y;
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
    moved = true;
    setTimeout(() => { moved = false; }, 0);   // the click that ends a drag is not one on the tab
    save();
  }
  head.addEventListener('dblclick', e => {
    if (el.classList.contains('filled') || (e.target.closest && e.target.closest('button, a'))) return;
    size = defaultSize;
    place({ fresh: true, vertical: false });
    save();
  });

  // The grip is at the corner away from the one the view is held at, so a drag outwards enlarges it
  let sizing = null;
  grip.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    beginDockSizing(name);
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
        return { side: p.side, at: p.at > 0 && travel > 0 ? Math.max(0, Math.min(1, from / travel)) : 0, vertical: false };
      }
      return p.corner || p.edge ? { corner: p.corner, edge: p.edge, vertical: false } : p;
    };
    const fit = fitDockSize(name, { w: sizing.w, h: sizing.h }, wanted, to => {
      const dock = placeAt(to);
      return isDocked(dock) ? { dock, w: to.w, h: to.h, minW: MIN_W, minH: MIN_H, shrink: false } : null;
    });   // it stops where a neighbour has no more room to give
    size = { w: wide ? size.w : Math.round(fit.w), h: high ? size.h : Math.round(fit.h) };
    place(placeAt(fit));
  });
  const endSizing = () => { if (!sizing) return; sizing = null; endDockSizing(); save(); };
  grip.addEventListener('pointerup', endSizing);
  grip.addEventListener('pointercancel', endSizing);

  document.getElementById(name + '-close')?.addEventListener('click', () => { State.settings.set(openKey, false); saveSettings(); });

  // docked, it follows the views that bound the free area; the views at the first load slide in with a translation that the free area is measured with
  function refit() {
    if (press || sizing) return;
    const open = wanted() && !away(current);
    if (open !== el.classList.contains('float-open')) show();
    else if (open) place(current);
  }
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(refit);
    [container, code, ...['menubar', 'right_pane', 'gantt-pane'].map(id => document.getElementById(id))].forEach(node => node && observer.observe(node));
  }
  // a tab goes with the browser as it slides, which changes no size of what is in it, and as it comes in at the first load
  let following = false;
  function follow() {
    refit();
    following = !!current.tab && browser.classList.contains('pane-sliding');
    if (following) requestAnimationFrame(follow);
  }
  if (browser) {
    new MutationObserver(() => { if (!following) follow(); }).observe(browser, { attributes: true, attributeFilter: ['class'] });
    browser.addEventListener('animationend', refit);
  }
  window.addEventListener('resize', refit);
  new MutationObserver(refit).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  State.settings.onChange(keys => {
    if (keys.includes(openKey)) {
      const opened = State.settings.get(openKey);
      if (opened) dockLast(name);
      show();
      if (opened) showPin(name);
    }
    if (keys.includes(placeKey) && typeof window.syncExternalMenuIcons === 'function') window.syncExternalMenuIcons();
    if (saving || press || sizing || !(keys.includes(placeKey) || keys.includes(sizeKey))) return;
    size = parseSize(State.settings.get(sizeKey)) || defaultSize;
    current = parseDockSetting(State.settings.get(placeKey)) || { fresh: true, vertical: false };
    refit();   // it may be hidden in the new place, or shown again
  });
  show();
  return { refresh: () => { if (!State.settings.get(placeKey)) current = { fresh: true, vertical: false }; show(); }, refit, unfill: () => { const was = el.classList.contains('filled'); fill(false); return was; } };
}
