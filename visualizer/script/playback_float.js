// playback_float.js — the playback control of index-beta.html (play and pause, and the position in the run; simulation.js) floats like the legend: it is dragged by
// the grip on its left or a press anywhere on it but the track and the button, docks in the corners and edges of the free area (legend_place.js), and its width is set
// by the handle on its right (in a right corner the row is turned round: the handle is at the left). It does not turn. Settings 'playback-float' and 'playback-width'; the setting 'progress-bar' shows it.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { GAP, clampPlace, decideDock, decideSide, dockKey, dockSpan, dockPlace, parseDockSetting, formatDockSetting } from './legend_place.js';
import { registerDock, layoutDocks, dockLast, beginDockSizing, endDockSizing, fitDockSize } from './dock_manager.js';
import { freeArea } from './float_area.js';
import { showContextMenu } from './context_menu.js';

const DEFAULT_PLACE = { edge: 'top', vertical: false };
const DEFAULT_WIDTH = 360;
const MIN_W = 200;
const SPEEDS = [[0.5, '½×'], [1, '1×'], [2, '2×'], [3, '3×'], [4, '4×']];
const CORNER_IN = 60, CORNER_OUT = 90;
const SIDE_IN = 24, SIDE_OUT = 40;   // the top or bottom, away from the corners
const SIDES = ['top', 'bottom'];
const isDocked = place => !!(place.corner || place.edge || place.side);
const DRAG_PX = 5;

export function initPlaybackFloat() {
  const box = document.getElementById('playback-box');
  const widthLine = document.getElementById('playback-width-line');
  const container = document.querySelector('.outer_container');
  if (!box || !widthLine || !container) return;

  let current = parseDockSetting(State.settings.get('playback-float')) || DEFAULT_PLACE;   // with x, y once applied
  const wanted = () => +State.settings.get('playback-width') > 0 ? Math.max(MIN_W, +State.settings.get('playback-width')) : DEFAULT_WIDTH;
  const flipped = place => !!place.corner && place.corner[1] === 'r';   // the width handle is at the end away from where it is held

  function place(raw) {
    const free = freeArea(container);
    const room = free.x2 - free.x1;
    const w = Math.round(raw.edge ? dockSpan(raw, free) : Math.min(wanted(), room));
    box.style.width = w + 'px';
    const h = box.offsetHeight;   // 0 while it is hidden: placed again when it is shown
    const pos = isDocked(raw) ? dockPlace(raw, free, w, h) : clampPlace(raw, w, h, container.clientWidth, container.clientHeight);
    current = { ...raw, x: pos.x, y: pos.y };
    box.style.left = pos.x + 'px';
    box.style.top = pos.y + 'px';
    box.classList.toggle('spanned', !!raw.edge);
    box.classList.toggle('dock-right', flipped(raw));
    box.dataset.dock = raw.edge ? 'edge:' + raw.edge : raw.corner ? 'corner:' + raw.corner : raw.side ? 'side:' + raw.side : '';   // panzoom.js: the graph keeps clear of a docked one
    layoutDocks();
  }
  // in the layout of the docked views while it is shown and docked: it gets shorter before it moves away from its side
  const layoutItem = (dock, width, height) => ({ dock, w: width, h: height, minW: MIN_W, minH: height, shrink: true });
  registerDock('playback', {
    item: free => box.offsetHeight && isDocked(current) ? layoutItem(current, Math.min(wanted(), free.x2 - free.x1), box.offsetHeight) : null,
    apply: rect => Object.assign(box.style, { left: rect.x + 'px', top: rect.y + 'px', width: Math.round(rect.w) + 'px' }),
  });
  const save = () => {
    State.settings.set('playback-float', formatDockSetting(current));
    saveSettings();
  };

  // dragged by a press anywhere on it but the track, as the legend is; `grab` stays under the pointer
  let press = null, dragging = false, moved = false;
  box.addEventListener('pointerdown', e => {
    if (e.button !== 0 || (e.target.closest && e.target.closest('#sim-track, #playback-width-line, button'))) return;
    e.preventDefault();
    const b = box.getBoundingClientRect();
    press = { x: e.clientX, y: e.clientY, grab: { x: e.clientX - b.left, y: e.clientY - b.top } };
    document.addEventListener('pointermove', onMove);
    document.addEventListener('pointerup', end);
    document.addEventListener('pointercancel', end);
  });
  function onMove(e) {
    if (!press) return;
    if (!dragging) {
      if (Math.hypot(e.clientX - press.x, e.clientY - press.y) < DRAG_PX) return;
      dragging = true;
      dockLast('playback');
      document.body.style.cursor = 'grabbing';
    }
    const c = container.getBoundingClientRect();
    const x = e.clientX - c.left - press.grab.x, y = e.clientY - c.top - press.grab.y;
    const w = box.offsetWidth, h = box.offsetHeight, free = freeArea(container);
    let dock = decideDock(x, y, w, h, free, CORNER_IN, false);
    if (!dock && (current.corner || current.edge)) {
      const kept = decideDock(x, y, w, h, free, CORNER_OUT, false);
      if (kept && dockKey(kept) === dockKey(current)) dock = kept;
    }
    if (!dock) {
      const side = decideSide(x, y, w, h, free, SIDE_IN, SIDES) || (current.side ? decideSide(x, y, w, h, free, SIDE_OUT, [current.side]) : null);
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
  box.addEventListener('click', e => { if (moved) { e.stopPropagation(); e.preventDefault(); } }, true);
  box.addEventListener('dblclick', e => {
    if (e.target.closest && e.target.closest('#sim-track, #playback-width-line, button')) return;
    State.settings.set('playback-width', 0);
    place(DEFAULT_PLACE);
    save();
  });

  document.getElementById('sim-play')?.addEventListener('click', () => { if (State.simEngine) State.simEngine.toggle(); });

  const build = document.getElementById('sim-build');
  const syncBuild = () => {
    build?.setAttribute('aria-pressed', String(State.settings.get('playback-build')));
  };
  build?.addEventListener('click', () => { if (State.settings.toggle('playback-build')) saveSettings(); });
  State.settings.onChange(keys => { if (keys.includes('playback-build')) syncBuild(); });
  syncBuild();

  const speed = document.getElementById('sim-speed');
  const speedLabel = value => (SPEEDS.find(s => s[0] === value) || [value, value + '×'])[1];
  const syncSpeed = () => { if (speed) speed.textContent = speedLabel(State.settings.get('playback-speed')); };
  speed?.addEventListener('click', e => {
    e.stopPropagation();   // a click on the page closes the menu
    const below = speed.getBoundingClientRect();
    showContextMenu(below.left, below.bottom + 4, SPEEDS.map(([value, label]) => {
      const item = Object.assign(document.createElement('button'), { className: 'menu-radio' });
      const icon = Object.assign(document.createElement('span'), { className: 'menu-icon', textContent: State.settings.get('playback-speed') === value ? '✓' : '' });
      item.append(icon, label);
      item.addEventListener('click', () => { State.settings.set('playback-speed', value); saveSettings(); });
      return item;
    }));
  });
  State.settings.onChange(keys => { if (keys.includes('playback-speed')) syncSpeed(); });
  syncSpeed();

  // The width handle: dragging away from the end that the box is held at widens it, and the held end stays
  let sizing = null;
  widthLine.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    e.preventDefault();
    beginDockSizing('playback');
    sizing = { x: e.clientX, width: box.offsetWidth, left: box.getBoundingClientRect().left - container.getBoundingClientRect().left, place: { ...current }, free: freeArea(container) };
    widthLine.setPointerCapture(e.pointerId);
    document.body.style.cursor = 'col-resize';
  });
  widthLine.addEventListener('pointermove', e => {
    if (!sizing) return;
    const p = sizing.place, drag = (e.clientX - sizing.x) * (flipped(p) ? -1 : 1);
    const f = sizing.free, room = p.corner || p.side ? f.x2 - f.x1 : f.x2 - p.x;
    const wantedWidth = Math.round(Math.max(MIN_W, Math.min(sizing.width + drag, room)));
    // on the top or bottom it grows to the right of its start, which stays
    const placeAt = length => {
      if (p.corner) return { corner: p.corner, vertical: false };
      if (!p.side) return p;
      const travel = f.x2 - f.x1 - length;
      return { side: p.side, at: travel > 0 ? Math.max(0, Math.min(1, (sizing.left - f.x1) / travel)) : 0, vertical: false };
    };
    const h = box.offsetHeight;
    const width = Math.round(fitDockSize('playback', { w: sizing.width, h }, { w: wantedWidth, h }, to => isDocked(placeAt(to.w)) ? layoutItem(placeAt(to.w), to.w, h) : null).w);
    State.settings.set('playback-width', width);
    place(placeAt(width));
  });
  const endSizing = () => {
    if (!sizing) return;
    sizing = null;
    document.body.style.cursor = '';
    endDockSizing();
    save();
  };
  widthLine.addEventListener('pointerup', endSizing);
  widthLine.addEventListener('pointercancel', endSizing);
  widthLine.addEventListener('dblclick', () => { State.settings.set('playback-width', 0); place(current.corner ? { corner: current.corner, vertical: false } : current); save(); });

  // it follows the views that bound the free area, and is placed when it is shown (simulation.js sets its display)
  const refit = () => { if (!press && !sizing) place(current); };
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(refit);
    [container, box, ...['menubar', 'right_pane', 'gantt-pane'].map(id => document.getElementById(id))].forEach(node => node && observer.observe(node));
  }
  window.addEventListener('resize', refit);
  new MutationObserver(refit).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  let display = box.style.display;   // only that of its style: the layout changes the rest, which a refit would undo and start over
  new MutationObserver(() => { if (box.style.display !== display) { display = box.style.display; refit(); } }).observe(box, { attributes: true, attributeFilter: ['style'] });
  State.settings.onChange(keys => {
    if (keys.includes('progress-bar') && State.settings.get('progress-bar')) dockLast('playback');
    if (press || sizing || !(keys.includes('playback-float') || keys.includes('playback-width'))) return;
    place(parseDockSetting(State.settings.get('playback-float')) || DEFAULT_PLACE);
  });
  place(current);
}
