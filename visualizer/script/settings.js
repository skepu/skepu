// settings.js — Centralised settings persistence and menu sync.
// Reads/writes State.settings instead of hidden DOM form controls.
import { knownTheme, SETTINGS_KEY } from './appearance.js';
import { syncToolGroups } from './quick_actions.js';
import { State } from './state.js';
import { setPaneOpen } from './panes.js';
import { setWheelZooms } from './panzoom.js';
import { setTooltipsEnabled } from './tooltip.js';
import { isHierarchyMode } from './treemap_model.js';

var STORAGE_KEY = SETTINGS_KEY;

/** For a page that keeps its layout apart from the viewer's; call before loadSettings. */
export function useSettingsKey(key) { STORAGE_KEY = key; }

/**
 * The source pane's width, or the width it is sliding to: its inline flex-basis (a gutter drag, the stored width). offsetWidth is the width now, which
 * is wrong while the pane slides open (0 at the start).
 */
function paneWidth(el) {
  var m = /(\d+(?:\.\d+)?)px\s*$/.exec(el.style.flex || '');
  var w = m ? Math.round(+m[1]) : el.offsetWidth;
  return w > 0 ? w : 0;
}

/** Pane sizes are read from the page into the settings; a hidden pane has none and keeps the stored one. */
function measurePanes() {
  var rightEl = document.getElementById('right_pane');
  var infoEl  = document.getElementById('info_window');
  if (State.settings.get('source-open') && State._traceLoaded && rightEl) {
    var w = paneWidth(rightEl);
    if (w > 0) State.settings.set('right-pane-width', w);
  }
  if (infoEl && rightEl && infoEl.offsetHeight > 40 && State._traceLoaded)
    State.settings.set('info-pane-ratio', infoEl.offsetHeight / rightEl.offsetHeight);
}

export function saveSettings() {
  measurePanes();
  localStorage.setItem(STORAGE_KEY, JSON.stringify(State.settings.persisted()));
}

/** The source view is created before the settings load, so it is told their values. */
function applyToSourceView() {
  if (!State.sourceView) return;
  State.sourceView.setCodePaths(State.settings.get('code-paths'));
  State.sourceView.setPinDefinitions(State.settings.get('pin-definitions'));
  State.sourceView.setWrapLines(State.settings.get('wrap-lines'));
}

function applyTooltips() { setTooltipsEnabled(State.settings.get('tooltips')); }

export function loadSettings() {
  var stored = localStorage.getItem(STORAGE_KEY);
  var s;
  try { s = stored && JSON.parse(stored); } catch(e) { s = null; }
  if (s) {
    var kept = {};
    [['check', s.checkboxes], ['select', s.selects], ['layout', s.layout]].forEach(function(section) {
      State.settings.keys(section[0]).forEach(function(id) {
        if (section[1] && section[1][id] != null) kept[id] = section[1][id];
      });
    });
    // predates the single Aggregate setting: an on/off check plus the key to aggregate by
    if (s.checkboxes && 'collapse_iteration' in s.checkboxes && !(s.selects && 'aggregate' in s.selects))
      kept.aggregate = s.checkboxes.collapse_iteration ? ((s.selects && s.selects.aggregate_by) || 'name') : 'none';
    // a choice the menu no longer offers (a removed colour scheme) is dropped
    State.settings.keys('select').forEach(function(id) {
      var items = Array.from(document.querySelectorAll('.menu-radio[data-ctrl="' + id + '"]'));
      if (id === 'graph-mode' && kept[id] === 'none') return;   // the Graph title's off, which a menu need not list
      if (id in kept && items.length && !items.some(function(b) { return b.dataset.value === kept[id]; })) delete kept[id];
    });
    if ('hljs-theme' in kept) kept['hljs-theme'] = knownTheme(kept['hljs-theme']);
    State.settings.update(kept);
    if (typeof _applyHljsTheme === 'function') _applyHljsTheme(State.settings.get('hljs-theme'));
  }
  syncSettingsMenu();
  applyToSourceView();
  applyTooltips();
  setWheelZooms(State.settings.get('wheel-zoom'));
  if (typeof syncExternalMenuIcons === 'function') syncExternalMenuIcons();
  if (typeof syncSpectrumMenuIcons === 'function') syncSpectrumMenuIcons();
}

/** Applies a layout setting to the page, whoever changed it. */
State.settings.onChange(function(keys) {
  var get = function(key) { return State.settings.get(key); };
  if (keys.includes('wheel-zoom')) setWheelZooms(get('wheel-zoom'));
  if (keys.includes('progress-bar') && State.simEngine) State.simEngine.setProgressBarEnabled(get('progress-bar'));
  if (keys.includes('playback-build') && State.simEngine) State.simEngine.setBuildUp(get('playback-build'));
  if (keys.includes('playback-speed') && State.simEngine) State.simEngine.setSpeed(get('playback-speed'));
  if (keys.includes('tooltips')) applyTooltips();
  if (keys.includes('code-paths') || keys.includes('pin-definitions') || keys.includes('wrap-lines')) applyToSourceView();
  if (keys.includes('gantt-open')) syncSettingsMenu();
  if (typeof syncExternalMenuIcons === 'function') syncExternalMenuIcons();
});

// scoped to the menu row: a query over the page takes milliseconds with a long source file, and this runs at every setting change
const menuItems = selector => (document.getElementById('menu-row') || document).querySelectorAll(selector);

/** `data-mpi` items show for MPI traces, `data-counters` items for traces that have counters and `data-threads` items for traces that have the runs of the threads; a choice already made stays shown. */
function syncMpiItems() {
  [['[data-mpi]', function() { return State._isMpi; }], ['[data-counters]', function() { return State._hasCounters; }], ['[data-threads]', function() { return State._hasThreads; }]].forEach(function(kind) {
    menuItems(kind[0]).forEach(function(btn) {
      var chosen = btn.classList.contains('menu-radio') && State.settings.get(btn.dataset.ctrl) === btn.dataset.value;
      btn.hidden = !kind[1]() && !chosen;
    });
  });
}

/** The titles of the items that syncTraceItems adds to, as the page has them: a lock writes its own over them. */
function rememberTitles() {
  menuItems('[data-in-trace]').forEach(function(item) { if (item.dataset.baseTitle === undefined) item.dataset.baseTitle = item.title; });
}

/**
 * An item with `data-in-trace="<kind> ..."` is dimmed (`menu-absent`) when the loaded trace has no events of those kinds, and its tooltip has their number. It
 * stays clickable: a choice can be made before another trace is loaded. A locked item keeps the reason of its lock.
 */
function syncTraceItems() {
  var counts = State._eventCounts;
  menuItems('[data-in-trace]').forEach(function(item) {
    if (item.dataset.locked) return;
    var n = counts ? item.dataset.inTrace.split(/\s+/).reduce(function(sum, kind) { return sum + (counts[kind] || 0); }, 0) : null;
    item.classList.toggle('menu-absent', n === 0);
    if (item.classList.contains('node-type') || item.classList.contains('quick-action')) return;   // a quick button has its flyout (quick_tip.js), not a title
    item.title = [item.dataset.baseTitle, n === null ? '' : n === 0 ? 'Not in the trace' : n + ' in the trace'].filter(Boolean).join('\n');
  });
  syncToolGroups();
}

/**
 * The checks that a glyph button of the menu bar stands for: the list `data-ctrl`, without those for a kind of event (`data-in-trace`, by position) that the
 * loaded trace lacks.
 */
function membersOf(btn) {
  var ids = btn.dataset.ctrl.split(/\s+/), kinds = (btn.dataset.inTrace || '').split(/\s+/), counts = State._eventCounts;
  var present = ids.filter(function(id, i) { return !counts || !kinds[i] || counts[kinds[i]] > 0; });
  return present.length ? present : ids;
}

/**
 * The glyph buttons are pressed when all their checks are on, mixed when some are. A lock holds a check out: the button follows the others, and is disabled
 * with the reason when all are held.
 */
function syncGlyphButtons() {
  var settings = State.settings;
  menuItems('.node-type').forEach(function(btn) {
    var ids = membersOf(btn), free = ids.filter(function(id) { return !settings.lock(id); });
    var shown = (free.length ? free : ids).map(function(id) { return settings.get(id); });
    btn.setAttribute('aria-pressed', shown.every(Boolean) ? 'true' : shown.some(Boolean) ? 'mixed' : 'false');
    btn.disabled = !free.length;
    var lock = free.length ? null : settings.lock(ids[0]);
    if (lock) btn.dataset.reason = lock; else delete btn.dataset.reason;
  });
}

/** The flyout of a quick button: count is null without a trace; a state replaces the count. */
export function glyphInfo(btn) {
  var counts = State._eventCounts;
  var count = counts ? (btn.dataset.inTrace || '').split(/\s+/).reduce(function(sum, kind) { return sum + (counts[kind] || 0); }, 0) : null;
  return { label: btn.dataset.label || '', count: count, reason: btn.dataset.reason || '', state: btn.dataset.state || '' };
}

/** Menu state from the settings: effective values of checks and radios; an overridden setting is disabled with the reason as tooltip. Runs on every effective change. */
export function syncSettingsMenu() {
  var settings = State.settings;
  rememberTitles();
  syncMpiItems();
  settings.keys('check').forEach(function(id) {
    // a submenu title can toggle too, and a check can be in the submenu of its own title
    menuItems('.menu-check[data-ctrl="' + id + '"], .submenu-title[data-ctrl="' + id + '"]').forEach(function(btn) {
      var lock = settings.lock(id);
      btn.querySelector('.menu-icon').textContent = settings.get(id) ? '✓' : '';
      if (btn.tagName === 'BUTTON') btn.disabled = !!lock;   // a title is locked by its data-lock element
      if (lock && btn.tagName === 'BUTTON') { btn.title = lock; btn.dataset.locked = '1'; }
      else if (btn.dataset.locked) { btn.title = ''; delete btn.dataset.locked; }
    });
  });
  var graph = document.getElementById('menu-check-graph');
  if (graph) graph.querySelector('.menu-icon').textContent = settings.get('graph-mode') !== 'none' ? '✓' : '';
  var timeline = document.getElementById('menu-check-timeline');
  if (timeline) timeline.querySelector('.menu-icon').textContent = settings.get('gantt-open') && (settings.get('timeline-gantt') || settings.get('timeline-memory')) ? '✓' : '';
  settings.keys('select').forEach(function(id) {
    var radios = Array.from(menuItems('.menu-radio[data-ctrl="' + id + '"]')), value = settings.get(id);
    // a graph that is off shows the mode it comes back with, where the menu has no item for None
    if (id === 'graph-mode' && value === 'none' && !radios.some(function(b) { return b.dataset.value === 'none'; })) value = lastGraphMode();
    radios.forEach(function(b) {
      b.querySelector('.menu-icon').textContent = b.dataset.value === value ? '✓' : '';
    });
  });
  document.documentElement.classList.toggle('no-quick-buttons', !settings.get('quick-buttons'));
  syncGlyphButtons();
  syncTraceItems();
  // an element with `data-lock` follows that setting's lock like a check: greyed, closed, the reason as its tooltip
  menuItems('[data-lock]').forEach(function(el) {
    var lock = settings.lock(el.dataset.lock);
    el.classList.toggle('menu-locked', !!lock);
    var title = el.querySelector(':scope > .menu-title, :scope > .submenu-title') || el;
    if (lock) { title.title = lock; title.dataset.locked = '1'; }
    else if (title.dataset.locked) { title.title = ''; delete title.dataset.locked; }
  });
}
State.settings.onChange(syncSettingsMenu);

export function applyStoredLayout() {
  var rightEl = document.getElementById('right_pane');
  if (rightEl) rightEl.style.flex = '0 0 ' + State.settings.get('right-pane-width') + 'px';
}

export function toggleSetting(id) {
  if (!State.settings.toggle(id)) return;
  saveSettings();
  if (typeof settingChanged === 'function') settingChanged();
}

// what only the Treemap and Circle Packing draw; the beta page's diagram follows these by itself (graph.js)
const HIERARCHY_ONLY = new Set(['group-by', 'untraced-time', 'label-value', 'label-kind', 'label-place']);

/** The graph is drawn again for a choice in the menu, unless it is not affected: the diagram's own, or a hierarchy setting while the graph is not a hierarchy. */
function redrawFor(id) {
  if (id === 'diagram-group-by') return;
  if (HIERARCHY_ONLY.has(id) && !isHierarchyMode(State.settings.get('graph-mode'))) return;
  if (typeof settingChanged === 'function') settingChanged();
}

export function menuToggleCheck(btn) {
  if (!State.settings.toggle(btn.dataset.ctrl)) return;
  saveSettings();
  if (typeof menuClose === 'function') menuClose();
  redrawFor(btn.dataset.ctrl);
}

/** A glyph button: the checks that it stands for are all turned on, unless all are on already, and then all are turned off. A check that a lock holds is left alone. */
export function menuToggleGroup(btn) {
  var ids = membersOf(btn).filter(function(id) { return !State.settings.lock(id); });
  if (!ids.length) return;
  var on = !ids.every(function(id) { return State.settings.get(id); });
  State.settings.update(Object.fromEntries(ids.map(function(id) { return [id, on]; })));
  saveSettings();
  redrawFor(ids[0]);
}

/** Timeline title: shows or hides the pane, as the pane's own handle does; the parts are set under it. */
export function toggleTimeline() {
  if (State.settings.get('gantt-open')) window.closeGanttPane(); else window.openGanttPane();
  saveSettings();
  if (typeof menuClose === 'function') menuClose();
  if (typeof settingChanged === 'function') settingChanged();
}

/** The mode that the Graph title turns on: the last one, or the default if the menu no longer offers it. */
function lastGraphMode() {
  var last = State.settings.get('graph-last'), radios = Array.from(document.querySelectorAll('.menu-radio[data-ctrl="graph-mode"]'));
  return !radios.length || radios.some(function(b) { return b.dataset.value === last; }) ? last : 'dependence-dag';
}

/** Graph title: off (None) when any graph is on, otherwise the mode it had. Not a setting of its own. */
export function toggleGraph() {
  var mode = State.settings.get('graph-mode');
  if (mode !== 'none') State.settings.set('graph-last', mode);
  State.settings.set('graph-mode', mode === 'none' ? lastGraphMode() : 'none');
  saveSettings();
  if (typeof menuClose === 'function') menuClose();
  if (typeof settingChanged === 'function') settingChanged();
}

export function menuSelectRadio(btn) {
  State.settings.set(btn.dataset.ctrl, btn.dataset.value);
  saveSettings();
  if (typeof menuClose === 'function') menuClose();
  redrawFor(btn.dataset.ctrl);
}

export function menuRestoreDefaults() {
  State.settings.restoreDefaults();
  var get = function(key) { return State.settings.get(key); };
  syncSettingsMenu();
  applyStoredLayout();
  document.getElementById('info_window').style.flex = '0 0 0em';
  document.getElementById('info_window').classList.remove('info-open');
  setPaneOpen(document.getElementById('legend'), get('legend-open'), 'height', false);
  if (typeof setHljsTheme === 'function') setHljsTheme(get('hljs-theme'));
  if (get('source-open')) { if (typeof openSourcePane === 'function') openSourcePane(); }
  else { if (typeof closeSourcePane === 'function') closeSourcePane(); }
  if (get('gantt-open')) { if (typeof openGanttPane === 'function') openGanttPane(); }
  else { if (typeof closeGanttPane === 'function') closeGanttPane(); }
  if (typeof applyMenubar === 'function') applyMenubar(get('menubar-collapsed'), false);
  applyTooltips();
  if (typeof syncSpectrumMenuIcons === 'function') syncSpectrumMenuIcons();
  saveSettings();
  if (typeof menuClose === 'function') menuClose();
}

// ── Global exposure ───────────────────────────────────────────────────────────
window.saveSettings        = saveSettings;
window.syncSettingsMenu    = syncSettingsMenu;
window.loadSettings        = loadSettings;
window.applyStoredLayout   = applyStoredLayout;
window.toggleSetting       = toggleSetting;
window.menuToggleCheck     = menuToggleCheck;
window.menuToggleGroup     = menuToggleGroup;
window.toggleTimeline      = toggleTimeline;
window.toggleGraph         = toggleGraph;
window.menuSelectRadio     = menuSelectRadio;
window.menuRestoreDefaults = menuRestoreDefaults;
