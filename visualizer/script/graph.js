// graph.js — Wires one TraceDataProvider + one GraphView into the main-page
//             singleton architecture (State, Gantt, legend).
//
// TraceDataProvider owns: fetch pipeline, colour spectrum, normalisation, and
// the cached data that all five views share.  GraphView owns the Cytoscape
// render.  This file bridges both to the legacy State/window-global surface so
// the rest of the app (ui.js, settings.js, …) continues to work unchanged while
// the view classes are progressively extracted.

'use strict';

import { showMenuWith } from './view_menu.js';
import { showPin, callUp } from './source_pins.js';
import { timelineRoom, followTimelineRoom } from './timeline_room.js';
import { State, BADGE_PLACEMENT_DELAY_MS, ANIM_SCROLL_MS } from './state.js';
import { fetchGraph, fetchGetData, fetchNote }        from './transport.js';
import { TraceDataProvider }                            from './TraceDataProvider.js';
import { GraphView }                                  from './GraphView.js';
import { TreemapView }                                from './TreemapView.js';
import { MemoryOverlay }                              from './MemoryOverlay.js';
import { isHierarchyMode }                            from './treemap_model.js';
import { FloatingTreemap }                          from './FloatingTreemap.js';
import { LegendView }                                 from './LegendView.js';
import { showSpectrumMenu, showChoiceMenu }                           from './appearance.js';
import { InfoView }                                     from './InfoView.js';
import { SourceCodeView }                               from './SourceCodeView.js';
import { TimelineView }                                 from './TimelineView.js';
import { SimulationEngine }                             from './simulation.js';
import { ReplayFx }                                     from './replay_fx.js';
import { showDarkMode } from './appearance.js';
import { initNotes } from './note_view.js';

// ── Menubar render indicator ──────────────────────────────────────────────────
// Touches only #render-indicator in the menu bar.  GraphView manages its own
// graph-area overlay (#cy-layout-overlay) with snapshot transitions internally.

var _menubarIndicatorTimer = null;
var MENUBAR_INDICATOR_DELAY_MS = 150;  // short renders finish before this fires

function showMenubarIndicator() {
  clearTimeout(_menubarIndicatorTimer);
  _menubarIndicatorTimer = setTimeout(function() {
    _menubarIndicatorTimer = null;
    var ind = document.getElementById('render-indicator');
    if (ind) ind.classList.add('active');
  }, MENUBAR_INDICATOR_DELAY_MS);
}

function hideMenubarIndicator() {
  clearTimeout(_menubarIndicatorTimer);
  _menubarIndicatorTimer = null;
  var ind = document.getElementById('render-indicator');
  if (ind) ind.classList.remove('active');
}

// ── SourceCodeView timing constants ──────────────────────────────────────────
SourceCodeView.BADGE_PLACEMENT_DELAY_MS = BADGE_PLACEMENT_DELAY_MS;

// ── TraceDataProvider singleton ───────────────────────────────────────────────
// Owns the fetch pipeline, colour spectrum, and all cached response data.

var _provider = new TraceDataProvider({
  fetchGraph:    fetchGraph,
  fetchNodeData: fetchGetData,
  settings:      State.settings,      // shared reference — settings are always in sync
  colorSpectrum: State.settings.get('color-spectrum'),
});

// Sync State data caches immediately when new data arrives so that Gantt,
// source pane, SimulationEngine, and the legend can read them.
// Rendering side-effects (badges, legend) fire from onRenderEnd
// (after Cytoscape is ready) since LegendView.render() calls hasElements().
// TimelineView renders directly from 'data' (no Cytoscape dependency).
_provider.on('data', function(rawData, minmax) {
  State._lastMinmax     = minmax;
  State._lastGraphNodes = rawData.nodes;
  State._lastNodeCount  = rawData.nodes.length;
  // allRegionPids is replaced (not mutated) by the provider each fetch.
  State._allRegionPids     = _provider.allRegionPids;
  State._allFusionPids     = _provider.allFusionPids;
  State._regionParents     = _provider.regionParents;
});

// ── GraphView singleton ───────────────────────────────────────────────────────
// _simEngine is declared here so the onRenderStart closure can reference it
// even though SimulationEngine is instantiated later (after all singletons exist).
var _simEngine = null;

var _view = new GraphView(document.getElementById('cy'), {

  provider: _provider,

  onRenderStart: function() {
    if (_simEngine) _simEngine.stop();
    // Show the menubar spinner only after a trace has been loaded — the initial
    // empty-state render (worker returns zero nodes immediately) should be silent.
    if (State._traceLoaded) showMenubarIndicator();
    // Dismiss any pending alert — settings were just reapplied.
    if (typeof clearAlert === 'function') clearAlert();
  },

  onRenderEnd: function(stats) {
    // State data caches were already updated in the provider 'data' listener above.
    // TimelineView renders from the 'data' event (no Cytoscape dependency).
    // Source-pane highlight clearing and badge placement are driven by the provider's
    // 'fetchstart' and 'renderend' events via _sourceView.attachProvider(_provider).
    _legendView.render(State.settings.get('dark-mode'));

    // Hide the menubar spinner.
    hideMenubarIndicator();

    // Update the ⓘ info dropdown with counts and timings from this render.
    function _set(id, val) {
      var el = document.getElementById(id);
      if (el && val != null) el.textContent = val;
    }
    _set('event-count',    stats.eventCount);
    _set('node-count',     stats.nodeCount);
    _set('edge-count',     stats.edgeCount);
    _set('snapshot-count', stats.snapshotCount);
    // gantt-count is owned by TimelineView (countEl option) — it writes the
    // actual rendered bar count which may differ from timeline_nodes.length.
    _set('modeling-time',  stats.modelingMs);
    _set('rendering-time', stats.renderingMs);
    if (stats.modelingMs != null && stats.renderingMs != null)
      _set('response-time', stats.modelingMs + stats.renderingMs);
  },

  onError: function(err) {
    hideMenubarIndicator();
    if (typeof showAlert === 'function')
      showAlert('Graph render failed: ' + (err && err.message ? err.message : err));
  },

  onNodeHover: function(nodeId) {
    if (State.sourceView) State.sourceView.highlightBadgeNode(nodeId);
  },

  onNodeHoverEnd: function(nodeId) {
    if (State.sourceView) State.sourceView.clearBadgeHighlight();
  },

  onEdgeHover: function(fromId, toId) {
    if (State.sourceView) State.sourceView.highlightBadgeArrow(fromId, toId);
  },

  onEdgeHoverEnd: function(fromId, toId) {
    if (State.sourceView) State.sourceView.clearBadgeArrowHighlight();
  },

});

// ── Share mutable singleton state ─────────────────────────────────────────────
// settings: same object reference so ui.js checkbox/select changes are seen
// immediately by both GraphView's style functions and the provider's fetch params.
_view.settings = State.settings;

// Publish references so other modules can reach view/provider methods without
// a circular import through graph.js.
State.graphView = _view;

// ── TreemapView: draws in place of the graph in the Treemap and Circle Packing modes ──
var _treemapView = new TreemapView(document.getElementById('hier'), { provider: _provider });
State.treemapView = _treemapView;
_view.hierarchyView = _treemapView;
_treemapView.notePick = function(id, rect) { State.notes?.pick(id, rect, 'treemap'); };
_treemapView.noteItems = function(nodeId, point) { return State.notes?.items(nodeId, point, 'treemap') ?? []; };
// The Treemap of the beta page floats over the graph, whatever the graph mode is (treemap_float.js)
var _floatTreemap = document.getElementById('treemap-hier') ? new FloatingTreemap(document.getElementById('treemap-hier'), { provider: _provider }) : null;
State.floatTreemap = _floatTreemap;
// a right click on a node of the diagram: its items, and how the diagram is grouped
if (_floatTreemap) _floatTreemap.viewMenu = function(x, y, items) {
  return showMenuWith(x, y, items, document.querySelector('[data-ctrl="diagram-group-by"]')?.closest('.submenu'));
};
// Without a graph the timeline sits in the left pane, below the legend, so that the source pane keeps the full height; otherwise it spans the window
function _placeTimeline(inLeftPane) {
  if (document.documentElement.dataset.profile === 'beta') return;   // always in the left column
  var pane = document.getElementById('gantt-pane'), left = document.getElementById('left_pane');
  if (inLeftPane === (pane.parentNode === left)) return;
  if (inLeftPane) left.appendChild(pane); else document.getElementById('gantt-resizer').after(pane);
  if (_timelineView && _timelineView.paneOpen) _timelineView.reRenderPreservingScroll();   // a moved element loses its scroll
}
function _showHierarchy() {
  document.body.classList.toggle('hierarchy-mode', isHierarchyMode(State.settings.get('graph-mode')));
  var off = State.settings.get('graph-mode') === 'none';
  document.body.classList.toggle('graph-off', off);
  // on the pages of fixed panes the timeline takes the place of the graph
  document.body.classList.toggle('no-graph', off && document.documentElement.dataset.profile !== 'beta');
  _placeTimeline(off);
  _treemapView.render();
}
_showHierarchy();
State.provider  = _provider;

// The collapse state is the provider's: the Actions menu (ui.js) writes it through State, the
// double click on a region (GraphView) and the next fetch read it through the provider. They must be
// one object.
State._collapsedNodes = _provider.collapsedNodes;

// ── The memory at a time picked by a click in the memory plot: a treemap over the graph area ──
var _memoryOverlay = new MemoryOverlay(document.getElementById('memory-overlay'), { provider: _provider, onClose: function() { _timelineView.clearLock(); },
  onHover: function(container) { _timelineView.markContainer(container); } });
State.memoryOverlay = _memoryOverlay;

// ── LegendView singleton ──────────────────────────────────────────────────────

var _legendView = new LegendView(document.getElementById('legend'), _view, { hoverGraph: function() { return _view._cy; },
  markHierarchy: function(predicate) { return _treemapView.markMatching(predicate); },
  markFloating: function(predicate) { return _floatTreemap ? _floatTreemap.markMatching(predicate) : 0; },
  markTimeline: function(predicate) { return _timelineView.markMatching(predicate); },
  clearHighlight: function() { _view._provider._emit('clear', { background: false }); },
  onSelect: function(callback) { _view._provider.on('select', callback); }, onColorByClick: function(x, y) { showChoiceMenu(x, y, document.querySelectorAll('[data-ctrl="node-color-log"], [data-ctrl="node-color-call"]'),
    function(b) { const value = State.settings.get(b.dataset.ctrl); return b.dataset.value === undefined ? value : value === b.dataset.value; }); }, onSpectrumClick: function(x, y) { showSpectrumMenu(x, y, State.settings.get('color-spectrum'), function(name) { window.colorSpectrumChanged(name); }); } });
_legendView.settings = State.settings;  // same reference as _view.settings

// Wire the legend back into the graph view so hover events can highlight entries.
_view.legendView = _legendView;

// Expose to ui.js (syncSpectrumMenuIcons) and settings.js (window.renderLegend).
State.legendView = _legendView;
_treemapView.legend = _legendView;   // hovering a leaf marks its entry
if (_floatTreemap) _floatTreemap.legend = _legendView;
window.renderLegend = function() { _legendView.render(State.settings.get('dark-mode')); };

// ── Notes (the beta page) ───────────────────────────────────────────────

if (document.documentElement.dataset.profile === 'beta') {
  _view.notes = State.notes = initNotes({
    view:     _view,
    call:     fetchNote,
    onChange: function() { _legendView.render(State.settings.get('dark-mode')); },
    notes:    function() { return _provider.notes; },
    onAdd:    function(note) { _provider.noteAdded(note); },
    onEdit:   function(id, changes) { _infoView.noteChanged(id, changes); _provider.noteChanged(id, changes); },
    // what a click on the note in the graph does: its node is selected in the views, the note in the graph
    onPick:   function(note, source, iterIdx) {
      _provider._emit('clear', { background: false });
      if (note.anchor_id) _provider._emit('select', { nodeId: note.anchor_id, source: source, iterIdx: iterIdx });
      _view.highlightNote(note.id);
    },
    onError:  function(err) { if (typeof showAlert === 'function') showAlert('Note failed: ' + (err && err.message ? err.message : err)); },
  });
}

// ── SourceCodeView singleton ──────────────────────────────────────────────────

var _sourceView = new SourceCodeView({
  initialTheme: State.settings.get('hljs-theme'),
  codePaths:    State.settings.get('code-paths'),
  pinDefinitions: State.settings.get('pin-definitions'),

  onThemeChange: function(theme) {
    State.settings.set('hljs-theme', theme);
    if (typeof saveSettings === 'function') saveSettings();
  },

});

State.sourceView = _sourceView;

// Attach the source view to the provider:
//   'fetchstart'  → clears line highlight + stale badges
//   'renderend'   → places fresh badges after layout completes
//   'select'      → highlights the source line when another view selects a node
_sourceView.attachProvider(_provider);

// ── Global exposure for inline onclick handlers ───────────────────────────────
// index.html menu buttons call setHljsTheme / _applyHljsTheme as window globals;
// worker-loader.js button onclicks call switchTab.
export function switchTab(btn, idx) {
  showPin(null);
  _sourceView.switchTab(btn, idx);
}

export function setHljsTheme(theme) {
  _sourceView.setTheme(theme); 
}

window.switchTab       = switchTab;
window.setHljsTheme    = setHljsTheme;
window._applyHljsTheme = function(theme)     { _sourceView.restoreTheme(theme); };

// ── InfoView singleton ────────────────────────────────────────────────────────

var _infoView = new InfoView({
  provider: _provider,

  onOpaqueNodes: function(ids) {
    State.opaqueNodes = ids;
  },

  onSelectIteration: function(nodeId, iterIdx) {
    if (State.graphView) State.graphView.selectNode(nodeId, { zoom: false });
    if (State.timelineView) State.timelineView.scrollToInterval(nodeId, iterIdx);
  },

  onOpen: function() {
    if (typeof openInfoPane === 'function') openInfoPane();
  },

  onShowSource: function(place) {
    showPin(null);
    if (State.sourceView) State.sourceView.highlightSourceLine(place.line, place.file, undefined, place.end_line);
  },

  noteEntry: function(note) {
    return State.notes ? State.notes.entry(note) : null;
  },

  onDefinitions: function(definitions, call) {
    if (State.sourceView) State.sourceView.showDefinitions(definitions, call);
  },

  canShowSource: function(file) {
    return !!State.sourceView && State.sourceView.hasSourceFile(file);
  },

  onError: function(err) {
    if (typeof showAlert === 'function')
      showAlert('Could not load node info: ' + (err && err.message ? err.message : err));
  },
});

State.infoView = _infoView;

export function setInfoViewOnHighlightNode(func) {
  _infoView._onHighlightNode = func;
}

/** Which source files the links of the info pane can show (the editor: the ones that it has found). */
export function setInfoViewCanShowSource(func) {
  _infoView._canShowSource = func;
}

/** Sets the handler that marks the places of a call (instance, user functions, the call itself) in the editor. */
export function setInfoViewOnDefinitions(func) {
  _infoView._onDefinitions = func;
}

/** The editor shows the lines of a definition in its own file: what the links of the info pane do. */
export function setInfoViewOnShowSource(func) {
  _infoView._onShowSource = func;
}

// ── TimelineView singleton ────────────────────────────────────────────────────

var _timelineView = new TimelineView(
  document.getElementById('gantt-svg-container'), {
    paneEl:          document.getElementById('gantt-pane'),
    zoomEl:          document.getElementById('gantt-zoom'),
    resizerEl:       document.getElementById('gantt-resizer'),
    initialHeight:   State.settings.get('gantt-height'),
    room:            timelineRoom,
    countEl:         document.getElementById('gantt-count'),
    initialScale:    State.settings.get('gantt-scale'),
    initialOpen:     State.settings.get('gantt-open'),
    onPaneToggle:    function() { if (typeof syncExternalMenuIcons === 'function') syncExternalMenuIcons(); },
    onSettingsChange: function() { if (typeof saveSettings === 'function') saveSettings(); },
    onScaleChange:   function(scale) { State.settings.set('gantt-scale', scale); },
    onMemoryPick:    function(time, start) {
      var floating = !!document.getElementById('treemap-box');   // its window has the overlay on the beta page
      if (!floating && State.settings.get('graph-mode') === 'none') return;   // no graph area for the overlay
      if (time !== null && floating && !State.settings.get('treemap-open')) { State.settings.set('treemap-open', true); if (typeof saveSettings === 'function') saveSettings(); }
      if (time !== null) callUp('treemap');
      if (time === null) _memoryOverlay.close(); else _memoryOverlay.show(time, start); },
    onNoteClick:     function(id, rect, iterIdx) { State.notes?.pick(id, rect, 'gantt', iterIdx); },
    noteItems:       function(nodeId, point, iterIdx) { return State.notes?.items(nodeId, point, 'gantt', iterIdx) ?? []; },
    onSimBarClick:   function(nodeId, iterIdx) {
      return !!(_simEngine && _simEngine.ganttClick(nodeId, iterIdx));
    },
    getSimDragging:  function() { return !!(_simEngine && _simEngine.isDragging); },
    animScrollMs:    ANIM_SCROLL_MS,
  }
);

State.timelineView = _timelineView;
followTimelineRoom(function() { _timelineView.setPaneHeight(_timelineView.chosenHeight); });

// Attach to the provider so the chart renders as soon as data arrives
// (before Cytoscape layout — the Gantt has no Cytoscape dependency).
_timelineView.attachProvider(_provider);

// Provider 'select' — any view (GraphView, TimelineView, SourceCodeView) emits
// this when the user clicks a node, bar, or badge.  Each view has already
// registered its own listener to update its visual state (skipping its own
// source to prevent echo-back).  graph.js only handles the concerns that live
// outside the individual view classes: the InfoView and State tracking.
var _infoCloseTimer = null;
var INFO_CLOSE_GRACE_MS = 100;   // a click on an element clears and then selects: the info panel stays open for the one that follows

_provider.on('select', function(ev) {
  clearTimeout(_infoCloseTimer);
  State._ganttSelectedNodeId = ev.nodeId;
  State._selectedRank = ev.rank != null ? ev.rank : null;
  // traceIdx is the raw trace-file index used by InfoView for line highlighting.
  // It is distinct from iterIdx (0-based iteration) and is only present in
  // events emitted by simulation.js. (An iteration number is not a trace index.)
  var infoIdx = ev.traceIdx;
  if (State.infoView) State.infoView.open(ev.nodeId, ev.source, infoIdx, ev.reveal, ev.iterIdx);
});

// Provider 'clear' — emitted by GraphView on background click.  Each view
// clears its own visual selection via its own listener (registered in
// attachProvider).  graph.js handles the State-level cleanup that lives
// outside the view classes.
_provider.on('clear', function(ev) {
  State.opaqueNodes          = [];   // setter also calls view.setOpaqueNodes([])
  State._ganttSelectedNodeId = null;
  clearTimeout(_infoCloseTimer);
  if (typeof closePopup !== 'function') return;
  // not a click on the background: a selection may follow at once, and the panel that closed and opened again would flash (slide, fused)
  if (ev && ev.background === false) _infoCloseTimer = setTimeout(closePopup, INFO_CLOSE_GRACE_MS);
  else closePopup();
});

// ── The views follow the settings ─────────────────────────────────────────────
// A setting change reaches the views whoever makes it (menu, loadSettings, Restore Defaults).
State.settings.onChange(function(keys) {
  var get = function(key) { return State.settings.get(key); };
  if (keys.includes('graph-mode')) { _showHierarchy(); if (get('graph-mode') === 'none' && !_floatTreemap) _memoryOverlay.close(); }   // the overlay of the other pages is over the graph
  if (keys.includes('gantt-open')) {
    _timelineView._paneOpen = get('gantt-open');
    // closed by the setting alone, not by close(): collapsed at once
    if (!get('gantt-open')) _timelineView.collapse();
  }
  if (keys.includes('gantt-scale')) _timelineView.setScale(get('gantt-scale'));
  if (keys.includes('gantt-height')) _timelineView.setPaneHeight(get('gantt-height'));
  // the floating Treemap lays out again for what changes how it is drawn (the graph's follows the fetch that these also cause)
  if (_floatTreemap && _floatTreemap.active && keys.some(function(k) { return k === 'diagram-group-by' || k === 'untraced-time' || k === 'node-color-call' || k === 'node-color-log' || k === 'color-spectrum' || k.indexOf('label-') === 0; })) _floatTreemap.render();
  if (keys.includes('dark-mode')) {
    showDarkMode(get('dark-mode'));   // the timeline reads the class
    _view.darkMode = get('dark-mode');
    _treemapView.render();   // region shades
    if (_floatTreemap) _floatTreemap.render();
    _sourceView.refreshSelectionColors();   // the accent changed
    if (_timelineView._paneOpen) _timelineView.reRenderPreservingScroll();
  }
  if ((keys.includes('timeline-threads') || keys.includes('timeline-coherency')) && _timelineView._paneOpen) _timelineView.reRenderPreservingScroll();
  if (keys.includes('treemap-open') && !get('treemap-open')) _memoryOverlay.close();   // closing the window ends the memory view in it: it opens as the trace treemap
  if (keys.includes('gantt-open') && !get('gantt-open') || keys.includes('timeline-memory') && !get('timeline-memory')) _memoryOverlay.close();   // it belongs to the memory plot
  if (keys.includes('timeline-gantt') || keys.includes('timeline-memory')) {
    // the pane is open while a part is on: turning the last off closes it, turning one on opens it
    const any = get('timeline-gantt') || get('timeline-memory');
    State._ganttSelectedNodeId = null;
    if (!any && get('gantt-open')) window.closeGanttPane();
    else if (any && !get('gantt-open')) window.openGanttPane();
    else if (_timelineView._paneOpen) _timelineView._render();
  }
  if (keys.includes('color-spectrum')) {
    _provider.colorSpectrum = get('color-spectrum');   // read by spectrumColor()
    _view.setColorSpectrum(get('color-spectrum'));     // restyles now; the re-render follows
  }
});

// ── Forward State.opaqueNodes writes to the view ─────────────────────────────
// InfoView sets State.opaqueNodes = [...] via the onOpaqueNodes callback.
var _opaqueNodesStore = State.opaqueNodes;
Object.defineProperty(State, 'opaqueNodes', {
  get: function()    { return _opaqueNodesStore; },
  set: function(val) { _opaqueNodesStore = val; _view.setOpaqueNodes(val); },
  configurable: true,
  enumerable:   true,
});

// ── SimulationEngine singleton ────────────────────────────────────────────────

_simEngine = new SimulationEngine(_provider, {
  progressEl:  document.getElementById('playback-box') || document.getElementById('sim-progress'),
  trackEl:     document.getElementById('sim-track'),
  fillEl:      document.getElementById('sim-progress-fill'),
  handleEl:    document.getElementById('sim-progress-handle'),
  ticksEl:     document.getElementById('sim-ticks'),
  playPauseEl: document.getElementById('sim-btn-playpause'),
  // the progress bar is shown when a simulation starts: the page has the setting and the menu item
  onActivate:  function() { if (!State.settings.get('progress-bar') && typeof window.setProgressBar === 'function') window.setProgressBar(true); },
});
State.simEngine = _simEngine;
new ReplayFx(_provider, _view);   // acts while the engine builds the graph

export function renderImage() {
  _view.exportImage('graph.png');
}

export function stopRendering() {
  hideMenubarIndicator();
  _view.stop(); 
}

// ── Global exposure ───────────────────────────────────────────────────────────
// HTML inline handlers and worker-loader.js reach these as window globals.
// State.graphView / State.provider / State.simEngine are the canonical references.
window.fetchViewDataAndRender = function() { closePopup(); _provider.fetch(); };
window.renderImage            = renderImage;
window.zoomToFit              = function(id)  { _view.zoomToFit(id); };
window.zoomToFitGroup         = function(ids) { _view.zoomToFitGroup(ids); };

// stopRendering: abort the fetch, cancel the layout, hide the indicator.
window.stopRendering = stopRendering;

// Simulation controls for HTML inline onclick handlers.
export function simToggle() {
  _simEngine.toggle();
}

window.simStart  = function() { _simEngine.start(); };
window.simPause  = function() { _simEngine.pause(); };
window.simToggle = simToggle;
