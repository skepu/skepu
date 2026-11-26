// GraphView.js — Cytoscape-based SkePU DAG renderer (provider-mode only).
//
// Renders a SkePU execution-trace graph inside an arbitrary container element.
// All state is instance-local; multiple GraphView instances can coexist on the
// same page independently.  A TraceDataProvider is always required — it owns
// the fetch pipeline, colour spectrum, region collapse state, and the data
// caches shared with TimelineView and SourceCodeView.
//
// ── Quick start ───────────────────────────────────────────────────────────────
//
//   import { GraphView }       from './GraphView.js';
//   import { TraceDataProvider } from './TraceDataProvider.js';
//
//   const provider = new TraceDataProvider({ fetchGraph: myFetch, settings: {} });
//   const view = new GraphView(document.getElementById('my-graph'), {
//       provider,
//       onRenderEnd: stats => console.log(stats.nodeCount, 'nodes'),
//   });
//
//   view.resetFirstLoad();   // call once after loading a new trace
//   view.render();           // → provider.fetch() → 'data' event → render
//
// ── Constructor options ───────────────────────────────────────────────────────
//
//   provider              Required. TraceDataProvider instance.
//   dagreWorkerUrl        URL for dagre-worker.js.
//   elkWorkerUrl          URL for elk.bundled.js (hierarchical traces).
//   settings              Initial settings object (merged with defaults).
//   darkMode              Boolean; auto-detected from <html class="dark-mode"> if omitted.
//   onEdgeClick(data)     Called when a graph edge is clicked.
//   onRenderStart()       Called at the start of each render.
//   onRenderEnd(stats)    Called after layout completes.
//                         stats: { nodeCount, edgeCount, eventCount, snapshotCount,
//                                  modelingMs, renderingMs }
//   onError(err)          Called on non-abort render failures.

'use strict';

import { buildGraphStyle } from './graph_style.js';
import { PAN_ZOOM_OPTIONS, bindPanZoom, ZOOM_FIT_PAD, roomAround, freeFor, animateFit, animateFitUnlessInView, FitKeeper } from './panzoom.js';
import { showTooltip, hideTooltip, positionTooltip, nodeTooltipText, edgeTooltipText } from './tooltip.js';
import { highlightSelection, bindHover } from './graph_interaction.js';
import { basePattern, callCategory } from './TraceDataProvider.js';
import { badgeNodesToShow } from './badges.js';
import { toSettings } from './settings_model.js';
import { isHierarchyMode, isDagless } from './treemap_model.js';
import { showContextMenu, hideContextMenu } from './context_menu.js';
import { nodeGuideItems, showNodeGuideMenu } from './guide_links.js';
import { definitionPlace } from './badges.js';
import { LAYOUT_NODE_SEP, LAYOUT_RANK_SEP } from './layout_options.js';
import { startLayout } from './layout.js';
import { freeSpot, freeSpotInside } from './note_place.js';

// ── Constants ─────────────────────────────────────────────────────────────────

const LAYOUT_FIT_PAD     = 30;
const HIGHLIGHT_LIGHT    = '#0055cc';
const HIGHLIGHT_DARK     = '#e8720c';

// ── GraphView class ───────────────────────────────────────────────────────────

export class GraphView {

  // ── Constructor ─────────────────────────────────────────────────────────────

  constructor(container, options) {
    options = options || {};

    if (!options.provider)
      throw new Error('GraphView: options.provider (TraceDataProvider) is required');

    this._provider = options.provider;

    // Worker URLs for layout engines.
    this._dagreWorkerUrl = options.dagreWorkerUrl
      || window.skevu?.dagreWorker
      || new URL('./workers/dagre-worker.js', import.meta.url).href;
    this._elkWorkerUrl   = options.elkWorkerUrl
      || window.skevu?.elkWorker
      || new URL('../static/cytoscape.js-elk-2.3.0/dist/elk.bundled.js', import.meta.url).href;

    // Callbacks.
    this._onEdgeClick     = options.onEdgeClick     || null;
    this._onRenderStart   = options.onRenderStart   || null;
    this._onRenderEnd     = options.onRenderEnd     || null;
    this._onError         = options.onError         || null;
    this._onNodeHover     = options.onNodeHover     || null;
    this._onNodeHoverEnd  = options.onNodeHoverEnd  || null;
    this._onEdgeHover     = options.onEdgeHover     || null;
    this._onEdgeHoverEnd  = options.onEdgeHoverEnd  || null;

    // Settings: always start from defaults so callers that pass a partial object
    // (or {}) still get all keys.  graph.js overwrites this with State.settings
    // after construction to establish the shared reference.
    this.settings = toSettings(options.settings);

    // Appearance.
    this._darkMode = (options.darkMode !== undefined)
      ? options.darkMode
      : document.documentElement.classList.contains('dark-mode');

    // Companion LegendView — set by the caller after both objects are created
    // so mouseover events can highlight the matching legend entry.
    this._legendView = null;

    // Per-instance render state.
    this._cy            = null;
    this._renderSeq     = 0;
    this._currentLayout = null;

    this.notes     = null;   // note_view.js, on a page that has notes
    this._opaqueNodes    = [];  // node IDs at full opacity; others dimmed
    this._lastGraphNodes = [];  // local copy for _resolveVisible parent-map lookup

    // Edge-grouping bookkeeping (reset before each layout pass).
    this._groupedEdgeReps   = new Set();
    this._groupedEdgeHidden = new Set();
    this._bidirEdgeReps     = new Set();

    // Build inner DOM.  The container just needs to be sized; we manage the rest.
    var s = container.style;
    if (!s.position || s.position === 'static') s.position = 'relative';

    this._cyEl = document.createElement('div');
    this._cyEl.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;';
    // what the layout fits the graph to is the size of this element then: the legend and the timeline that come after change it
    this._fit = new FitKeeper(this._cyEl, LAYOUT_FIT_PAD);

    this._overlayEl = document.createElement('div');
    this._overlayEl.className = 'gv-overlay';   // its opaque background is in the style sheets
    this._overlayEl.style.cssText =
      'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;' +
      'z-index:10;opacity:0;';

    container.appendChild(this._cyEl);
    container.appendChild(this._overlayEl);

    // ── Wire provider events ─────────────────────────────────────────────────
    // Use a closure variable to carry the render-sequence value from 'fetchstart'
    // through to 'data', so _renderFromData knows which render it belongs to.
    var self = this;
    var _pendingSeq = 0;

    this._provider.on('fetchstart', function() {
      self._cancelCurrentRender();
      _pendingSeq = self._renderSeq;
      if (self._onRenderStart) self._onRenderStart();
      self._showOverlay();
    });

    this._provider.on('data', function(rawData, minmax) {
      self._renderFromData(rawData, minmax, _pendingSeq);
    });

    this._provider.on('error', function(err) {
      self._hideOverlay();
      if (self._onError) self._onError(err);
      else console.error('[GraphView] render error:', err);
    });

    // Incoming selection from another view — update graph highlight and zoom.
    // Skip when source === 'graph' to avoid echo-back for our own node clicks.
    this._provider.on('select', function(ev) {
      if (ev.source === 'graph') return;
      var ids = ev.allIds && ev.allIds.length > 1 ? ev.allIds : null;
      if (ids) {
        self.selectNodes(ids, { focusId: ev.focusId || ev.nodeId });
      } else {
        self.selectNode(ev.focusId || ev.nodeId, { zoom: true });
      }
    });

    // Clear event — emitted by this GraphView's own background click.  Handled
    // here so the visual state is reset via the same code path as any other
    // initiator that might emit 'clear' in future.
    this._provider.on('clear', function(ev) {
      self.clearSelection();

      // a clear that another trace's viewer made is not told back (skevu.js: 'clear_node')
      if (!window.skevu.relayedClear) window.skevu.vscode?.postMessage({
          type: 'clear_highlight',
          background: !!(ev && ev.background)
      });
    });
  }

  // ── Public API ───────────────────────────────────────────────────────────────

  /**
   * Reset the first-load flag so the next render treats this trace as freshly
   * loaded — enabling auto-expand on small traces, etc.  Call once after each
   * new trace is loaded into the backend.
   */
  resetFirstLoad() {
    this._provider.resetFirstLoad();
  }

  /**
   * Fetch graph data from the backend and render it.
   * Delegates to provider.fetch() which emits 'data' and drives _renderFromData.
   */
  render() {
    return this._provider.fetch();
  }

  /** The live Cytoscape instance, or null before first render. */
  get cy() { return this._cy; }

  /**
   * Public ancestor resolver — maps a node ID to the Cytoscape element that
   * should be highlighted when that node might be inside a collapsed region.
   * Returns the node's own element when visible, the nearest visible enclosing
   * compound otherwise, or an empty collection when nothing is visible.
   * Mirrors the private _resolveVisible used internally.
   */
  resolveVisible(nodeId) { return this._resolveVisible(nodeId); }

  /**
   * Highlight multiple nodes simultaneously and animate-fit to `opts.focusId`
   * (or to the bounding box of all nodes when no focusId is given).
   * Nodes inside collapsed regions are resolved to their visible ancestor.
   * opts: { zoom: bool, focusId: string, source: string }
   */
  selectNodes(nodeIds, opts) {
    if (!this._cy) return;
    opts = opts || {};
    var zoom     = (opts.zoom !== false);
    var self     = this;
    var eles = this._cy.collection();
    (nodeIds || []).forEach(function(id) {
      var ele = self._resolveVisible(id);
      if (ele && ele.length > 0) eles = eles.union(ele);
    });
    highlightSelection(this._cy, eles, this._cy.collection());
    if (zoom && eles.length > 0) {
      var focusEle = opts.focusId ? this._resolveVisible(opts.focusId) : null;
      if (!focusEle || !focusEle.length) focusEle = eles;
      animateFitUnlessInView(this._cy, focusEle, roomAround(this._cy));
    }
  }

  /**
   * Return the data objects of all currently-selected (selected_gutter) nodes.
   * Useful for reading type, persistent_region_id etc. without touching cy directly.
   */
  selectedNodes() {
    if (!this._cy) return [];
    return this._cy.nodes('.selected_gutter').map(function(n) { return n.data(); });
  }

  /**
   * Test whether the live graph contains at least one element matching selector.
   * Returns false when no graph is loaded yet.
   */
  hasElements(selector) {
    return !!(this._cy && this._cy.$(selector).length > 0);
  }

  /** The room around an element that the view is fitted to: an open region is fitted, a node has room around it. */
  _focusPadding(ele) {
    return (ele.data('type') === 'region' && !ele.data('collapsed')) ? ZOOM_FIT_PAD : roomAround(this._cy);
  }

  /** Animate-fit the viewport to a single node, highlighting it. */
  zoomToFit(nodeId) {
    if (!this._cy) return;
    this._cy.nodes().removeClass('selected_gutter');
    var item = this._cy.$id(nodeId);
    if (!item.length) return;
    item.addClass('selected_gutter');
    animateFit(this._cy, item, this._focusPadding(item));
  }

  /** Animate-fit the viewport to a group of nodes. */
  zoomToFitGroup(nodeIds) {
    if (!this._cy) return;
    this._cy.nodes().removeClass('selected_gutter');
    var sel = nodeIds.map(function(id) { return '#' + id; }).join(',');
    var items = this._cy.$(sel);
    items.addClass('selected_gutter');
    animateFit(this._cy, items, ZOOM_FIT_PAD);
  }

  /** The first opaque background up the tree, so a saved image has the theme's. */
  _backgroundColor() {
    for (var el = this._cyEl; el && el.nodeType === 1; el = el.parentElement) {
      var c = getComputedStyle(el).backgroundColor;
      if (c && c !== 'transparent' && !/^rgba\(.*,\s*0\)$/.test(c)) return c;
    }
    return 'white';
  }

  /** Download the current graph as a high-resolution PNG. */
  exportImage(filename) {
    if (!this._cy) return;
    var png64 = this._cy.png({ scale: 4, bg: this._backgroundColor() });
    var a = document.createElement('a');
    a.href     = png64;
    a.download = filename || 'graph.png';
    a.click();
  }

  /**
   * Re-run the layout engine on the existing graph without fetching new data.
   * Useful after the container is resized.
   */
  relayout() {
    if (!this._cy) return;
    var self = this;
    this._renderSeq++;
    var mySeq = this._renderSeq;
    this._showOverlay();
    this._cy.resize();
    var dag_direction = this.settings.get('direction') === 'vertical' ? 'TB' : 'LR';
    var daglayout = {
      directed: true, name: 'dagre',
      nodeSep: LAYOUT_NODE_SEP, rankSep: LAYOUT_RANK_SEP,
      rankDir: dag_direction, nodeDimensionsIncludeLabels: true,
      ranker: 'longest-path', acyclicer: 'greedy', elkOptions: {},
      algorithm: (this.settings.get('graph-mode') == 'dependence-dag') ? 'layered' : 'mrtree',
    };
    this._startLayoutWorker(mySeq, daglayout, function(positions) {
      if (!self._cy) return;
      self._applyLayoutPositions(positions);
      self._cy.once('render', function() {
        if (mySeq === self._renderSeq) self._hideOverlay();
      });
    });
  }

  /**
   * Update dark-mode state.  Call cy.style().update() after this if a graph
   * is already rendered.
   */
  set darkMode(val) {
    this._darkMode = val;
    if (this._cy) this._cy.style().update();
  }
  get darkMode() { return this._darkMode; }

  /** The TreemapView, which draws in the Treemap and Circle Packing modes; `shownIds()` says which nodes it shows. */
  set hierarchyView(v) { this._hierarchyView = v; }
  get hierarchyView() { return this._hierarchyView || null; }

  /** Attach a LegendView so node/edge hover events highlight the matching entry. */
  set legendView(v) { this._legendView = v; }

  /**
   * Abort any in-progress render (fetch + layout worker) without destroying
   * the view.  The current graph remains visible.  Safe to call at any time.
   */
  stop() {
    this._provider.abort();
    this._cancelCurrentRender();
    this._hideOverlay();
  }

  /** Tear down the Cytoscape instance and clean up. */
  destroy() {
    if (this._currentLayout) { try { this._currentLayout.stop(); } catch (e) {} }
    if (this._cy)            { this._cy.destroy(); this._cy = null; }
    this._fit.destroy();
  }

  /**
   * Programmatically highlight a node — for driving the graph from an external
   * view such as a Gantt chart, source pane, or info pane.
   *
   * nodeId:      Graph node UUID.
   * opts.zoom:   Animate-zoom to the node (default true), unless it is clearly in view already (panzoom.js: animateFitUnlessInView).
   * opts.source: Originating view name — if 'graph' the zoom is skipped (the
   *              user already sees it) matching the existing app behaviour.
   */
  selectNode(nodeId, opts) {
    if (!this._cy) return;
    opts = opts || {};
    var zoom = (opts.zoom !== false) && (opts.source !== 'graph');

    var ele = this._resolveVisible(nodeId);
    highlightSelection(this._cy, (ele && ele.length > 0) ? ele : this._cy.collection(), this._cy.collection());
    if (ele && ele.length > 0) {
      if (zoom) {
        animateFitUnlessInView(this._cy, ele, this._focusPadding(ele));
      }
    }
  }

  /**
   * Clear all selection highlights and restore full opacity to all nodes.
   * Call this when an external view deselects or the user navigates away.
   */
  clearSelection() {
    if (!this._cy) return;
    this._cy.nodes().removeClass('selected_gutter');
    this._cy.edges().removeClass('edge-highlighted');
    this._opaqueNodes = [];
    this._cy.style().update();
  }

  /**
   * Dim all nodes except those in `ids`.  Pass an empty array (or call
   * clearSelection) to restore full opacity.  Used by the info pane when
   * showing a container_update node whose live-set is known.
   */
  setOpaqueNodes(ids) {
    this._opaqueNodes = ids || [];
    if (this._cy) this._cy.style().update();
  }

  /**
   * Switch the colour spectrum used for skeleton_call / external node colours.
   * The spectrum value is owned by the provider; this method updates it there
   * and triggers an immediate Cytoscape style update.
   */
  setColorSpectrum(name) {
    this._provider.colorSpectrum = name;
    if (this._cy) this._cy.style().update();
  }

  // ── Notes ──────────────────────────────────────────────────────────────
  // The raw nodes are shared with the provider and the other views, so they are changed in place.

  /**
   * Adds a note to the shown graph without moving anything: where there is room by its node or in its region; a note of the program at `at`
   * (graph coordinates), else in the free part of the view.
   */
  addNote(node, edge, at) {
    var cy = this._cy;
    if (!cy || cy.$id(node.data.id).length) return;
    var by = cy.$id(edge ? edge.data.source : node.data.parent || '');
    if ((edge || node.data.parent) && !by.length) return;
    var view = cy.extent(), free = freeFor(cy), pan = cy.pan(), zoom = cy.zoom();
    if (free) view = { x1: (free.x1 - pan.x) / zoom, y1: (free.y1 - pan.y) / zoom, x2: (free.x2 - pan.x) / zoom, y2: (free.y2 - pan.y) / zoom };
    var box = by.length ? by.boundingBox() : at ? null : view;
    // boxes not to cover: all but the regions that hold it
    var taken = cy.nodes().not(by.ancestors()).not(edge ? cy.collection() : by).not('.layout-phantom').map(function(n) { return n.boundingBox(); });
    var start = by.length ? by.position() : at || { x: (view.x1 + view.x2) / 2, y: (view.y1 + view.y2) / 2 };
    var added = cy.add([{ group: 'nodes', data: Object.assign({}, node.data), position: Object.assign({}, start) }]
      .concat(edge ? [{ group: 'edges', data: Object.assign({}, edge.data) }] : []));
    if (box) {
      var own = added.nodes(), place = edge ? freeSpot : freeSpotInside;
      own.position(place(box, own.boundingBox(), taken, this.settings.get('direction') === 'vertical'));
    }
    this._lastGraphNodes.push(node);
  }

  /** `changes`: { text } or { tint }. */
  setNote(id, changes) {
    var node = this._cy && this._cy.nodes('[note_id="' + id + '"]');
    if (node) node.data(changes);
    if (node && changes.tint) node.incomers('edge').data('tint', changes.tint);
    this._lastGraphNodes.forEach(function(n) { if (n.data.note_id === id) Object.assign(n.data, changes); });
  }

  removeNote(id) {
    if (this._cy) this._cy.nodes('[note_id="' + id + '"]').remove();
    var at = this._lastGraphNodes.findIndex(function(n) { return n.data.note_id === id; });
    if (at >= 0) this._lastGraphNodes.splice(at, 1);
  }

  /** The graph menu's items (view_menu.js) at the window point (x, y). */
  backgroundItems(x, y) {
    var self = this, cy = this._cy, mode = this.settings.get('graph-mode');
    if (!this.notes) return [];
    if (mode === 'circle-packing') return this.notes.items(null, { x: x, y: y }, 'treemap');
    if (!cy || isDagless(mode)) return [];
    var box = cy.container().getBoundingClientRect(), pan = cy.pan(), zoom = cy.zoom();
    var at = { x: (x - box.left - pan.x) / zoom, y: (y - box.top - pan.y) / zoom };
    return [{ label: 'Add Note', onClick: function() { self.notes.add(null, at); } }];
  }

  /** The target of Add Note: { ele }, the highlighted node or null (the program); { why } if none. */
  noteTarget() {
    var mode = this.settings.get('graph-mode'), packing = mode === 'circle-packing';
    if (isDagless(mode) && !packing) return { why: 'The graph is off' };
    if (!this._lastGraphNodes.length) return { why: 'No graph' };
    if (packing) return this.hierarchyView.selection == null ? { ele: null } : { why: 'Use the menu of the circle' };
    var found = this._cy.nodes('.selected_gutter').not('.layout-phantom');
    if (!found.length) return { ele: null };
    if (found.length > 1) return { why: 'Select one node' };
    if (found.data('type') === 'note') return { why: 'A note is selected' };
    // the note would be in it
    return /region$/.test(found.data('type')) && found.data('collapsed') ? { why: 'Expand the region first' } : { ele: found };
  }

  /** The highlighted note, or null unless the graph shows just one. */
  highlightedNote() { return this._highlighted('[type = "note"]'); }

  _highlighted(selector) {
    if (!this._cy || isDagless(this.settings.get('graph-mode'))) return null;
    var found = this._cy.nodes('.selected_gutter' + selector).not('.layout-phantom');
    return found.length === 1 ? found : null;
  }

  /** Highlights a note where the graph shows it. */
  highlightNote(id) {
    var note = this.noteElement(id);
    if (note) highlightSelection(this._cy, note, this._cy.collection());
  }

  /** The node of a note in the shown graph, or null. */
  noteElement(id) {
    if (!this._cy || isDagless(this.settings.get('graph-mode'))) return null;
    var note = this._cy.nodes('[note_id="' + id + '"]');
    return note.length ? note : null;
  }

  /** Highlights a note, and selects the node that it is on in the other views. */
  _selectNote(note) {
    highlightSelection(this._cy, note, this._cy.collection());
    var anchor = note.data('anchor_id');
    if (anchor) this._provider._emit('select', { nodeId: anchor, source: 'graph', focusId: anchor, allIds: [anchor] });
  }

  /**
   * Selects a note as a click does, brings it into view, and calls `done(ele)`. `added`: new, so the view moves only if the note is outside it.
   */
  revealNote(id, done, added) {
    var note = this.noteElement(id);
    if (!note) return;
    this._provider._emit('clear', { background: false });
    this._selectNote(note);
    var box = note.renderedBoundingBox();
    if (added && box.x1 >= 0 && box.y1 >= 0 && box.x2 <= this._cy.width() && box.y2 <= this._cy.height()) done(note);
    else animateFitUnlessInView(this._cy, note.union(note.incomers('node')), roomAround(this._cy), function() { done(note); });
  }

  // ── Read-only data accessors (all delegate to the provider) ──────────────────

  /** Raw node array from the last /graph response. */
  get lastGraphNodes() { return this._provider.lastGraphNodes; }
  /** {mode → {min, max}} normalisation ranges from the last render. */
  get lastMinmax()     { return this._provider.lastMinmax;     }

  // ── Color / normalisation helpers (all delegate to the provider) ─────────────

  _spectrumColor(t) {
    return this._provider.spectrumColor(t);
  }

  _spectrumColorDark(t, factor) {
    return this._provider.spectrumColorDark(t, factor);
  }

  _highlightColor() { return this._darkMode ? HIGHLIGHT_DARK : HIGHLIGHT_LIGHT; }

  /**
   * Normalise a Cytoscape element property to [0, 1] for colour/size style functions.
   * Delegates to provider.normFromEle() which owns the minmax table.
   *
   * key:    settings key (e.g. 'node-color-call', 'node-size-call')
   * ele:    Cytoscape element
   * minmax: {mode → {min, max}} from the current render
   */
  _normProp(key, ele, minmax) {
    return this._provider.normFromEle(key, ele, minmax);
  }

  // ── Render pipeline ──────────────────────────────────────────────────────────

  /**
   * Cancel the current in-progress layout/render without touching the fetch layer.
   * Bumps _renderSeq so any pending rAF callbacks self-discard.
   * Safe to call at any time.
   */
  _cancelCurrentRender() {
    if (this._currentLayout) {
      try { this._currentLayout.stop(); } catch (e) {}
      this._currentLayout = null;
    }
    this._renderSeq++;
  }

  /**
   * Render graph data that was delivered by the provider's 'data' event.
   * mySeq is the render-sequence value captured in the 'fetchstart' handler;
   * if it no longer matches _renderSeq a newer render superseded this one.
   *
   * @param {object} rawData   raw server response (nodes, edges, …)
   * @param {object} minmax    normalisation table built by the provider
   * @param {number} mySeq     sequence guard
   */
  _renderFromData(rawData, minmax, mySeq) {
    if (mySeq !== this._renderSeq) return;   // a newer render has the overlay

    var nodes = rawData.nodes;
    var edges = rawData.edges;

    // Keep a local copy of nodes for _resolveVisible parent-map lookup.
    this._lastGraphNodes = nodes;

    if (isDagless(this.settings.get('graph-mode'))) {   // TreemapView draws, or nothing
      var shown = this._renderStats(rawData, nodes, edges, minmax);
      if (this.hierarchyView) {   // it shows only some of the nodes: only those have badges
        var ids = isHierarchyMode(this.settings.get('graph-mode')) ? this.hierarchyView.shownIds() : new Set(this._provider.lastTimelineNodes.map(function(n) { return n.data.id; }));
        shown.badgeNodes = shown.badgeNodes.filter(function(n) { return ids.has(n.data.id); });
      }
      this._hideOverlay();
      if (this._onRenderEnd) this._onRenderEnd(shown);
      this._provider._emit('renderend', shown);
      this._provider._emit('rendersettled', shown);
      return;
    }
    this._startCytoscapeRender(rawData, nodes, edges, minmax, mySeq);
  }

  /** What the listeners of 'renderend' get. */
  _renderStats(rawData, nodes, edges, minmax) {
    return {
      nodeCount:     nodes.length,
      edgeCount:     edges.length,
      eventCount:    rawData.event_count    || 0,
      snapshotCount: rawData.snapshot_count || 0,
      modelingMs: (rawData.request_time != null && rawData.response_time != null)
        ? Math.round((rawData.response_time - rawData.request_time) * 1000) : null,
      renderingMs:   null,
      timelineNodes: rawData.timeline_nodes || [],
      graphNodes:    nodes,
      badgeNodes:    badgeNodesToShow(rawData.badge_nodes || nodes, this.settings.get('show_regions')),
      lastMinmax:    minmax,
    };
  }

  /**
   * Cytoscape initialisation + layout path.  Called from _renderFromData after
   * the provider delivers data and mySeq is still current.
   */
  _startCytoscapeRender(rawData, nodes, edges, minmax, mySeq) {
    var self = this;

    var dag_direction = this.settings.get('direction') === 'vertical' ? 'TB' : 'LR';
    var daglayout = {
      directed: true, name: 'dagre',
      nodeSep: LAYOUT_NODE_SEP, rankSep: LAYOUT_RANK_SEP,
      rankDir: dag_direction,
      nodeDimensionsIncludeLabels: true,
      ranker: 'longest-path', acyclicer: 'greedy',
      elkOptions: {},
      algorithm: (this.settings.get('graph-mode') == 'dependence-dag') ? 'layered' : 'mrtree',
    };

    var renderStart = Date.now();
    var stats = this._renderStats(rawData, nodes, edges, minmax);

    // Yield one animation frame so the overlay is painted before the
    // synchronous Cytoscape init blocks the thread.
    var gated = false;
    requestAnimationFrame(function start() {
      if (mySeq !== self._renderSeq) return;
      // lets the first load's sliding timeline (index-beta.html) start its animation before this blocks the thread
      if (!gated && typeof document !== 'undefined' && /\benter-timeline\b/.test(document.documentElement.className)) {
        gated = true;
        requestAnimationFrame(function() { requestAnimationFrame(start); });
        return;
      }

      // Destroy the previous instance to release memory and event listeners.
      if (self._cy) self._cy.destroy();
      self._groupedEdgeReps.clear();
      self._groupedEdgeHidden.clear();
      self._bidirEdgeReps.clear();
      self._cyEl.innerHTML = '';

      self._cy = cytoscape({
        container: self._cyEl,
        elements:  edges.concat(nodes),
        ...PAN_ZOOM_OPTIONS,
        style:  self._buildStyle(minmax, rawData),
        layout: { name: 'null' },
      });
      self._fit.attach(self._cy);

      // Mark region nodes as phantoms when region display is off — they stay
      // in the graph for ELK's hierarchical layout but are invisible.
      if (!self.settings.get('show_regions')) {
        self._cy.nodes('[type="region"]').addClass('layout-phantom');
      }

      self._bindCyEvents(rawData, daglayout, mySeq);

      // Second animation frame: Cytoscape has rendered once, style functions
      // have produced valid node sizes — safe to start layout.
      requestAnimationFrame(function() {
        if (mySeq !== self._renderSeq || !self._cy) {
          if (mySeq === self._renderSeq) self._hideOverlay();
          return;
        }
        self._cy.resize();
        self._applyEdgeGrouping();
        self._startLayoutWorker(mySeq, daglayout, function(positions) {
          if (!self._cy) return;
          self._applyLayoutPositions(positions);
          self._cy.once('render', function() {
            if (mySeq !== self._renderSeq) return;
            stats.renderingMs = Date.now() - renderStart;
            // The legend (and the timeline, if still opening) appears now and changes this element's size, which the layout was fitted to.
            if (self._onRenderEnd) self._onRenderEnd(stats);
            // Notify listeners (e.g. SourceCodeView) that the layout and first
            // Cytoscape frame are complete.
            self._provider._emit('renderend', stats);
            // The overlay, with the previous graph's snapshot, stays until the element's size is still: the graph is then fitted to its final size and
            // first seen only then (a fit after the overlay fades would show as a jump).
            self._fit.whenSettled(function() {
              if (mySeq !== self._renderSeq) return;
              // Remove the snapshot canvas before fading the overlay so the
              // new Cytoscape canvas is already visible when the fade begins.
              var snap = self._overlayEl.querySelector('.gv-snap');
              if (snap) snap.remove();
              self._hideOverlay();
              // The graph is fitted to its final size and in view (ui.js: panes slide from here on).
              self._provider._emit('rendersettled', stats);
            });
          });
        });
      });
    });
  }

  // ── Cytoscape style ──────────────────────────────────────────────────────────
  // Returns the style array for cytoscape({style: ...}).  Captures self, minmax,
  // and per-render settings snapshots into closures so style functions always
  // refer to the correct instance state even after settings change.

  _buildStyle(minmax, data) {
    return buildGraphStyle(this, minmax);
  }

  /** The names of the backends or the patterns (`mode`: 'backend' or 'pattern') that the calls in the graph have (LegendView puts them in order). */
  callCategories(mode) {
    var seen = {};
    if (isDagless(this.settings.get('graph-mode'))) {   // no graph: the timeline's calls
      this._provider.lastTimelineNodes.forEach(function(n) {
        var name = mode === 'backend' ? (n.data.type === 'skeleton_call' && n.data.backend) : callCategory(n.data);
        if (name) seen[name] = true;
      });
      return Object.keys(seen);
    }
    if (!this._cy) return [];
    this._cy.nodes('[type="skeleton_call"]').forEach(function(n) {
      var name = mode === 'backend' ? n.data('backend') : basePattern(n.data('pattern'));
      if (name) seen[name] = true;
    });
    return Object.keys(seen);
  }

  // ── Cytoscape event binding ──────────────────────────────────────────────────

  _bindCyEvents(data, daglayout, mySeq) {
    var self = this;
    var cy   = this._cy;

    // ── Background click: broadcast 'clear' to all attached views ───────────
    // a click on a node or an edge reaches this too, before its own handler: `background` says that it was the canvas that was clicked, which also
    // ends a simulation
    cy.on('click', function(event) {
      self._provider._emit('clear', { background: event.target === cy });
    });

    // ── Node click ───────────────────────────────────────────────────────────
    // Selects `ele` in all views; `reveal` ('instance' or 'function') also shows that definition of the call in the source.
    function selectNode(ele, reveal) {
      var nodeId = ele.data('id');

      cy.nodes().removeClass('selected_gutter');
      cy.edges().removeClass('edge-highlighted');
      ele.addClass('selected_gutter');
      ele.connectedEdges().addClass('edge-highlighted');

      // Broadcast via the shared event bus so every attached view
      // (TimelineView, SourceCodeView, …) can update itself.  The 'graph'
      // source tag prevents this GraphView from receiving its own event back.
      self._provider._emit('select', {
        nodeId:  nodeId,
        source:  'graph',
        focusId: nodeId,
        allIds:  [nodeId],
        reveal:  reveal,
      });
    }

    // Shift-click also shows the skeleton instance in the source, alt-click a user function.
    cy.on('click', 'node', function(event) {
      if (event.target.hasClass('layout-phantom')) return;
      // opens the note's window and selects its node in the other views
      if (event.target.data('type') === 'note') {
        self._selectNote(event.target);
        if (self.notes) self.notes.open(event.target);
        return;
      }
      var mouse = event.originalEvent || {};
      selectNode(event.target, mouse.shiftKey ? 'instance' : (mouse.altKey ? 'function' : undefined));
    });

    // ── Region double-click: toggle collapsed/expanded and re-render ─────────
    // In the program tree mode a region is a tree node standing for it: toggling it hides or shows what is below
    cy.on('dblclick', 'node[type="region"], node[type="tree-region"]', function(event) {
      event.stopPropagation();
      if (event.target.hasClass('layout-phantom')) return;
      var pid = event.target.data('persistent_region_id');
      if (!pid || pid === 'region_global') return;
      var collapsed = self._provider.collapsedNodes;
      var collapse = (collapsed[pid] === false);
      // A node that merges loop iterations stands for all of them: they are what is collapsed when iterations are shown one by one
      (event.target.data('persistent_region_ids') || [pid]).forEach(function(id) { collapsed[id] = collapse; });
      self.render();
    });

    // ── Right click: the menu of the node ─────────────────────────────────────
    // Selects `ele` as a click does, for menu items that show the node (opening the menu selects nothing).
    function chooseNode(ele, reveal) {
      self._provider._emit('clear', { background: false });
      selectNode(ele, reveal);
    }
    // Regions, except the program tree's root, have collapse and expand; calls have Show call, Show instance and
    // Show user function. Menus open on press, as on macOS. The browser's menu is suppressed over the graph.
    function noteItems(ele) {
      if (!self.notes) return [];
      var hidden = /region$/.test(ele.data('type')) && ele.data('collapsed');   // the note would be in it
      return [{ label: 'Add Note', disabled: hidden, title: hidden ? 'Expand the region first' : '', onClick: function() { self.notes.add(ele); } }];
    }
    cy.container().addEventListener('contextmenu', function(event) { event.preventDefault(); });
    cy.on('cxttapstart', 'node[type="region"], node[type="tree-region"]', function(event) {
      if (event.target.hasClass('layout-phantom')) return;
      var data = event.target.data(), mouse = event.originalEvent, root = data.persistent_region_id === 'region_global';
      var collapses = root ? [] : [['Collapse Recursive', true, true], ['Expand Recursive', false, true], ['Collapse Once', true, false], ['Expand Once', false, false]];
      var items = collapses.map(function(item) {
        return { label: item[0], onClick: function() { window.setRegionsOf(data, item[1], item[2]); } };
      }).concat(noteItems(event.target), root ? [] : nodeGuideItems(data));
      if (mouse && items.length) showContextMenu(mouse.clientX, mouse.clientY, items);
    });
    cy.on('cxttapstart', 'node[type="skeleton_call"]', function(event) {
      var ele = event.target, mouse = event.originalEvent;
      if (ele.hasClass('layout-phantom') || !mouse) return;
      var reveal = function(which) { return function() { chooseNode(ele, which); }; };
      var buttons = showContextMenu(mouse.clientX, mouse.clientY, [
        { label: 'Show call',          onClick: reveal(undefined) },
        { label: 'Show instance',      onClick: reveal('instance') },
        { label: 'Show user function', onClick: reveal('function') },
      ].concat(noteItems(ele), nodeGuideItems(ele.data())));
      self._provider.fetchNodeData(ele.data('id')).then(function(data) {
        buttons[1].disabled = !definitionPlace(data.definitions, 'instance');
        buttons[2].disabled = !definitionPlace(data.definitions, 'function');
      }).catch(function() {});
    });
    // other nodes: Add Note and user guide links
    cy.on('cxttapstart', 'node', function(event) {
      var ele = event.target, mouse = event.originalEvent;
      if (['region', 'tree-region', 'skeleton_call'].includes(ele.data('type')) || ele.hasClass('layout-phantom') || !mouse) return;
      if (ele.data('type') === 'note') {
        if (self.notes) showContextMenu(mouse.clientX, mouse.clientY, [{ label: 'Delete Note', onClick: function() { self.notes.remove(ele.data('note_id')); } }]);
      } else if (self.notes) {
        showContextMenu(mouse.clientX, mouse.clientY, noteItems(ele).concat(nodeGuideItems(ele.data())));
      } else showNodeGuideMenu(mouse, ele.data());
    });
    cy.on('cxttapstart', function(event) { hideTooltip(); if (event.target === cy) hideContextMenu(); });

    // ── Fusion double-click: the same for a fusion node ──────────────────────
    cy.on('dblclick', 'node[type="fusion"]', function(event) {
      event.stopPropagation();
      var pid = event.target.data('persistent_fusion_id');
      if (!pid) return;
      var collapsed = self._provider.collapsedNodes;
      collapsed[pid] = !collapsed[pid];
      self.render();
    });

    // ── Edge click ───────────────────────────────────────────────────────────
    cy.on('click', 'edge', function(event) {
      event.stopPropagation();
      var ele = event.target;
      var d   = ele.data();

      highlightSelection(cy, cy.collection(), ele);

      // If this is a grouped representative, also highlight all group members.
      if (self._groupedEdgeReps.has(ele.id())) {
        cy.edges().each(function(e) {
          var ed = e.data();
          if (ed.source === d.source && ed.target === d.target &&
              (ed.type || '') === (d.type || '') &&
              (ed.access_mode || '') === (d.access_mode || '')) {
            e.addClass('edge-highlighted');
          }
        });
      }

      if (self._onEdgeClick) self._onEdgeClick(d, cy);
    });

    // ── Scroll / pinch-zoom (trackpad / touch): shared with the designer ─────
    if (this._unbindPanZoom) this._unbindPanZoom();            // the element stays when the graph is made again: its listeners of the old graph go
    this._unbindPanZoom = bindPanZoom(cy, this._cyEl);

    // ── Hover tooltip + border highlight + legend highlight (graph_interaction.js, tooltip.js) ────
    if (this._unbindHover) this._unbindHover();
    this._unbindHover = bindHover(cy, this._cyEl, {
      over: function(target, event) {
        var content = target.isNode() ? nodeTooltipText(target.data()) : edgeTooltipText(target.data());
        if (content) showTooltip(content, event.originalEvent.clientX, event.originalEvent.clientY);
        if (self._legendView) self._legendView.highlightFor(target);
        if (target.isNode()) {
          if (self._onNodeHover) self._onNodeHover(target.data('id'));
        } else {
          if (self._onEdgeHover) self._onEdgeHover(target.data('source'), target.data('target'));
        }
      },
      move: function(event) { positionTooltip(event.originalEvent.clientX, event.originalEvent.clientY); },
      out: function(target) {
        hideTooltip();
        if (self._legendView) self._legendView.clearHighlight();
        if (target.isNode()) {
          if (self._onNodeHoverEnd) self._onNodeHoverEnd(target.data('id'));
        } else {
          if (self._onEdgeHoverEnd) self._onEdgeHoverEnd(target.data('source'), target.data('target'));
        }
      },
      reset: hideTooltip,
      leave: function() {
        hideTooltip();
        if (self._legendView) self._legendView.clearHighlight();
        if (self._onNodeHoverEnd)  self._onNodeHoverEnd(null);
        if (self._onEdgeHoverEnd)  self._onEdgeHoverEnd(null, null);
      },
    });
  }

  // ── Visible-node resolution ──────────────────────────────────────────────────

  /**
   * Return the Cytoscape collection for nodeId.  If the node is hidden inside
   * a collapsed compound region, walk up the parent chain (using the last raw
   * graph data) until a visible ancestor is found.  Returns an empty collection
   * if no visible target exists.
   */
  _resolveVisible(nodeId) {
    if (!this._cy) return null;
    var el = this._cy.$id(nodeId);
    if (el.length > 0) return el;
    // Build a quick id→parent map from the stored raw node data.
    var parentMap = {};
    this._lastGraphNodes.forEach(function(n) {
      if (n.data && n.data.id && n.data.parent)
        parentMap[n.data.id] = n.data.parent;
    });
    var cur = parentMap[nodeId];
    while (cur) {
      var ancestor = this._cy.$id(cur);
      if (ancestor.length > 0) return ancestor;
      cur = parentMap[cur];
    }
    return this._cy.collection();
  }

  // ── Edge grouping ────────────────────────────────────────────────────────────

  _applyEdgeGrouping() {
    var cy = this._cy;
    if (!cy) return;

    // Reset previous pass.
    cy.edges().each(e => {
      if (this._groupedEdgeHidden.has(e.id())) e.removeClass('grouped-hidden');
      if (this._groupedEdgeReps.has(e.id())) {
        var orig = e.scratch('_origLabel');
        if (orig !== undefined) e.data('label', orig);
      }
      if (this._bidirEdgeReps.has(e.id())) e.removeClass('edge-bidir');
    });
    this._groupedEdgeReps.clear();
    this._groupedEdgeHidden.clear();
    this._bidirEdgeReps.clear();

    // Group parallel edges (same source, target, type, access_mode).
    var groups = {};
    cy.edges().each(function(e) {
      if (!e.source().visible() || !e.target().visible()) return;
      var d   = e.data();
      var key = d.source + '\x00' + d.target + '\x00' + (d.type || '') + '\x00' + (d.access_mode || '');
      (groups[key] = groups[key] || []).push(e);
    });

    var reps   = this._groupedEdgeReps;
    var hidden = this._groupedEdgeHidden;
    Object.keys(groups).forEach(function(key) {
      var grp = groups[key];
      if (grp.length < 2) return;
      var rep = grp.find(function(e) { return e.data('is_critical_path'); }) || grp[0];
      if (rep.scratch('_origLabel') === undefined)
        rep.scratch('_origLabel', rep.data('label') !== undefined ? rep.data('label') : '');
      rep.data('label', '×' + grp.length);
      reps.add(rep.id());
      grp.forEach(function(e) {
        if (e.id() !== rep.id()) { e.addClass('grouped-hidden'); hidden.add(e.id()); }
      });
    });

    // Bidirectional pass: merge (A→B) and (B→A) into one double-headed edge.
    var bidirs = this._bidirEdgeReps;
    Object.keys(groups).forEach(function(key) {
      var parts  = key.split('\x00');
      if (parts[2] === 'virtual-alias' || parts[2] === 'prng-dep' || parts[2] === 'setup-dep') return;
      var revKey = parts[1] + '\x00' + parts[0] + '\x00' + parts[2] + '\x00' + parts[3];
      if (key >= revKey || !groups[revKey]) return;
      var fwdGrp = groups[key];
      var fwdRep = fwdGrp.find(function(e) { return reps.has(e.id()); }) || fwdGrp[0];
      groups[revKey].forEach(function(e) {
        if (!e.hasClass('grouped-hidden')) { e.addClass('grouped-hidden'); hidden.add(e.id()); }
      });
      fwdRep.addClass('edge-bidir');
      bidirs.add(fwdRep.id());
    });
  }

  // ── Layout workers ────────────────────────────────────────────────────────────
  // Self-contained: spacing constants are defined locally above.

  // layout.js, shared with the designer: ELK for graphs with regions, else dagre in a worker
  _startLayoutWorker(layoutSeq, layoutOpts, onPositions) {
    var self = this;
    var layout = startLayout(this._cy, layoutOpts, { dagre: this._dagreWorkerUrl, elk: this._elkWorkerUrl }, this._provider.allRegionPids.length > 0);
    this._currentLayout = { stop: layout.stop };
    layout.promise.then(function(positions) {
      self._currentLayout = null;
      if (layoutSeq === self._renderSeq) onPositions(positions);
    }, function(err) {
      self._currentLayout = null;
      self._layoutFailed(layoutSeq, layoutOpts, onPositions, String(err && err.message || err));
    });
  }

  // The layout algorithm failed (a graph with a very long chain of dependences can overflow the stack of its recursion, and a worker has
  // little of it): the graph is drawn in a simple layout instead of not at all, which a render that is waiting for the layout would never be.
  _layoutFailed(layoutSeq, layoutOpts, onPositions, reason) {
    console.error('[GraphView] ' + reason + ' (the nodes are placed in rows by their depth instead)');
    if (layoutSeq !== this._renderSeq || !this._cy) return;
    onPositions(this._layerPositions(layoutOpts));
  }

  // The nodes in rows by their depth in the dependence graph (a row for each level, the nodes of a level side by side)
  _layerPositions(layoutOpts) {
    var rows = {}, positions = {};
    var vertical = layoutOpts.rankDir !== 'LR';
    this._cy.nodes().not(':parent').forEach(function(n) {
      var depth  = n.data('dag_depth') || 0;
      var index  = rows[depth] = (rows[depth] || 0) + 1;
      var along  = depth * (LAYOUT_RANK_SEP + 40);            // room for the height of a node, and the distance
      var across = (index - 1) * (LAYOUT_NODE_SEP + 100);
      positions[n.id()] = vertical ? { x: across, y: along } : { x: along, y: across };
    });
    return positions;
  }

  _applyLayoutPositions(positions) {
    this._cy.nodes().not(':parent').positions(function(n) {
      return positions[n.id()] || n.position();
    });
    this._fit.fit();
  }

  // ── Overlay (loading transition) ─────────────────────────────────────────────

  _showOverlay() {
    // Capture the current Cytoscape canvas layers into a static snapshot image
    // so the user sees the old graph while the new one is being built and laid out.
    // If there is no previous graph (first render) we just show the blank overlay.
    if (this._cy) {
      var first = this._cyEl.querySelector('canvas');
      if (first && first.width > 0 && first.height > 0) {
        // Remove any leftover snapshot from a previous render cycle.
        var prev = this._overlayEl.querySelector('.gv-snap');
        if (prev) prev.remove();

        var snap = document.createElement('canvas');
        snap.className = 'gv-snap';
        snap.width  = first.width;
        snap.height = first.height;
        snap.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;';
        var ctx = snap.getContext('2d');
        this._cyEl.querySelectorAll('canvas').forEach(function(c) {
          try { ctx.drawImage(c, 0, 0); } catch (e) {}
        });
        this._overlayEl.appendChild(snap);
      }
    }
    this._overlayEl.style.opacity      = '1';
    this._overlayEl.style.pointerEvents = 'all';
  }

  _hideOverlay() {
    // The snapshot canvas is removed by the caller (inside cy.once('render'))
    // before this is called, so the new Cytoscape canvas is already visible
    // underneath when the overlay fades out — no flash.
    this._overlayEl.style.opacity      = '0';
    this._overlayEl.style.pointerEvents = 'none';
  }
}

// ── Module-level pure utilities ───────────────────────────────────────────────

