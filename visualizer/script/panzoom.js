// panzoom.js — panning and zooming of the SkeVU graph (shared by GraphView and the designer): wheel and pinch, and smooth pan and zoom to a node,
// region or group.
//
// Events are read as they say what is meant, with no device detection:
//  * a plain wheel or a two-finger trackpad swipe pans (Shift: sideways); with View > Scroll Behaviour > Zoom (`setWheelZooms`) a plain wheel zooms
//    and Shift pans;
//  * Ctrl or Cmd with the wheel zooms around the pointer. Chromium and Firefox (so also an editor's webview) report a trackpad pinch the same way:
//    a wheel event with ctrlKey;
//  * Safari reports a pinch as gesturestart / gesturechange, which zoom around the pointer; the wheel is ignored meanwhile.
// Cytoscape's own wheel zoom is off. Use `PAN_ZOOM_OPTIONS` in cytoscape({...}) and `bindPanZoom(cy, element)` for the element's events.

import { cutFree } from './free_cut.js';

/** Options for cytoscape(): wheel zoom off (the wheel pans), zoom range, touch zoom. */
export const PAN_ZOOM_OPTIONS = { wheelSensitivity: 0.0, minZoom: 0.01, maxZoom: 5, userZoomingEnabled: true };

/** From this many visible nodes and edges, a stored image of the graph is drawn while the view moves, instead of the elements. */
export const TEXTURE_MIN_OBJECTS = 2000;
/** The graph is drawn sharp again this long after the last movement of the view. */
const SETTLE_MS = 150;
const settling = new Map();   // cy → timer of a movement under way

function chooseTexture(cy) {
  cy.renderer().textureOnViewport = cy.elements(':visible').length >= TEXTURE_MIN_OBJECTS;
}

/** Marks the view as moving, for our own wheel, pinch and animation, with the flag that Cytoscape's wheel handler sets. */
export function viewMoving(cy, ms = SETTLE_MS) {
  if (cy.destroyed()) return;
  var r = cy.renderer();
  if (!settling.has(cy)) chooseTexture(cy);
  r.data.wheelZooming = r.textureOnViewport;
  clearTimeout(settling.get(cy));
  settling.set(cy, setTimeout(function() {
    settling.delete(cy);
    if (cy.destroyed()) return;
    if (r.data.wheelZooming) {
      r.data.wheelZooming = false;
      r.redrawHint('eles', true);
      r.redraw();
    }
  }, ms));
}

/** Pan per wheel unit; the sign makes it follow the fingers. */
const PAN_SPEED = -1.5;
/** A Safari pinch zooms by the gesture scale to this power. */
const PINCH_EXPONENT = 1.2;
/** A wheel event zooms by e to the power of this per unit (pixel); a Chromium pinch gives a few units per event (d3-zoom's rate). */
const WHEEL_ZOOM_RATE = 0.02;
/** Cap on the units one wheel event zooms by: a mouse notch is 100 or more, which would jump by a factor of 7 or more. */
const WHEEL_ZOOM_MAX_DELTA = 12;

/** A wheel delta in pixels: a mouse wheel may report lines (Firefox) or pages. */
export function wheelPixels(delta, deltaMode, pageSize) {
  return deltaMode === 1 ? delta * 16 : deltaMode === 2 ? delta * (pageSize || 600) : delta;
}

/** The zoom factor of a Ctrl/Cmd wheel event (or Chromium trackpad pinch): above 1 for a turn away from the user. */
export function wheelZoomFactor(deltaY, deltaMode, pageSize) {
  var d = Math.max(-WHEEL_ZOOM_MAX_DELTA, Math.min(WHEEL_ZOOM_MAX_DELTA, wheelPixels(deltaY, deltaMode, pageSize)));
  return Math.exp(-d * WHEEL_ZOOM_RATE);
}

/** The pan of a wheel event in graph pixels: { x, y }. Shift makes a vertical-only wheel pan sideways. */
export function wheelPan(event, pageSize) {
  var dx = wheelPixels(event.deltaX, event.deltaMode, pageSize), dy = wheelPixels(event.deltaY, event.deltaMode, pageSize);
  if (event.shiftKey && dx === 0) { dx = dy; dy = 0; }
  return { x: dx * PAN_SPEED, y: dy * PAN_SPEED };
}

var wheelZooms = false;

/** Whether a plain wheel zooms instead of panning (for mice; a trackpad swipe is a wheel event too). Ctrl and Cmd zoom either way. */
export function setWheelZooms(on) { wheelZooms = !!on; }

/** What a wheel event does: 'zoom' or 'pan'. */
export function wheelAction(event) {
  return (event.ctrlKey || event.metaKey || (wheelZooms && !event.shiftKey)) ? 'zoom' : 'pan';
}

/** Pans and zooms `cy` from the events of `el`. Returns a function that removes the listeners. */
export function bindPanZoom(cy, el) {
  var baseZoom = 1, zooming = false;

  function onWheel(event) {
    event.preventDefault();
    if (zooming) return;                          // during a Safari pinch the gesture zooms; its wheel events do not pan
    var rect = el.getBoundingClientRect();
    viewMoving(cy);
    if (wheelAction(event) === 'zoom') {
      cy.zoom({
        level: cy.zoom() * wheelZoomFactor(event.deltaY, event.deltaMode, rect.height),
        renderedPosition: { x: event.clientX - rect.left, y: event.clientY - rect.top },
      });
    } else {
      cy.panBy(wheelPan(event, rect.height));
    }
  }
  function onGestureStart()  { baseZoom = cy.zoom(); zooming = true; }
  function onGestureEnd()    { zooming = false; }
  function onGestureChange(e) {
    var rect = e.target.getBoundingClientRect();
    viewMoving(cy);
    cy.zoom({
      level: Math.pow(e.scale, PINCH_EXPONENT) * baseZoom,
      renderedPosition: { x: e.clientX - rect.left, y: e.clientY - rect.top },
    });
  }

  // Cytoscape's drag-pan reads the choice
  function onTapStart() { if (!settling.has(cy)) chooseTexture(cy); }
  cy.on('tapstart', onTapStart);
  el.addEventListener('wheel', onWheel, { passive: false });
  el.addEventListener('gesturestart', onGestureStart);
  el.addEventListener('gestureend', onGestureEnd);
  el.addEventListener('gesturechange', onGestureChange);
  return function unbind() {
    cy.off('tapstart', onTapStart);
    el.removeEventListener('wheel', onWheel);
    el.removeEventListener('gesturestart', onGestureStart);
    el.removeEventListener('gestureend', onGestureEnd);
    el.removeEventListener('gesturechange', onGestureChange);
  };
}

// ── Panning and zooming to nodes ─────────────────────────────────────────────

export const ANIM_ZOOM_MS      = 400;
export const ZOOM_FIT_PAD      = 40;
export const ZOOM_NODE_DIVISOR = 2.3;      // a node gets 1/this of the view as room

/**
 * The room around a single node when the view is fitted to it: a fraction of the shorter side of the view (the height alone would leave a narrow
 * view no width for the node, and the zoom would drop to its minimum).
 */
export function roomAround(cy) {
  // the view is what the floating views leave free (beta page), not the whole element: with the whole, the room could be more than the view has
  var free = freeFor(cy);
  return (free ? Math.min(free.x2 - free.x1, free.y2 - free.y1) : Math.min(cy.width(), cy.height())) / ZOOM_NODE_DIVISOR;
}

/**
 /**
  * Pans and zooms smoothly so that `eles` fill the view with `padding`. A new request replaces one under way and continues from the current view
  * (Cytoscape would queue it, stacking requests when stepping through a large graph). `done` is called at the end of it.
  */
export function animateFit(cy, eles, padding, done) {
  cy.stop(true);
  viewMoving(cy, ANIM_ZOOM_MS + SETTLE_MS);
  var target = fitInto(cy, eles, padding, freeFor(cy));
  var timing = { duration: ANIM_ZOOM_MS, complete: done };
  if (target) cy.animate({ zoom: target.zoom, pan: target.pan }, timing);
  else cy.animate({ fit: { eles: eles, padding: padding } }, timing);
}

/** The floating views of index.html that lie over the graph; the graph is fitted to what they leave free. */
export const FLOATING_IDS = ['menubar', 'right_pane', 'gantt-pane', 'legend'];
const FLOAT_GAP_PX = 10;
const COVERING_IDS = ['right_pane', 'gantt-pane', 'legend', 'legend-box', 'info_window', 'playback-box', 'treemap-box', 'guide-box', 'generator-box', 'summary-box'];

let held = null;   // id → bounds

function liveBounds(id) {
  var e = document.getElementById(id);
  var b = e && e.getBoundingClientRect();
  return b && b.width > 0 && b.height > 0 ? b : null;
}

/**
 * While a pane fills the window and hides the graph (pane_fill.js), the views under it count as where they were, so that neither the fit nor the
 * docked views move.
 */
export function holdViews(on) {
  held = on ? new Map(COVERING_IDS.map(function(id) { return [id, liveBounds(id)]; })) : null;
}

/**
 * The part of the graph element that no floating view covers, in element px ({ x1, y1, x2, y2 }); null where the views do not float over the
 * graph. The source browser takes the right side, the timeline the bottom; the menu bar, legend and other docked views what free_cut.js gives
 * them (not the legend if `withLegend` is false: the area it docks in). `shape()`: the { w, h } of what is to be shown.
 */
export function freeRect(el, withLegend, shape) {
  if (!el || typeof document === 'undefined' || document.documentElement.dataset.profile !== 'beta') return null;
  var box = el.getBoundingClientRect();
  var rect = { x1: 0, y1: 0, x2: box.width, y2: box.height };
  function bounds(id) { return held && held.has(id) ? held.get(id) : liveBounds(id); }
  var menu = bounds('menubar'), right = bounds('right_pane'), gantt = bounds('gantt-pane'), legend = bounds('legend');
  if (right) rect.x2 = Math.min(rect.x2, right.left - box.left - FLOAT_GAP_PX);
  if (gantt) rect.y2 = Math.min(rect.y2, gantt.top - box.top - FLOAT_GAP_PX);
  function cut(view, dock) {
    rect = cutFree(rect, { x1: view.left - box.left, y1: view.top - box.top, x2: view.right - box.left, y2: view.bottom - box.top }, dock, FLOAT_GAP_PX, shape?.());
  }
  if (withLegend !== false) {
    // the legend in its own place takes what a view docked at the bottom left does
    if (legend && !document.getElementById('legend-box')?.classList.contains('floating')) cut(legend, 'corner:bl');
    // the legend and the other views docked in a corner or on an edge; one that floats freely may cover the graph
    for (var id of ['legend-box', 'info_window', 'playback-box', 'treemap-box', 'guide-box', 'generator-box', 'summary-box']) {
      // nor does one that fills the page for the moment
      var view = bounds(id), dock = view && !document.getElementById(id).classList.contains('filled') && document.getElementById(id).dataset.dock;
      if (dock) cut(view, dock);
    }
    // the menu bar takes what a view docked at the top left does; last, as the views beside it may have taken the top already
    if (menu) cut(menu, 'corner:tl');
  }
  return rect.x2 - rect.x1 > 50 && rect.y2 - rect.y1 > 50 ? rect : null;
}

/** The free area, by the whole graph's shape also for a part of it, so that fits and visibility tests agree. */
export function freeFor(cy, el) {
  return freeRect(el || cy.container && cy.container(), true, function() { return cy.elements().boundingBox(); });
}

/** Zoom and pan that fit `eles` into `rect` with `padding` around them as Cytoscape's fit would; undefined without a rect or elements. */
export function fitInto(cy, eles, padding, rect) {
  if (!rect) return undefined;
  var bb = (eles || cy.elements()).boundingBox();
  if (!(bb.w > 0) || !(bb.h > 0)) return undefined;
  var w = rect.x2 - rect.x1, h = rect.y2 - rect.y1;
  padding = Math.min(padding, 0.45 * Math.min(w, h));   // the view keeps room for what is fitted
  var zoom = Math.min((w - 2 * padding) / bb.w, (h - 2 * padding) / bb.h);
  zoom = Math.max(cy.minZoom(), Math.min(cy.maxZoom(), zoom));
  return { zoom: zoom, pan: { x: rect.x1 + (w - bb.w * zoom) / 2 - bb.x1 * zoom, y: rect.y1 + (h - bb.h * zoom) / 2 - bb.y1 * zoom } };
}

/**
 * Margin in px from each edge that something must be inside to be clearly in view. It must be smaller than the padding a fitted graph leaves at the
 * edges (Reset View and each layout: LAYOUT_FIT_PAD, 30 px in GraphView), or the first and last nodes of a just-fitted graph would not count as in
 * view and a highlight would move it. The margin is for what is half behind an edge, not for what is near one.
 */
export const VIEW_MARGIN_PX = 16;
/** Too small to recognize: its longer side is under this fraction of the view's shorter side, or under VISIBLE_MIN_PX. */
export const VISIBLE_MIN_FRACTION = 0.03;
export const VISIBLE_MIN_PX       = 28;

/**
 * Whether something is clearly in view: wholly inside it (VIEW_MARGIN_PX from the edges) and not too small. `box` is { x1, y1, x2, y2 } in view
 * pixels; `view` is { width, height } and, if it is a part of the element, { x, y } of its corner.
 */
export function isClearlyInView(box, view) {
  var shorter = Math.min(view.width, view.height);
  var margin  = VIEW_MARGIN_PX;
  var minSize = Math.max(VISIBLE_MIN_PX, VISIBLE_MIN_FRACTION * shorter);
  var x0 = view.x || 0, y0 = view.y || 0;
  if (box.x1 < x0 + margin || box.y1 < y0 + margin || box.x2 > x0 + view.width - margin || box.y2 > y0 + view.height - margin) return false;
  return Math.max(box.x2 - box.x1, box.y2 - box.y1) >= minSize;
}

/**
 * Shows a highlight from another view with animateFit, unless it is clearly in view already (the view stays still rather than move for what the eye
 * already has). Returns whether the view moves; `done` is called when it is in view.
 */
export function animateFitUnlessInView(cy, eles, padding, done) {
  var b = eles.renderedBoundingBox({ includeLabels: false, includeOverlays: false });
  var free = freeFor(cy);
  var view = free ? { x: free.x1, y: free.y1, width: free.x2 - free.x1, height: free.y2 - free.y1 } : { width: cy.width(), height: cy.height() };
  if (isClearlyInView(b, view)) { if (done) done(); return false; }
  animateFit(cy, eles, padding, done);
  return true;
}

// ── Keeping the graph fitted ─────────────────────────────────────────────────

/** Calls `callback` when the size of `el` changes (before the next paint); returns a function that stops it. Nothing happens without ResizeObserver. */
function observeSize(el, callback) {
  if (typeof ResizeObserver === 'undefined') return function() {};
  var observer = new ResizeObserver(callback);
  observer.observe(el);
  return function() { observer.disconnect(); };
}

/** How long the element's size must be still before the graph is fitted to it again. */
export const FIT_SETTLE_MS = 120;

/** whenSettled: the size must have been still this long; the wait is at most FIT_WAIT_MAX_MS. */
export const FIT_QUIET_MS    = 50;
export const FIT_WAIT_MAX_MS = 800;

/**
 * Keeps the graph fitted in its element while the view is the fitted one. `fit()` fits the graph (Reset View, each layout) and records that the view is
 * the fitted one; any other pan or zoom (the user, a highlight) clears that. When the element changes size (the legend and timeline drawn after a
 * layout, a dragged pane, the window), Cytoscape is told and the graph is fitted again if the view is still the fitted one; otherwise it stays fitted
 * to the old size and clips when the element shrinks.
 * This waits until the size has been still for FIT_SETTLE_MS instead of reacting to each change: a dragged pane changes it on every pointer move, and
 * a Cytoscape resize (its canvas is recreated) plus a fit for each would flicker.
 */
export class FitKeeper {
  /** `observe(el, callback)` is for tests: calls the callback when the size of `el` changes and returns a function that stops it. */
  constructor(el, padding, observe) {
    this._el      = el;
    this._padding = padding;
    this._timer   = null;
    this._changedAt = 0;
    this._waiting = 0;       // the number of whenSettled that wait (destroy ends them)
    this._cy      = null;
    this._fitted  = false;
    this._moving  = false;   // fit() or resize() is what moves the view just now
    var watch = observe || observeSize, onResize = this._onResize.bind(this);
    var stops = [watch(el, onResize)];
    // the floating views change what is free without changing the size of the element
    if (typeof document !== 'undefined' && document.documentElement.dataset.profile === 'beta')
      for (var id of FLOATING_IDS) { var view = document.getElementById(id); if (view) stops.push(watch(view, onResize)); }
    this._stop    = function() { stops.forEach(function(stop) { stop(); }); };
  }

  /** For the new graph of each render: its view is not the fitted one until fit() runs. */
  attach(cy) {
    var self = this;
    this._cy = cy;
    this._fitted = false;
    cy.on('viewport', function() { if (!self._moving) self._fitted = false; });
  }

  /** Fits the graph with the padding and keeps it fitted until something else moves the view. */
  fit() {
    if (!this._cy) return;
    this._moving = true;
    try {
      var target = fitInto(this._cy, undefined, this._padding, freeFor(this._cy, this._el));
      if (target) this._cy.viewport({ zoom: target.zoom, pan: target.pan });
      else this._cy.fit(undefined, this._padding);
    } finally { this._moving = false; }
    this._fitted = true;
  }

  /** The element's size changed: wait until it is still; a further change restarts the wait. */
  _onResize() {
    this._changedAt = Date.now();
    clearTimeout(this._timer);
    this._timer = setTimeout(this._settle.bind(this), FIT_SETTLE_MS);
  }

  /**
   * Calls `callback` once the element has kept its size for FIT_QUIET_MS (the panes a render brings in, the legend and timeline, are in place), or
   * FIT_WAIT_MAX_MS after the call, whichever comes first, with Cytoscape told of the size and the graph fitted to it immediately (the ordinary
   * refit's wait is for a size that keeps changing). The graph can stay hidden until then, so that nobody sees it fitted to a size that does not last.
   */
  whenSettled(callback) {
    var self = this, start = Date.now();
    this._waiting++;
    function check() {
      if (!self._waiting) return;
      var now = Date.now();
      if (now - Math.max(self._changedAt, start) >= FIT_QUIET_MS || now - start >= FIT_WAIT_MAX_MS) {
        self._waiting--;
        clearTimeout(self._timer);
        self._settle();
        callback();
      } else {
        setTimeout(check, 16);
      }
    }
    setTimeout(check, FIT_QUIET_MS);
  }

  _settle() {
    this._timer = null;
    if (!this._cy) return;
    this._moving = true;
    try { this._cy.resize(); } finally { this._moving = false; }
    if (this._fitted) this.fit();
  }

  destroy() {
    this._stop();
    clearTimeout(this._timer);
    this._timer = null;
    this._waiting = 0;
    this._cy = null;
  }
}
