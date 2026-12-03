'use strict';

// TimelineView.js — the timeline pane: the calls, transfers, builds, communication and events of the trace on a time axis.
//
// The model is timeline/model.js, the drawing timeline/draw.js. The content is as wide as the zoom says, in a native scroller (system scrolling and
// inertia), but only a window of it is drawn: OVERSPILL viewports to each side of the visible one, drawn again when the viewport nears its edge.
// What does not depend on the scroll is in layers that stay in the viewport, so that a fast scroll does not blank them.
//
//   .tl-body                   the size of the content
//     .tl-rows                 stripes of the rows; viewport-wide, fixed
//     svg.tl-labels            label column; stays at the left, over the stripes
//     .tl-sticky               labels of bars that start before the plot; viewport-wide, fixed
//     .tl-beyond               after the end of the trace
//     svg.tl-plot              the window: the items; the grid is its background
//     .tl-axis                 stays at the bottom; content-wide, no background; one grid cell that its children share
//       .tl-axis-bg            background and baseline; viewport-wide, fixed
//       svg.tl-axis-svg        the window: tick times; the marks are its background
//       .tl-corner             over the window, stays at the left

import { timelineNodesToShow } from './badges.js';
import { callCategory } from './categories.js';
import { reachedAt, timelineShown } from './build_state.js';
import { showNodeGuideMenu } from './guide_links.js';
import { buildTimeline, itemOfNode, stackRows, fitRowHeight, forEachItemIn, tooltip as itemTooltip } from './timeline/model.js';
import { showTooltip, hideTooltip, positionTooltip, moveTooltip } from './tooltip.js';
import { memoryAt, memoryReading, memoryReadings } from './timeline/memory.js';
import { makeView, memoryY, drawLabels, drawPlot, drawAxis, tickStepPx, scaleToFit, labelColor, barBox } from './timeline/draw.js';
import { METRICS as M, palette } from './timeline/style.js';
import { formatDuration } from './timeline/axis.js';
import { Cursors } from './timeline/cursors.js';
import { ZoomBar, MIN_SCALE, MAX_SCALE } from './timeline/zoombar.js';
import { notesByNode } from './graph_style.js';
import { releaseVelocity, decayVelocity, isMoving } from './timeline/fling.js';

/** Viewports drawn beyond the visible one, at each side. */
const OVERSPILL = 2;
/** The window is drawn again, when idle, once the viewport is within this many viewports of its edge. */
const REDRAW_WITHIN = 1;
const IDLE_REDRAW_MS = 120;
const PINCH_SENSITIVITY = 0.08;   // ctrl+wheel: log of the scale per px of delta
const PINCH_DAMPING = 0.6;        // factor on the log of the scale of a pinch (wheel and touch)
const WHEEL_SENSITIVITY = 0.0025; // a plain wheel that zooms: log of the scale per px of delta (a notch of 100 px is a factor of 1.28)
const WHEEL_LINE_PX = 33;         // a wheel that reports lines (Firefox): three lines are a notch
const PIN_MS = 600;               // a bar that a gesture started on is kept this long after its last event
const MIN_CONTENT_W = 200;
const MIN_SPAN_US = 10;           // µs: the plot shows at least this much time
const DRAG_THRESHOLD = 4;         // px that a press moves before it is a drag and not a click
const MIN_RANGE_DRAG = 8;         // least width of a range that zooms, px
const FLING_SAMPLES = 8;          // last scroll positions of a drag, for the release speed
const FLING_MAX_DT = 50;          // ms: longest frame step
const FLING_BOUND_PX = 1.5;       // px: a scroll short of the target by more than this has reached the end
const MIN_PANE_H = 100;           // the zoom strip needs room
const MAX_PANE_WINDOW = 0.8;      // of the window height: the tallest pane the user can set
const MAX_PANE_FRACTION = 0.45;   // of the window height, at least MAX_PANE_FLOOR; a taller timeline scrolls
const MAX_PANE_FLOOR = 160;
const FAR_JUMP_VIEWPORTS = 3;     // viewports: a scroll to a bar farther away is not animated

let scrollLimit = null;
/** The widest content that the browser scrolls (it differs: 2^24 px in Chromium), measured once. */
function maxContentPx() {
  if (typeof document === 'undefined') return Infinity;
  if (scrollLimit === null) {
    const box = document.createElement('div'), inner = document.createElement('div');
    box.style.cssText = 'position:absolute;visibility:hidden;width:10px;height:10px;overflow:scroll';
    inner.style.cssText = 'width:1e9px;height:1px';
    box.appendChild(inner);
    document.body.appendChild(box);
    scrollLimit = box.scrollWidth * 0.95;
    box.remove();
  }
  return scrollLimit;
}

const svgEl = (cls) => { const e = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); e.setAttribute('class', cls); return e; };
const isDark = () => document.documentElement.classList.contains('dark-mode');
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class TimelineView {

  /**
   * @param {Element}  containerEl         The scroller (#gantt-svg-container).
   * @param {object}   [options]
   * @param {Element}  [options.paneEl]    The flex pane; its height is set to fit the timeline.
   * @param {Element}  [options.zoomEl]    Where the zoom strip goes.
   * @param {Element}  [options.resizerEl] The bar above the pane; it is hidden while the pane has no height.
   * @param {number}   [options.initialHeight=0] The height that the user chose, px; 0: the pane fits the trace.
   * @param {Function} [options.room]     () → the most that the page has room for, px.
   * @param {Element}  [options.countEl]   Gets the number of bars.
   * @param {number}   [options.initialScale=1]
   * @param {boolean}  [options.initialOpen=true]
   * @param {Function} [options.onPaneToggle]     After open and close.
   * @param {Function} [options.onSettingsChange] After a change that is saved with the settings.
   * @param {Function} [options.onScaleChange]    (scale) after the user zooms.
   * @param {Function} [options.onSimBarClick]    (nodeId, iterIdx) → true if the click is taken.
   * @param {Function} [options.onNoteClick]      (noteId, rect of its icon, iterIdx of the bar)
   * @param {Function} [options.noteItems]        (nodeId, point of the click, iterIdx) → the items of a bar's menu for notes, { label, onClick }
   * @param {Function} [options.getSimDragging]   () → true while a simulation is dragged: the scroll is not animated.
   * @param {number}   [options.animScrollMs=400] Zero: no animation.
   */
  constructor(containerEl, options) {
    options = options || {};
    if (!containerEl) throw new Error('TimelineView: containerEl is required');
    this._containerEl = containerEl;
    this._paneEl = options.paneEl || null;
    this._countEl = options.countEl || null;
    this._resizerEl = options.resizerEl || null;
    this._chosenHeight = options.initialHeight > 0 ? options.initialHeight : 0;
    this._room = options.room || (() => Infinity);
    this._onPaneToggle = options.onPaneToggle || null;
    this._onSettingsChange = options.onSettingsChange || null;
    this._onScaleChange = options.onScaleChange || null;
    this._onMemoryPick = options.onMemoryPick || null;   // (time, start): a time of the memory plot is picked; null: the pick is removed
    this._onSimBarClick = options.onSimBarClick || null;
    this._onNoteClick = options.onNoteClick || null;
    this._noteItems = options.noteItems || null;
    this._getSimDragging = options.getSimDragging || (() => false);
    this._animScrollMs = options.animScrollMs != null ? options.animScrollMs : 400;

    this._scale = clamp(options.initialScale != null ? options.initialScale : 1, MIN_SCALE, MAX_SCALE);
    this._paneOpen = options.initialOpen != null ? options.initialOpen : true;

    this._selectedNodeId = null;
    this._lockedTime = null;   // µs of the trace file, as the data has them
    this._hoverTime = null;
    this._commExpanded = false;
    this._threadsOpen = true;     // the group of the threads is open (its header folds it)
    this._mark = null;            // the container the memory plot marks (markContainer)
    this._memory = null;          // the memory profile (backend/memory.js)
    this._devices = [];           // that of each device
    this._coherency = [];         // the states of the containers on the devices
    this._coherencyOpen = null;   // the group of the coherency rows: null until its header is clicked
    this._threadData = null;      // { runs, info } of the trace, if it has the runs of the threads (SKEPU_TRACE_THREADS)
    this._lastTimelineNodes = [];

    this._model = null;
    this._rowH = null;          // the unit of the row heights (model.js, stackRows)
    this._view = null;
    this._win = null;          // { x0, x1 } of the content that is drawn
    this._pal = palette(false);
    this._idleTimer = null;
    this._noSelect = this._noSelect.bind(this);
    this._drag = null;         // the press that may become a pan or a range zoom: { id, x, y, left, top, range, active }
    this._suppressClick = false;
    this._samples = [];        // scroll positions of the last moves of a pan
    this._flingFrame = 0;
    this._stickyLabels = new Map();  // item index → { svg, div }: bars that start before the plot, labelled in the sticky layer
    this._labelEls = null;       // item index → label svg of the window; built on first use
    this._pinned = null;       // an item that a wheel or touch gesture started on; see _pin
    this._outdated = null;     // such an item that a redraw has replaced
    this._pinTimer = null;

    this._provider = null;
    this._boundOnData = null;
    this._boundOnSelect = null;
    this._boundOnClear = null;

    this._zoomBar = options.zoomEl ? new ZoomBar(options.zoomEl, { onChange: s => this._zoomFromBar(s) }) : null;
    if (this._zoomBar) this._zoomBar.setValue(this._scale);

    containerEl.addEventListener('scroll', () => this._onScroll(), { passive: true });
    containerEl.addEventListener('click', ev => this._onClick(ev));
    containerEl.addEventListener('contextmenu', ev => {
      const bar = ev.target.closest && ev.target.closest('[data-i]');
      const item = bar && this._model?.items[+bar.dataset.i], d = item?.src?.d;
      if (d) showNodeGuideMenu(ev, d, this._noteItems?.(d.id, { x: ev.clientX, y: ev.clientY }, item.iter) ?? []);
    });
    containerEl.addEventListener('mousemove', ev => this._onMouseMove(ev));
    containerEl.addEventListener('mouseleave', () => { this._hideHover(); this._followThread(null, true); this._tip(null); this._focusSeries(null); this._readingSince = null; hideTooltip(); });
    containerEl.addEventListener('mousedown', ev => this._onMouseDown(ev));
    containerEl.addEventListener('pointerdown', ev => this._onPointerDown(ev));
    containerEl.addEventListener('pointermove', ev => this._onPointerMove(ev));
    containerEl.addEventListener('pointerup', ev => this._endDrag(true, ev));
    containerEl.addEventListener('pointercancel', ev => this._endDrag(false, ev));
    if (typeof ResizeObserver !== 'undefined') {
      let width = containerEl.clientWidth, height = containerEl.clientHeight;
      new ResizeObserver(() => {
        const wider = containerEl.clientWidth !== width, taller = containerEl.clientHeight !== height;
        width = containerEl.clientWidth;
        height = containerEl.clientHeight;
        if (!this._paneOpen || !this._model) return;
        if (wider) this._resized();
        else if (taller && this._fitRows()) this._layout(null);   // only the rows change: the scroll stays
      }).observe(containerEl);
    }
  }

  // ── Provider ────────────────────────────────────────────────────────────────

  /** 'data' redraws; 'select' and 'clear' follow the other views (this view's clicks have source 'gantt'). */
  attachProvider(provider) {
    if (this._provider) this.detachProvider();
    this._provider = provider;

    this._boundOnData = rawData => {
      this._lastTimelineNodes = rawData.timeline_nodes || [];
      this._memory = rawData.memory || null;
      this._devices = rawData.device_memory || [];
      this._coherency = rawData.coherency || [];
      this._threadData = rawData.thread_runs && rawData.thread_runs.length ? { runs: rawData.thread_runs, info: rawData.thread_info || {} } : null;
      if (this._paneOpen && this._lastTimelineNodes.length) this._render();
    };
    this._boundOnSelect = ev => {
      if (ev.source === 'gantt') { this.highlight(ev.nodeId, false); return; }
      const targetId = ev.focusId || ev.nodeId;
      if (ev.iterIdx != null && ev.iterIdx > 0) this.scrollToInterval(targetId, ev.iterIdx);
      else this.highlight(targetId, true);
    };
    this._boundOnClear = () => this.clearSelection();
    this._boundOnNotes = () => { if (this._paneOpen && this._model && this._body) this._drawWindow(); };

    // the playback builds the chart: only what it has reached is drawn (build_state.js)
    this._boundOnFrame = ev => this._build(reachedAt(ev.entries, ev.index));
    this._boundOnSimEnd = () => this._build(null);

    provider.on('simframe', this._boundOnFrame);
    provider.on('simend', this._boundOnSimEnd);
    provider.on('data', this._boundOnData);
    provider.on('select', this._boundOnSelect);
    provider.on('clear', this._boundOnClear);
    provider.on('notes', this._boundOnNotes);
    return this;
  }

  detachProvider() {
    if (!this._provider) return this;
    this._provider.off('simframe', this._boundOnFrame);
    this._provider.off('simend', this._boundOnSimEnd);
    this._provider.off('data', this._boundOnData);
    this._provider.off('select', this._boundOnSelect);
    this._provider.off('clear', this._boundOnClear);
    this._provider.off('notes', this._boundOnNotes);
    this._boundOnData = this._boundOnSelect = this._boundOnClear = this._boundOnFrame = this._boundOnSimEnd = null;
    this._provider = null;
    return this;
  }

  _build(reached) {
    if (!reached && !this._reached) return;
    this._reached = reached;
    if (this._paneOpen && this._model && this._body) this._drawWindow();
  }

  // ── Pane ────────────────────────────────────────────────────────────────────

  get scale() { return this._scale; }
  get paneOpen() { return this._paneOpen; }

  open() {
    this._paneOpen = true;
    if (this._onPaneToggle) this._onPaneToggle();
    if (this._lastTimelineNodes.length) this._render();
    if (this._onSettingsChange) this._onSettingsChange();
  }

  close() {
    this._paneOpen = false;
    this.collapse();
    if (this._onPaneToggle) this._onPaneToggle();
    if (this._onSettingsChange) this._onSettingsChange();
  }

  toggle() { if (this._paneOpen) this.close(); else this.open(); }

  collapse() { this._applyPaneHeight(0); }

  get minPaneHeight() { return MIN_PANE_H; }
  get maxPaneHeight() { return Math.max(MIN_PANE_H, Math.min(Math.round(window.innerHeight * MAX_PANE_WINDOW), this._room())); }
  get chosenHeight() { return this._chosenHeight; }

  /** px chosen by the user; 0: fit the trace. */
  setPaneHeight(px) {
    this._chosenHeight = px > 0 ? px : 0;
    if (this._paneOpen && this._model) this._applyPaneHeight(this._paneHeightFor(this._model));
  }

  _paneHeightFor(model) {
    if (this._chosenHeight > 0) return clamp(this._chosenHeight, MIN_PANE_H, this.maxPaneHeight);
    // a timeline of many ranks is taller than this and scrolls
    return Math.min(clamp(model.naturalHeight, MIN_PANE_H, Math.max(MAX_PANE_FLOOR, Math.round(window.innerHeight * MAX_PANE_FRACTION))), this.maxPaneHeight);
  }

  _applyPaneHeight(px) {
    if (this._paneEl) this._paneEl.style.setProperty('--gantt-height', px + 'px');
    // the floating views of index.html are sized by the height, and the height with the gap above
    if (this._paneEl && typeof document !== 'undefined') {
      document.documentElement.style.setProperty('--gantt-height', px + 'px');
      document.documentElement.style.setProperty('--gantt-stack', px > 0 ? (px + 10) + 'px' : '0px');
    }
    if (this._resizerEl) this._resizerEl.hidden = !(px > 0);
  }

  // ── Zoom ────────────────────────────────────────────────────────────────────

  /** Zoom 1 fits the trace in the pane; the middle of the view stays. */
  setScale(val) {
    const scale = clamp(parseFloat(val), MIN_SCALE, this._maxScale());
    if (!(scale > 0) || scale === this._scale) return;
    this._zoomTo(scale, this._centerAnchor());
  }

  /** The highest zoom: the limit of the browser's scroll width, or the plot showing MIN_SPAN_US. */
  _maxScale() {
    const width = Math.max(this._containerEl.clientWidth || 400, MIN_CONTENT_W);
    let max = Math.min(MAX_SCALE, maxContentPx() / width);
    if (this._model) max = Math.min(max, scaleToFit(this._model, width, MIN_SPAN_US));
    return Math.max(MIN_SCALE, max);
  }

  /** `anchor` { t, vx }: the time t (µs after the start of the trace) stays at x = vx of the viewport. */
  _zoomTo(scale, anchor) {
    this._scale = clamp(scale, MIN_SCALE, this._maxScale());
    if (this._zoomBar) this._zoomBar.setValue(this._scale);
    if (this._paneOpen && this._model) this._layout(anchor);
  }

  _userZoomed() {
    if (this._onScaleChange) this._onScaleChange(this._scale);
    if (this._onSettingsChange) this._onSettingsChange();
  }

  _zoomFromBar(scale) {
    // The scroll position is rounded to whole pixels: an anchor that is read back from it at each step drifts. The one of the last step is kept for as long as
    // the scroll position and the marker are those that it left (a drag of the slider), so the marker stays where it was pressed.
    const keep = this._barAnchor;
    const same = keep && keep.lockedTime === this._lockedTime && keep.scrollLeft === this._containerEl.scrollLeft && keep.minT === (this._model && this._model.range.minT);
    const anchor = same ? keep.anchor : (this._markerAnchor() || this._centerAnchor());
    this._zoomTo(scale, anchor);
    this._barAnchor = anchor ? { anchor, lockedTime: this._lockedTime, scrollLeft: this._containerEl.scrollLeft, minT: this._model && this._model.range.minT } : null;
    this._userZoomed();
  }

  /** The click marker where it is in the viewport, as an anchor: the zoom keeps it in place. Null if there is none, or it is out of view. */
  _markerAnchor() {
    if (!this._view || !this._model || this._lockedTime === null) return null;
    const vx = this._view.x(this._lockedTime) - this._containerEl.scrollLeft;
    if (vx < M.labelW || vx > this._containerEl.clientWidth) return null;
    return { t: this._lockedTime - this._model.range.minT, vx };
  }

  _plotCenterVx() { return M.labelW + (this._containerEl.clientWidth - M.labelW) / 2; }

  _centerAnchor() {
    if (!this._view) return null;
    const vx = this._plotCenterVx();
    return { t: this._view.timeAt(this._containerEl.scrollLeft + vx), vx };
  }

  /** Safari goes back or forward on a horizontal scroll past the end: this stops it. */
  _holdAtEdge(ev) {
    const c = this._containerEl;
    if (Math.abs(ev.deltaX) <= Math.abs(ev.deltaY)) return;
    if ((ev.deltaX < 0 && c.scrollLeft <= 0) || (ev.deltaX > 0 && c.scrollLeft >= c.scrollWidth - c.clientWidth - 1)) ev.preventDefault();
  }

  /** Ctrl+wheel (trackpad pinch) and touch pinch zoom at the pointer. Call once. */
  initPinchZoom() {
    const container = this._containerEl;
    const anchorAt = clientX => {
      const vx = clientX - container.getBoundingClientRect().left;
      return this._view ? { t: this._view.timeAt(container.scrollLeft + vx), vx } : null;
    };
    const zoom = (scale, anchor) => {
      this._zoomTo(scale, anchor);
      this._userZoomed();
    };

    // the deltas of a frame are added (as the log of the scale): one redraw per frame
    let accum = 0, anchor = null, raf = null, lastSideways = -Infinity;
    container.addEventListener('wheel', ev => {
      this._pin(ev.target);
      this._stopFling();
      // Ctrl and a pinch always zoom; a plain wheel zooms if View > Scroll Behaviour is Zoom (best for mice), else it pans (the native scroll). Shift pans sideways.
      const wheelZooms = !!(this._provider && this._provider.settings.get('wheel-zoom')) && !ev.shiftKey && Math.abs(ev.deltaY) >= Math.abs(ev.deltaX);
      const px = ev.deltaY * (ev.deltaMode === 1 ? WHEEL_LINE_PX : ev.deltaMode === 2 ? 400 : 1);
      if (!ev.ctrlKey && !wheelZooms) {
        // The time is the horizontal axis and a wheel is vertical: a mouse wheel (notches: lines, or a multiple of 100 or 120 px, and nothing sideways) pans along the
        // time, unless the rows themselves can scroll that way (many threads). A trackpad (any other delta, or a gesture that has moved sideways: its events have
        // both) is left to the browser, which pans sideways with a swipe.
        if (ev.deltaX !== 0) lastSideways = ev.timeStamp;
        const notch = ev.deltaMode === 1 || (ev.deltaMode === 0 && ev.deltaY !== 0 && (Math.abs(ev.deltaY) % 100 === 0 || Math.abs(ev.deltaY) % 120 === 0));
        if (notch && ev.deltaX === 0 && !ev.shiftKey && ev.timeStamp - lastSideways > 300) {
          const rowsScroll = ev.deltaY < 0 ? container.scrollTop > 0 : container.scrollTop < container.scrollHeight - container.clientHeight - 1;
          if (!rowsScroll) {
            ev.preventDefault();
            container.scrollLeft += px;
            return;
          }
        }
        this._holdAtEdge(ev);
        return;
      }
      ev.preventDefault();
      accum += px * (ev.ctrlKey ? PINCH_SENSITIVITY * PINCH_DAMPING : WHEEL_SENSITIVITY);
      if (raf !== null) return;
      anchor = anchorAt(ev.clientX);
      raf = requestAnimationFrame(() => {
        raf = null;
        if (anchor) zoom(this._scale * Math.exp(-accum), anchor);
        accum = 0;
      });
    }, { passive: false });

    let pinch = null;
    const dist = t => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY);
    const mid = t => (t[0].clientX + t[1].clientX) / 2;
    container.addEventListener('touchstart', ev => {
      this._pin(ev.target);
      if (ev.touches.length !== 2) { pinch = null; return; }
      ev.preventDefault();
      pinch = { dist: dist(ev.touches), scale: this._scale, anchor: anchorAt(mid(ev.touches)) };
    }, { passive: false });
    container.addEventListener('touchmove', ev => {
      if (ev.touches.length !== 2 || !pinch || !pinch.anchor) return;
      ev.preventDefault();
      zoom(pinch.scale * Math.pow(dist(ev.touches) / pinch.dist, PINCH_DAMPING), { t: pinch.anchor.t, vx: mid(ev.touches) - container.getBoundingClientRect().left });
    }, { passive: false });
    container.addEventListener('touchend', ev => { this._pin(this._pinned); if (ev.touches.length < 2) pinch = null; });
    container.addEventListener('touchcancel', () => { pinch = null; });
  }

  // ── Selection ───────────────────────────────────────────────────────────────

  /** Marks the bars of a node; `scroll` (default true) moves the view to the first. */
  highlight(nodeId, scroll) {
    this._selectedNodeId = nodeId;
    this._markSelected();
    if (scroll !== false && this._model) this._scrollToItem(itemOfNode(this._model, nodeId, 0));
  }

  /** Marks the bars of a node; scrolls to the given iteration (the first bar if it has none). */
  scrollToInterval(nodeId, iterIdx) {
    this._selectedNodeId = nodeId;
    this._markSelected();
    if (this._model) this._scrollToItem(itemOfNode(this._model, nodeId, iterIdx));
  }

  clearSelection() {
    this._selectedNodeId = null;
    this._markSelected();
  }

  _markSelected() {
    if (!this._plot || !this._model) return;
    for (const e of this._plot.querySelectorAll('[data-i]'))
      e.classList.toggle('gantt-selected', this._model.items[+e.dataset.i].id === this._selectedNodeId);
  }

  _scrollToItem(item) {
    if (!item || !this._view) return;
    const container = this._containerEl;
    this._stopFling();
    const centre = (this._view.x(item.t0) + this._view.x(item.t1)) / 2;
    const left = Math.max(0, centre - this._plotCenterVx());
    const near = Math.abs(left - container.scrollLeft) < FAR_JUMP_VIEWPORTS * container.clientWidth;
    const animate = this._animScrollMs > 0 && !this._getSimDragging() && near;
    container.scrollTo({ left, behavior: animate ? 'smooth' : 'auto' });
  }

  // ── Redraw ──────────────────────────────────────────────────────────────────

  /** Rebuilds the model (colours, palette or shown rows may have changed); the middle of the view stays. */
  reRenderPreservingScroll() {
    if (!this._lastTimelineNodes.length) return;
    this._render(this._centerAnchor());
  }

  _render(anchor) {
    const container = this._containerEl;
    const provider = this._provider;
    const nodes = timelineNodesToShow(this._lastTimelineNodes, !!provider && provider.settings.get('show_regions'));
    const mode = provider ? provider.settings.get('timeline-threads') : 'off';
    const devices = this._devices;
    const coherency = this._coherency.length && provider && provider.settings.get('timeline-coherency')
      ? { containers: this._coherency, open: this._coherencyOpen, names: Object.fromEntries(devices.map(d => [d.key, `${d.backend} ${d.index}`])) } : null;
    this._model = buildTimeline(nodes, { colorOf: d => this._colorOf(d), commExpanded: this._commExpanded, view: this._viewKind(), memory: this._memory, devices, coherency,
      threads: this._threadData && mode !== 'off' ? { ...this._threadData, mode, open: this._threadsOpen } : null });
    if (!this._model) {
      container.textContent = '';
      this._body = null;
      const msg = document.createElement('p');
      msg.id = 'timeline-no-events-msg';
      msg.textContent = 'No timed events to display.';
      container.appendChild(msg);
      return;
    }
    this._rowH = null;
    this._ensureDom();
    if (this._countEl) this._countEl.textContent = this._model.count;
    this._layout(anchor);
  }

  _colorOf(d) {
    const p = this._provider;
    if (!p) return '#778';
    const mode = p.settings.get('node-color-call');
    // by pattern: every category of the trace has its colour, as in the graph
    if (mode === 'pattern') { const c = p.patternColor(callCategory(d)); if (c) return c; }
    if (d.type === 'skeleton_call') {
      if (mode === 'backend') return p.backendColor(d.backend) || '#778';
      if (mode === 'pattern') return '#778';
    }
    return p.spectrumColor(p.normFromData('node-color-call', d));
  }

  _ensureDom() {
    if (this._body && this._body.isConnected) return;
    const container = this._containerEl;
    container.textContent = '';
    const body = document.createElement('div');
    body.className = 'tl-body';
    this._labels = svgEl('tl-labels');
    this._rows = document.createElement('div');
    this._rows.className = 'tl-rows';
    this._sticky = document.createElement('div');
    this._sticky.className = 'tl-sticky';
    this._beyond = document.createElement('div');
    this._beyond.className = 'tl-beyond';
    this._plot = svgEl('tl-plot');
    const axis = document.createElement('div');
    axis.className = 'tl-axis';
    this._corner = document.createElement('div');
    this._corner.className = 'tl-corner';
    this._axisSvg = svgEl('tl-axis-svg');
    this._axisBg = document.createElement('div');
    this._axisBg.className = 'tl-axis-bg';
    axis.append(this._axisBg, this._axisSvg, this._corner);
    this._rangeEl = document.createElement('div');
    this._rangeEl.className = 'tl-range';
    body.append(this._rows, this._labels, this._sticky, this._beyond, this._plot, this._rangeEl, axis);
    container.appendChild(body);
    this._body = body;
    this._axisBox = axis;
    for (const svg of [this._plot, this._axisSvg]) {
      const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      g.setAttribute('class', 'tl-items');
      svg.appendChild(g);
    }
    this._plotItems = this._plot.firstChild;
    this._axisItems = this._axisSvg.firstChild;
    this._cursors = new Cursors(this._plot, this._axisSvg, () => ({ min: M.labelW, max: this._view.contentW }));
  }

  /**
   * Records the shown trace interval for the laid-out width. An unmoved view keeps it: reading it back from a pixel-rounded scroll would drift.
   */
  _noteShown() {
    const c = this._containerEl, width = c.clientWidth, view = this._view;
    if (!view || !width || width !== this._layoutWidth) return;
    const s = this._visible;
    if (s && s.left === c.scrollLeft && s.perUs === view.pxPerUs && s.width === width) return;
    this._visible = { t: c.scrollLeft / view.pxPerUs, dt: (width - M.labelW) / view.pxPerUs, left: c.scrollLeft, perUs: view.pxPerUs, width };
  }

  /** On a width change, zoomed in (above 1), the same interval stays shown at a new zoom. */
  _resized() {
    const kept = this._visible;
    if (!kept || this._scale <= 1) { this._layout(this._centerAnchor()); return; }
    this._zoomTo(scaleToFit(this._model, this._containerEl.clientWidth, kept.dt), { t: kept.t, vx: M.labelW });
    this._visible = { ...kept, left: this._containerEl.scrollLeft, perUs: this._view.pxPerUs, width: this._containerEl.clientWidth };
    if (this._onScaleChange) this._onScaleChange(this._scale);
  }

  /** Sizes the content from the zoom and the pane, then draws the window. `anchor`: see _zoomTo. */
  _layout(anchor) {
    this._stopFling();
    const container = this._containerEl, model = this._model;
    this._fitRows();
    const max = this._maxScale();
    this._scale = Math.min(this._scale, max);   // a stored scale, or a narrower pane
    if (this._zoomBar) { this._zoomBar.setMax(max); this._zoomBar.setValue(this._scale); }
    const contentW = Math.max(container.clientWidth || 400, MIN_CONTENT_W) * this._scale;
    this._view = makeView(model, contentW);
    this._pal = palette(isDark());

    const body = this._body;
    body.style.width = contentW + 'px';
    body.style.setProperty('--tl-h', model.height + 'px');
    this._labels.setAttribute('width', M.labelW);
    this._labels.setAttribute('height', model.rowsHeight);
    this._labels.innerHTML = drawLabels(model, this._pal);
    this._layoutBackground();
    this._plot.setAttribute('height', model.rowsHeight);
    this._axisSvg.setAttribute('height', M.axisH);
    this._cursors.setPalette(this._pal);
    this._cursors.perUs = this._view.pxPerUs;

    if (anchor) container.scrollLeft = Math.max(0, this._view.x(model.range.minT + anchor.t) - anchor.vx);
    this._layoutWidth = container.clientWidth;
    this._noteShown();
    this._hideHover();
    this._win = null;
    this._drawWindow();
    this._placeLock();

    this._applyPaneHeight(this._paneHeightFor(model));
  }

  /** Fits the flexible rows to the pane; returns whether their height changed. */
  _fitRows() {
    const rowH = fitRowHeight(this._model, this._containerEl.clientHeight - M.axisH);
    if (rowH === this._rowH) return false;
    this._rowH = rowH;
    stackRows(this._model, rowH);
    return true;
  }

  /** The layers that do not move with the window: row stripes and axis background (fixed in the viewport), the end of the trace. */
  _layoutBackground() {
    const { _model: model, _view: view, _pal: pal } = this;
    this._rows.replaceChildren(...model.rows.map(row => {
      const e = document.createElement('div');
      Object.assign(e.style, { top: row.y + 'px', height: row.h + 'px', background: pal[row.shade] });
      return e;
    }));
    Object.assign(this._rows.style, { width: this._containerEl.clientWidth + 'px', height: model.rowsHeight + 'px' });
    this._labels.style.marginTop = -model.rowsHeight + 'px';
    Object.assign(this._sticky.style, { width: this._containerEl.clientWidth + 'px', height: model.rowsHeight + 'px', marginTop: -model.rowsHeight + 'px' });
    Object.assign(this._beyond.style, { left: view.endX + 'px', width: (view.contentW - view.endX) + 'px', height: model.rowsHeight + 'px',
      background: pal.beyond, borderLeft: '1px solid ' + pal.end, boxSizing: 'border-box' });
    Object.assign(this._axisBg.style, { width: this._containerEl.clientWidth + 'px', height: M.axisH + 'px', background: pal.rowEven, borderTop: '1px solid ' + pal.axis });
    Object.assign(this._axisBox.style, { width: view.contentW + 'px', height: M.axisH + 'px' });
    Object.assign(this._corner.style, { width: M.labelW + 'px', background: pal.rowEven });
  }

  /** Draws a line at every tick as the background of a window svg; `lineH` px tall, null: the full height. */
  _tickBackground(svg, color, win, lineH) {
    const step = tickStepPx(this._view);
    Object.assign(svg.style, {
      backgroundImage: `linear-gradient(90deg, ${color} 0 1px, transparent 1px)`,
      backgroundSize: `${step}px ${lineH == null ? '100%' : lineH + 'px'}`,
      backgroundRepeat: 'repeat-x',
      backgroundPosition: `${M.labelW - win.x0}px 0`,
    });
  }

  // ── Window ──────────────────────────────────────────────────────────────────

  /** The viewport plus OVERSPILL viewports at each side. */
  _wantedWindow() {
    const c = this._containerEl, w = this._view.contentW, vw = c.clientWidth;
    return { x0: Math.max(0, Math.floor(c.scrollLeft - OVERSPILL * vw)), x1: Math.min(w, Math.ceil(c.scrollLeft + vw + OVERSPILL * vw)) };
  }

  _drawWindow() {
    const win = this._wantedWindow(), view = this._view, model = this._model;
    this._win = win;
    const width = win.x1 - win.x0;
    for (const svg of [this._plot, this._axisSvg]) {
      svg.style.left = win.x0 + 'px';
      svg.setAttribute('width', width);
    }
    this._tickBackground(this._plot, this._pal.grid, win, null);
    this._tickBackground(this._axisSvg, this._pal.tickMark, win, M.tickLen);
    this._shown = this._reached && model.items.length ? timelineShown(model.items, this._reached) : null;
    const byNode = notesByNode(this._provider?.notes);
    this._replaceItems(drawPlot(model, view, win, this._pal, this._selectedNodeId, this._mark, this._shown, byNode.size ? { byNode, dark: isDark() } : null));
    this._applyMark();
    this._labelEls = null;
    this._sticky.replaceChildren();
    this._stickyLabels = new Map();
    this._followLabels();
    this._axisItems.innerHTML = drawAxis(model, view, win, this._pal);
    this._cursors.origin = win.x0;
    this._cursors.update(model.rowsHeight);
  }

  /**
   * A wheel or touch gesture is delivered to the element it started on, and to nothing if that element is removed: a zoom that starts on a bar
   * would stop at the first redraw. A redraw keeps that element, hidden, until PIN_MS after the last event of the gesture.
   */
  _pin(el) {
    if (el && el.parentNode === this._plotItems) this._pinned = el;
    if (!this._pinned) return;
    clearTimeout(this._pinTimer);
    // only an element that has been replaced goes: without a redraw it is still the one that shows its item
    this._pinTimer = setTimeout(() => { this._outdated?.remove(); this._outdated = this._pinned = null; }, PIN_MS);
  }

  _replaceItems(markup) {
    const g = this._plotItems, keep = this._pinned && this._pinned.parentNode === g ? this._pinned : null;
    for (let c = g.firstChild; c;) { const next = c.nextSibling; if (c !== keep) g.removeChild(c); c = next; }
    this._outdated = keep;
    if (keep) {
      keep.removeAttribute('data-i');
      keep.setAttribute('visibility', 'hidden');
      keep.setAttribute('class', 'pointer-events-none');
    }
    g.insertAdjacentHTML('beforeend', markup);
  }

  /**
   * A bar that starts before the left edge of the plot has its label in the sticky layer at the edge, so that it does not move with the scroll (the
   * label in the window is hidden). A scroll only updates which bars these are and where each label ends.
   */
  _followLabels() {
    const { _model: model, _view: view, _win: win, _containerEl: c } = this;
    if (!model || !view || !win || !this._plot) return;
    const edge = c.scrollLeft + M.labelW;
    const t = view.minT + view.timeAt(edge);
    // the note icons of a bar that starts before the edge stay at it, as far as the bar goes
    for (const g of this._plot.querySelectorAll('[data-ni]')) {
      const it = model.items[+g.dataset.ni], x1 = view.x(it.t0);
      const room = view.x(it.t1) - win.x0 - Number(g.dataset.end);
      const shift = Math.max(0, Math.min(edge - x1, room));
      if (shift) g.setAttribute('transform', `translate(${shift},0)`); else g.removeAttribute('transform');
    }
    // the last drawn (innermost region) of each lane of a row: the labels under it would overlap
    const crossing = new Map();
    model.rows.forEach((row, r) => {
      const top = new Map();
      forEachItemIn(model, r, t, t, it => {
        if (this._shown && !this._shown.has(it.idx)) return;
        if (it.shape === 'bar' && it.label && view.x(it.t0) < edge && view.x(it.t1) - view.x(it.t0) > M.minLabelW) top.set(row.lanes > 1 ? it.lane : 0, it);
      });
      for (const it of top.values()) crossing.set(it.idx, it);
    });
    for (const [idx, pinned] of this._stickyLabels)
      if (!crossing.has(idx)) { pinned.div.remove(); pinned.svg?.firstChild.removeAttribute('visibility'); this._stickyLabels.delete(idx); }
    if (crossing.size && !this._labelEls)
      this._labelEls = new Map([...this._plot.querySelectorAll('svg[data-li]')].map(e => [+e.dataset.li, e]));
    for (const [idx, it] of crossing) {
      let pinned = this._stickyLabels.get(idx);
      if (!pinned) {
        const div = document.createElement('div');
        const box = barBox(it, model.rows[it.row]);
        div.textContent = it.label;
        Object.assign(div.style, { top: box.y + 'px', height: box.h + 'px', left: M.labelW + 'px', paddingLeft: M.labelPadX + 'px',
          color: labelColor(it, this._pal), opacity: it.hidden ? 0.3 : '' });
        this._sticky.appendChild(div);
        const svg = this._labelEls && this._labelEls.get(idx);
        if (svg) svg.firstChild.setAttribute('visibility', 'hidden');
        pinned = { svg, div };
        this._stickyLabels.set(idx, pinned);
      }
      // the label ends where the bar does
      pinned.div.style.width = Math.max(0, Math.min(view.x(it.t1) - 2 - edge, c.clientWidth - M.labelW)) + 'px';
    }
  }

  _onScroll() {
    this._tip(null);
    this._readingSince = null;
    this._followLabels();
    this._noteShown();
    if (!this._win || !this._model) return;
    const c = this._containerEl, vw = c.clientWidth, left = c.scrollLeft, w = this._view.contentW;
    const inside = (from, to) => this._win.x0 <= Math.max(0, from) && this._win.x1 >= Math.min(w, to);
    if (!inside(left, left + vw)) { this._redrawNow(); return; }
    if (!inside(left - REDRAW_WITHIN * vw, left + vw + REDRAW_WITHIN * vw) && this._idleTimer === null)
      this._idleTimer = setTimeout(() => this._redrawNow(), IDLE_REDRAW_MS);
  }

  _redrawNow() {
    clearTimeout(this._idleTimer);
    this._idleTimer = null;
    this._drawWindow();
  }

  // ── Cursors and clicks ──────────────────────────────────────────────────────

  _xOf(ev) { return ev.clientX - this._containerEl.getBoundingClientRect().left; }   // in the viewport

  _timeLabel(x) { return '+' + formatDuration(this._view.timeAt(x)); }

  _inPlot(vx) { return vx >= M.labelW && vx <= this._containerEl.clientWidth && this._containerEl.scrollLeft + vx <= this._view.endX; }

  _hideHover() {
    this._hoverTime = null;
    this._containerEl.classList.remove('tl-over-lock');
    if (this._cursors) this._cursors.hideHover();
  }

  /**
   * Hovering a run of a thread follows the thread: the runs of the others fade. What keeps this from flickering as the pointer
   * crosses the gaps between thin rows is that it is let go of a moment after the pointer is on nothing of a thread (at once when the pointer leaves the timeline),
   * and that the fade is a short transition (main.css). It is a rule of its own, so that the redraws of the window keep it.
   */
  _followThread(id, now = false) {
    clearTimeout(this._followTimer);
    if (id == null && !now && this._followed != null) {
      this._followTimer = setTimeout(() => this._followThread(null, true), 160);
      return;
    }
    if (id === this._followed) return;
    this._followed = id;
    if (!this._followStyle) {
      this._followStyle = document.createElement('style');
      document.head.appendChild(this._followStyle);
    }
    this._followStyle.textContent = id == null ? '' :
      `.tl-plot [data-thread]:not([data-thread="${id}"]) { opacity: 0.2; }`;
  }

  /** The shared tooltip for the bar or row label under the pointer: `el` has `data-i` (a model item) or `data-tip`; null: none. */
  _tip(el, ev) {
    if (el !== this._tipEl) {
      hideTooltip();
      this._tipEl = el;
      if (el && this._model) {
        const text = el.dataset.tip ?? itemTooltip(this._model.items[+el.dataset.i], this._model);
        if (text) showTooltip(text, ev.clientX, ev.clientY);
      }
    } else if (el) positionTooltip(ev.clientX, ev.clientY);
  }

  /** Memory view: the reading at the time under the pointer, as a tooltip that follows it. */
  /** 'gantt', 'memory' or 'both': which of the two parts of the timeline are on (View > Timeline). */
  _viewKind() {
    const settings = this._provider && this._provider.settings;
    if (!settings) return 'gantt';
    const gantt = settings.get('timeline-gantt'), memory = settings.get('timeline-memory');
    return gantt && memory ? 'both' : memory ? 'memory' : 'gantt';
  }

  /** The series of the memory plot that is nearest to the pointer of the event, if that is in its row; else null. */
  _plotAt(ev) {
    const model = this._model, row = model?.memoryRow;
    if (!row) return null;
    const y = ev.clientY - this._plot.getBoundingClientRect().top;
    if (y < row.y || y >= row.y + row.h) return null;
    const t = model.range.minT + this._view.timeAt(this._containerEl.scrollLeft + this._xOf(ev));
    const away = plot => Math.abs(y - memoryY(plot, memoryAt(plot.memory, t)));
    return model.plots.filter(plot => plot.memory).reduce((best, plot) => best && away(best) <= away(plot) ? best : plot, null);
  }

  /** Makes the line of the series `key` of the memory plot stand out; null: none. */
  _focusSeries(key) {
    for (const el of this._plotItems?.querySelectorAll('[data-series]') ?? []) el.classList.toggle('tl-series-focus', el.dataset.series === key);
  }

  _reading(ev) {
    const text = this._readingText(ev);
    if (text == null) {
      if (this._readingSince != null) { this._readingSince = null; hideTooltip(); }
      return;
    }
    // like the other tooltips: after a rest, then following the pointer
    if (this._readingSince == null) this._readingSince = Date.now();
    if (Date.now() - this._readingSince >= 500) moveTooltip(text, ev.clientX, ev.clientY);
    else showTooltip(text, ev.clientX, ev.clientY);
  }

  _readingText(ev) {
    const model = this._model;
    const key = ev.target.closest?.('[data-series-pick]');
    const plot = model && ev.target.closest && !key && this._inPlot(this._xOf(ev)) ? this._plotAt(ev) : null;
    this._focusSeries(key ? key.dataset.seriesPick : plot?.key ?? null);
    if (!plot) return null;
    if (ev.target.closest('[data-tip]')) return null;   // an allocation or deallocation mark has its own tooltip
    const vx = this._xOf(ev), inRow = ev.target.closest('.tl-plot') || ev.target.closest('.tl-body');
    if (!inRow || !this._inPlot(vx) || ev.target.closest('.tl-axis')) return null;
    const t = model.range.minT + this._view.timeAt(this._containerEl.scrollLeft + vx);
    return model.plots.length > 1 ? memoryReadings(model.plots, plot.key, t, model.range.minT, formatDuration) : memoryReading(plot.memory, t, model.range.minT, formatDuration);
  }

  _onMouseMove(ev) {
    if (!this._view || !this._cursors) return;
    if (this._drag && this._drag.active) { this._tip(null); return; }
    this._tip(ev.target.closest ? ev.target.closest('[data-i], [data-tip]') : null, ev);
    this._reading(ev);
    const run = ev.target.closest && ev.target.closest('[data-thread]');
    this._followThread(run ? run.dataset.thread : null);
    const vx = this._xOf(ev);
    if (!this._inPlot(vx)) { this._hideHover(); return; }
    const x = this._containerEl.scrollLeft + vx;
    this._containerEl.classList.toggle('tl-over-lock', this._cursors.hitsLock(x, !!ev.target.closest('.tl-axis')));
    this._hoverTime = this._model.range.minT + this._view.timeAt(x);
    this._pendingX = x;
    if (this._moveFrame) return;
    this._moveFrame = requestAnimationFrame(() => {
      this._moveFrame = 0;
      if (this._hoverTime === null) return;
      this._cursors.show('hover', this._pendingX, this._timeLabel(this._pendingX));
    });
  }

  _placeLock() {
    if (!this._cursors) return;
    if (this._lockedTime === null) { this._cursors.unlock(); return; }
    const x = this._view.x(this._lockedTime);
    if (x < M.labelW || x > this._view.endX) { this._cursors.unlock(); return; }
    this._cursors.show('lock', x, this._timeLabel(x));
  }

  // ── Drag: pan; with Shift, zoom to the range ────────────────────────────────

  /** A press in the plot never starts a text selection: it would extend over the page once the pointer leaves the timeline. */
  _onMouseDown(ev) {
    const c = this._containerEl, r = c.getBoundingClientRect();
    if (ev.button !== 0 || ev.clientX - r.left >= c.clientWidth || ev.clientY - r.top >= c.clientHeight) return;   // not a scrollbar
    ev.preventDefault();
    window.getSelection()?.removeAllRanges();
  }

  _noSelect(ev) { ev.preventDefault(); }

  _onPointerDown(ev) {
    this._stopFling();
    if (ev.button !== 0 || ev.pointerType === 'touch' || !this._model) return;   // a touch screen scrolls by itself
    const c = this._containerEl, r = c.getBoundingClientRect();
    if (ev.clientX - r.left >= c.clientWidth || ev.clientY - r.top >= c.clientHeight) return;   // a scrollbar
    if (ev.target.closest && ev.target.closest('[data-comm-toggle], [data-threads-toggle], [data-coherency-toggle], [data-series-pick]')) return;
    document.addEventListener('selectstart', this._noSelect);
    this._drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, left: c.scrollLeft, top: c.scrollTop, range: ev.shiftKey, active: false, a: 0, b: 0 };
  }

  _onPointerMove(ev) {
    const d = this._drag, c = this._containerEl;
    if (!d || ev.pointerId !== d.id) return;
    const dx = ev.clientX - d.x, dy = ev.clientY - d.y;
    if (!d.active) {
      if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      d.active = true;
      c.setPointerCapture(d.id);
      c.classList.add(d.range ? 'tl-ranging' : 'tl-panning');
      this._hideHover();
      if (d.range) {
        this._dragKey = e => { if (e.key === 'Escape') this._endDrag(false); };
        document.addEventListener('keydown', this._dragKey);
      }
    }
    if (!d.range) {
      c.scrollLeft = d.left - dx;
      c.scrollTop = d.top - dy;
      this._samples.push({ t: ev.timeStamp, x: c.scrollLeft, y: c.scrollTop });
      if (this._samples.length > FLING_SAMPLES) this._samples.shift();
      return;
    }
    const left = c.getBoundingClientRect().left, inPlot = x => clamp(x, M.labelW, this._view.endX);
    d.a = inPlot(d.x - left + d.left);
    d.b = inPlot(ev.clientX - left + c.scrollLeft);
    Object.assign(this._rangeEl.style, { display: 'block', left: Math.min(d.a, d.b) + 'px', width: Math.abs(d.b - d.a) + 'px', height: this._model.rowsHeight + 'px' });
  }

  _endDrag(commit, ev) {
    const d = this._drag;
    if (!d) return;
    this._drag = null;
    document.removeEventListener('selectstart', this._noSelect);
    const c = this._containerEl;
    if (this._dragKey) { document.removeEventListener('keydown', this._dragKey); this._dragKey = null; }
    c.classList.remove('tl-panning', 'tl-ranging');
    this._rangeEl.style.display = 'none';
    if (!d.active) return;
    // the click that follows the release belongs to the drag
    this._suppressClick = true;
    setTimeout(() => { this._suppressClick = false; }, 0);
    try { c.releasePointerCapture(d.id); } catch (e) { /* released already */ }
    if (commit && d.range && Math.abs(d.b - d.a) >= MIN_RANGE_DRAG) this._zoomToRange(d.a, d.b);
    if (commit && !d.range && ev) this._fling(releaseVelocity(this._samples, ev.timeStamp));
    this._samples = [];
  }

  /** Coasts after the release; any new input stops it. `v`: px/ms of the scroll position. */
  _fling(v) {
    if (!isMoving(v)) return;
    const c = this._containerEl;
    let x = c.scrollLeft, y = c.scrollTop, last = performance.now();
    const step = now => {
      const dt = Math.min(now - last, FLING_MAX_DT);
      last = now;
      x += v.x * dt;
      y += v.y * dt;
      c.scrollLeft = x;
      c.scrollTop = y;
      // the end of the scroll range stops that direction
      if (Math.abs(c.scrollLeft - x) > FLING_BOUND_PX) { x = c.scrollLeft; v = { x: 0, y: v.y }; }
      if (Math.abs(c.scrollTop - y) > FLING_BOUND_PX) { y = c.scrollTop; v = { x: v.x, y: 0 }; }
      v = decayVelocity(v, dt);
      this._flingFrame = isMoving(v) ? requestAnimationFrame(step) : 0;
    };
    this._flingFrame = requestAnimationFrame(step);
  }

  _stopFling() {
    if (this._flingFrame) cancelAnimationFrame(this._flingFrame);
    this._flingFrame = 0;
  }

  /** Zooms so that the range between the content x a and b fills the plot, centred. */
  _zoomToRange(a, b) {
    const view = this._view, dt = Math.abs(view.timeAt(b) - view.timeAt(a));
    const mid = (view.timeAt(a) + view.timeAt(b)) / 2;
    this._zoomTo(scaleToFit(this._model, this._containerEl.clientWidth, dt), { t: mid, vx: this._plotCenterVx() });
    this._userZoomed();
  }

  _onClick(ev) {
    if (this._suppressClick) { this._suppressClick = false; return; }
    if (!this._model || !ev.target.closest) return;
    if (ev.target.closest('[data-comm-toggle]')) {
      this._commExpanded = !this._commExpanded;
      this._render(this._centerAnchor());
      return;
    }
    if (ev.target.closest('[data-threads-toggle]')) {
      this._threadsOpen = !this._threadsOpen;
      this._render(this._centerAnchor());
      return;
    }
    if (ev.target.closest('[data-coherency-toggle]')) {
      this._coherencyOpen = !this._model.rows.some(row => row.toggleKind === 'coherency' && row.toggle === 'open');
      this._render(this._centerAnchor());
      return;
    }
    if (ev.target.closest('[data-series-pick]')) return;   // the key of the memory plot
    const noteEl = ev.target.closest('[data-note]');
    if (noteEl) {
      const bar = this._model.items[+noteEl.parentNode.dataset.ni];
      this._onNoteClick?.(noteEl.dataset.note, noteEl.getBoundingClientRect(), bar.iter);
      return;
    }
    const barEl = ev.target.closest('[data-i]');
    if (barEl) {
      const item = this._model.items[+barEl.dataset.i];
      if (item.style === 'thread-run' || item.style === 'migration' || item.style === 'coherency') return;     // not a node of the graph
      if (typeof this._onSimBarClick === 'function' && this._onSimBarClick(item.id, item.iter)) return;
      if (this._provider) this._provider._emit('select', { nodeId: item.id, source: 'gantt', iterIdx: item.iter, rank: item.rank });
      return;
    }
    if (!ev.target.closest('.tl-body')) return;
    const vx = this._xOf(ev);
    if (!this._inPlot(vx)) return;
    const x = this._containerEl.scrollLeft + vx;
    // a click on the marker removes it, so a double click anywhere clears it; any other click is a background click, as in the graph
    const memory = this._onMemoryPick && this._model.memoryRow;
    if (this._cursors.hitsLock(x, !!ev.target.closest('.tl-axis'))) {
      this._lockedTime = null;
      if (memory) this._onMemoryPick(null);
    } else {
      this._lockedTime = this._model.range.minT + this._view.timeAt(x);
      if (this._provider) this._provider._emit('clear', { background: true });
      if (memory && this._plotAt(ev)) this._onMemoryPick(this._lockedTime, this._model.range.minT);
    }
    this._placeLock();
  }

  /** Marks the bars of the nodes that `predicate` accepts, the others fade (the legend); null: none. Returns how many bars match. */
  markMatching(predicate) {
    this._legendMark = predicate;
    this._applyMark();
    if (!predicate || !this._model) return 0;
    return this._model.items.filter(it => it.src && it.src.d && it.src.d.type !== 'region' && predicate(it.src.d)).length;
  }

  _applyMark() {
    const predicate = this._legendMark, model = this._model;
    if (!model || !this._plotItems) return;
    for (const el of this._plotItems.querySelectorAll('[data-i]')) {
      const d = model.items[+el.dataset.i]?.src?.d;
      el.classList.toggle('tl-match', !!predicate && (!d || d.type === 'region' || predicate(d)));   // thread runs and regions are context: not faded
    }
    this._plot.classList.toggle('tl-marking', !!predicate);
  }

  /** Marks a container in the memory plot (`{ t0, t1, bytes }`: its bytes over its life); null: none. */
  markContainer(container) {
    this._mark = container ? { t0: container.t0, t1: container.t1, bytes: container.bytes, space: container.space ?? 'host' } : null;
    if (this._model && this._model.memoryRow && this._view) this._drawWindow();
  }

  /** Removes the marker of a picked time. */
  clearLock() {
    this._lockedTime = null;
    this._placeLock();
  }
}
