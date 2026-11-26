// TreemapView.js — Treemap and Circle Packing (d3, experimental) of the timeline items, nested by region and sized by time or by Nodes > Size. It replaces the graph while
// `graph-mode` is one of HIERARCHY_MODES (treemap_model.js).
'use strict';
import { buildTimeTree, isHierarchyMode, pathTo, diveTarget, regionTarget, secondaryText, SECONDARY_LABELS, viewToShow, groupOf, shownIds, timeSpanOf } from './treemap_model.js';
import { UNKNOWN_MODE, callCategory } from './TraceDataProvider.js';
import { totalTime } from './aggregate.js';
import { reachedAt, orderOf } from './build_state.js';
import { indexDependences, dependenceArc } from './pack_edges.js';
import { showNodeGuideMenu, nodeLinkItems } from './guide_links.js';
import { regionColor, NOTE_ICON, noteColors, notesByNode } from './graph_style.js';
import { attachTooltip, nodeTooltipText } from './tooltip.js';
import { formatDuration } from './format.js';
import { parseColor, contrast } from './source_highlight.js';
import { wheelAction, wheelPan, wheelZoomFactor, ANIM_ZOOM_MS, freeRect, FLOATING_IDS, FIT_SETTLE_MS } from './panzoom.js';

// the gap between circles: PACK_GAP_SHARE of the median radius around it, within PACK_GAP_PX px at zoom 1
const PACK_GAP_SHARE = 0.12, PACK_GAP_PX = [0.25, 3];
const OUTLINE_FADE_MS = 150, OUTLINE_REST_MS = 120;   // the outlines of the regions around a hovered node
const PULSE_MS = 520;
// hover mark: false, a border as on regions; true, an enlarged copy (_lift) over its neighbours and arcs
const LIFT_HOVERED = false;
const LABEL_PX = 11, LABEL_MIN_PX = 7, MIN_CHARS = 4, ZOOM_RANGE = [0.5, 2000], DRAG_PX = 5;
const BLACK = { r: 0, g: 0, b: 0 }, WHITE = { r: 255, g: 255, b: 255 };
/** Black or white text, whichever contrasts more with `css`; `halo` is a weak outline of the other, for text that crosses shapes. */
const textOn = css => {
  const c = parseColor(css), dark = !c || contrast(c, BLACK) > contrast(c, WHITE);
  return dark ? { fill: '#000', halo: 'rgba(255,255,255,0.65)' } : { fill: '#fff', halo: 'rgba(0,0,0,0.65)' };
};
const NOTE_MIN_R = 12;   // px on the screen: a smaller circle has no note icons
const SVG = 'http://www.w3.org/2000/svg';
const el = (name, attrs = {}, parent) => {
  const e = document.createElementNS(SVG, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
};

export class TreemapView {
  /**
   * @param {HTMLElement} container
   * @param {{ provider: object }} options  provider: the TraceDataProvider that feeds the graph
   */
  constructor(container, options) {
    this._container = container;
    this._shadowId = 'hv-shadow-' + (TreemapView._count = (TreemapView._count || 0) + 1);
    this._provider = options.provider;
    this._model = null;
    this._focus = null;     // the region that the treemap shows (its id); null: the program
    this._selected = null;
    this._lastTimelineNodes = [];
    this._record = new Map();
    this._shapes = [];      // [{ el, data, labels }] of the leaves drawn, with the texts that are theirs: the legend marks them
    this._legendMark = null;     // what the legend marks: a predicate on the data of a leaf
    this.legend = null;     // the LegendView: hovering a leaf marks its entry
    this.notePick = null;   // (noteId, rect of its icon): a note icon of the packing was clicked; without it there are none
    this.noteItems = null;  // (nodeId, point of the click) → the items of a circle's menu for notes, { label, onClick }
    this._noteIcons = [];   // [{ icon, circle, at: its place among those of the circle }]
    this._circles = new Map();   // id -> { x, y, r, region } in the layout of the packing
    this._view = { x: 0, y: 0, k: 1 };   // the pan and zoom of the packing: screen = view.k * layout + (view.x, view.y)
    this._homed = true;   // not panned or zoomed since reset: a render fits the free area again
    this._labels = [];

    this._path = document.createElement('div');
    this._path.className = 'hv-path';
    this._plot = document.createElement('div');
    this._plot.className = 'hv-plot';
    container.append(this._path, this._plot);
    new ResizeObserver(() => this.render()).observe(this._plot);
    // at home, the packing is laid out again when a floating view resizes, as the graph is
    let settling = null;
    const followArea = () => {
      clearTimeout(settling);
      settling = setTimeout(() => {
        if (this.mode !== 'circle-packing' || !this.active || !this._homed) return;
        const a = this._area();
        if ([a.x, a.y, a.w, a.h].map(Math.round).join() !== this._areaKey) this.render();
      }, FIT_SETTLE_MS);
    };
    const floating = new ResizeObserver(followArea);
    for (const id of FLOATING_IDS) { const view = document.getElementById(id); if (view) floating.observe(view); }
    if (options.standalone) return;   // a subclass that has data of its own: it draws when told to, and follows nothing

    const p = this._provider;
    p.on('data', rawData => { this._lastTimelineNodes = p.lastTimelineNodes; this._deps = indexDependences(rawData?.edges || []); this.render(); });
    p.on('select', ev => {
      if (ev.source === 'treemap') return;
      const id = ev.focusId || ev.nodeId;
      this._mark(id);
      if (this.mode === 'circle-packing') { this.reveal(id); return; }   // a selection from another view: the packing shows it
      // a region (or an aggregated one, which is several): the treemap is rooted there
      const region = this._model && regionTarget(this._model.root, ev.allIds && ev.allIds.length > 1 ? ev.allIds : [id]);
      if (region && region.id !== (this._focus ?? 'root')) this._goto(region.kind === 'root' ? null : region.id);
      else if (!region) this.pulse(id);
    });
    p.on('clear', () => this._mark(null));
    p.on('notes', () => this._drawNotes());
    // the playback builds the packing (build_state.js)
    p.on('simframe', ev => { this._reached = reachedAt(ev.entries, ev.index); this._applyBuild(); });
    p.on('simend', () => { this._reached = null; this._applyBuild(); });
  }

  /** What an empty view says. */
  emptyMessage() { return 'No timed events to display.'; }

  get mode() { return this._provider.settings.get('graph-mode'); }
  get active() { return isHierarchyMode(this.mode); }

  /** The measure that sizes the items: undefined for time; Fixed: the same area for every call. */
  _measure() {
    const p = this._provider, mode = p.settings.get('node-size-call');
    if (mode === 'fixed') return () => 1;
    if (mode === 'duration-total' || p.dataValue(mode, {}) === UNKNOWN_MODE) return undefined;
    return d => { const v = p.dataValue(mode, d); return typeof v === 'number' && v > 0 ? v : 0; };
  }

  /** The setting that says what the items are grouped by. */
  _groupSetting() { return 'group-by'; }

  _buildModel(timelineNodes) {
    const settings = this._provider.settings;
    return buildTimeTree(timelineNodes, { measure: this._measure(), untraced: settings.get('untraced-time'), group: groupOf(settings.get(this._groupSetting())) });
  }

  /** The ids of the nodes that the view shows with the current settings: the source panes have badges for these. */
  shownIds() {
    const model = this._buildModel(this._provider.lastTimelineNodes);
    return model ? shownIds(model.root) : new Set();
  }

  render() {
    const c = this._plot;
    if (!this.active || !c.clientWidth || !c.clientHeight) return;
    if (typeof d3 === 'undefined') { c.textContent = 'd3 is not loaded'; return; }
    c.textContent = '';
    this._stopAnimation();
    this._shapes = [];
    this._record = new Map();   // leaf id -> its entry in _shapes
    this._noteIcons = [];
    this._model = this._buildModel(this._lastTimelineNodes);
    if (!this._model) {
      this._path.textContent = '';
      const msg = document.createElement('p');
      msg.className = 'hv-empty';
      msg.textContent = this.emptyMessage();
      c.appendChild(msg);
      return;
    }
    const treemap = this.mode === 'treemap', path = pathTo(this._model.root, this._focus ?? 'root') ?? [this._model.root];
    if (!pathTo(this._model.root, this._focus ?? 'root')) this._focus = null;
    this._frames = null;   // the layers of the last drawing
    this._pointed = null;
    this._shown = treemap ? path : [];
    this._drawPath(this._shown);
    const w = c.clientWidth, h = c.clientHeight;
    const svg = el('svg', { width: w, height: h, class: 'hv-svg' }, c);
    // the shadow of a lifted node: an SVG filter, as Safari does not apply CSS filters to SVG elements
    const shadow = el('filter', { id: this._shadowId, x: '-30%', y: '-30%', width: '160%', height: '170%' }, el('defs', {}, svg));
    this._blur = el('feGaussianBlur', { in: 'SourceAlpha', stdDeviation: 4, result: 'blur' }, shadow);
    el('feOffset', { in: 'blur', dy: 0, result: 'offset' }, shadow);
    el('feComponentTransfer', { in: 'offset', result: 'shadow' }, shadow).appendChild(el('feFuncA', { type: 'linear', slope: 0.55 }));
    const merge = el('feMerge', {}, shadow);
    el('feMergeNode', { in: 'shadow' }, merge);
    el('feMergeNode', { in: 'SourceGraphic' }, merge);
    svg.addEventListener('click', e => { if (e.target === svg && !this._dragged) this._clear(); });
    const g = el('g', {}, svg);
    this._labels = [];
    if (treemap) this._treemap(g, path[path.length - 1], w, h);
    else {
      const area = this._area();
      this._areaKey = [area.x, area.y, area.w, area.h].map(Math.round).join();
      if (this._homed) Object.assign(this._view, { x: area.x, y: area.y, k: 1 });
      this._pack(svg, g, this._model, area.w, area.h);
    }
    this._frames = {};   // above all nodes and labels, lowest first: SVG has no z-order, and a border under a neighbour is cut
    const frames = el('g', { class: 'hv-frames' }, g);
    // the arcs cross the borders; a lifted node lies over the arcs
    const layers = LIFT_HOVERED ? ['deps', 'match', 'sel', 'hov'] : ['match', 'sel', 'hov', 'deps'];
    for (const kind of layers) this._frames[kind] = el('g', { class: 'hv-frames-' + kind }, frames);
    for (const { data, labels } of this._shapes) if (data.hidden) for (const label of labels) label.classList.add('hv-hidden');
    this._mark(this._selected);
    this.markMatching(this._legendMark);
    this._drawNotes();
    this._applyBuild();
  }

  /** The id of the selected node, or null. */
  get selection() { return this._selected; }

  /** The box in the page of the icon of the note `id`, or null if it is not shown. */
  noteRect(id) {
    const found = this._noteIcons?.find(n => n.id === id && n.icon.style.display !== 'none');
    return found ? found.icon.getBoundingClientRect() : null;
  }

  /** Circle Packing: the icons of the notes on the rim of the circle of their node, those of the program on the outermost. */
  _drawNotes() {
    this._noteIcons = [];
    this._plot.querySelector('.hv-notes')?.remove();
    if (!this.active || this.mode !== 'circle-packing' || !this.notePick || !this._g?.isConnected) return;
    const layer = el('g', { class: 'hv-notes' }, this._g), dark = document.documentElement.classList.contains('dark-mode');
    for (const [id, notes] of notesByNode(this._provider.notes)) {
      const circle = id == null ? this._rootCircle : this._circles.get(id);
      if (!circle) continue;
      notes.forEach((note, at) => {
        const { fill, stroke } = noteColors(note.tint, dark);
        const icon = el('polygon', { points: NOTE_ICON.points, class: 'hv-note', fill, stroke }, layer);
        attachTooltip(icon, note.text || 'Empty note');
        icon.addEventListener('click', e => {
          e.stopPropagation();
          if (this._dragged) return;
          this.notePick(note.id, icon.getBoundingClientRect());
          if (note.anchor_id) this._mark(note.anchor_id);   // after the pick, which clears the selection: this view does not hear its own
        });
        this._noteIcons.push({ id: note.id, icon, circle, at });
      });
    }
    this._placeNotes();
  }

  /** Constant screen size; clockwise from the upper right, up to a quarter of the rim. */
  _placeNotes() {
    const k = this._view.k;
    for (const { icon, circle, at } of this._noteIcons) {
      const radius = circle.r * k, angle = -Math.PI / 4 + at * (NOTE_ICON.w + 2) / radius;
      const shown = radius >= NOTE_MIN_R && angle <= Math.PI / 4 && !circle.el.classList.contains('hv-unbuilt');
      icon.style.display = shown ? '' : 'none';
      if (!shown) continue;
      const x = circle.x + circle.r * Math.cos(angle) - NOTE_ICON.w / 2 / k, y = circle.y + circle.r * Math.sin(angle) - NOTE_ICON.h / 2 / k;
      icon.setAttribute('transform', `translate(${x},${y}) scale(${1 / k})`);
    }
  }

  /** Hides the circles that the playback has not reached: a node's, and a region's until a node inside it is there. The program and the groups stay. */
  _applyBuild() {
    if (this.mode !== 'circle-packing' || !this._parts) return;
    const reached = this._reached;
    const there = n => n.data.kind === 'item' && reached.node(n.data.id, orderOf(n.data.data));
    for (const { node, els } of this._parts) {
      const hidden = !!reached && !(node.data.kind === 'item' ? there(node) : node.descendants().some(there));
      for (const e of els) e.classList.toggle('hv-unbuilt', hidden);
    }
    this._placeNotes();
    this._drawDeps();
  }

  /** Hover on node `id`, or off it (null); its dependences go after a short delay. */
  _pointAt(id) {
    clearTimeout(this._pointTimer);
    const point = () => { this._pointed = id; this._drawDeps(); };
    if (id == null) this._pointTimer = setTimeout(point, OUTLINE_REST_MS); else point();
  }

  /** Circle Packing: the dependences into and out of the node under the pointer, else the selected one, to the circles that are shown. */
  _drawDeps() {
    const group = this._frames?.deps;
    if (!group) return;
    group.textContent = '';
    if (this.mode !== 'circle-packing') return;
    const id = this._pointed ?? this._selected;
    const shown = node => { const c = this._circles.get(node); return c && !c.el.classList.contains('hv-unbuilt') ? c : null; };
    if (id == null || !shown(id)) return;
    for (const { source, target } of this._deps?.get(id) || []) {
      const from = shown(source), to = shown(target), arc = from && to && dependenceArc(from, to, this._view.k);
      if (!arc) continue;
      const way = target === id ? 'hv-dep-in' : 'hv-dep-out';
      el('path', { d: arc.line, class: 'hv-dep-halo', 'vector-effect': 'non-scaling-stroke' }, group);
      el('path', { d: arc.line, class: 'hv-dep ' + way, 'vector-effect': 'non-scaling-stroke' }, group);
      el('path', { d: arc.head, class: 'hv-dep-head ' + way }, group);
    }
  }

  /**
   * The header: the regions from the program to the one shown, each a way back; then, lighter, `ghost`: the nodes below it on the way to the selected or hovered node (a hover
   * replaces the selection's). The ghost's regions are links too.
   */
  _drawPath(path, ghost = []) {
    this._path.textContent = '';
    this._path.style.display = path.length ? '' : 'none';
    const sep = () => this._path.append(Object.assign(document.createElement('span'), { className: 'hv-sep', textContent: '›' }));
    const segment = (n, goes, classes) => {
      const seg = document.createElement(goes ? 'button' : 'span');
      seg.className = 'hv-seg ' + classes;
      seg.textContent = n.label;
      attachTooltip(seg, n.label);
      if (goes) seg.addEventListener('click', () => this._goto(n.kind === 'root' ? null : n.id));
      if (classes.includes('hv-ghost')) {
        seg.addEventListener('mouseenter', () => this._outlineRegion(n.id));
        seg.addEventListener('mouseleave', () => this._outlineRegion(null));
      }
      this._path.appendChild(seg);
    };
    path.forEach((n, i) => {
      if (i) sep();
      segment(n, i < path.length - 1, i === path.length - 1 ? 'hv-here' : '');
    });
    for (const n of ghost) {
      sep();
      segment(n, n.kind === 'region' || n.kind === 'group', 'hv-ghost');
    }
    const trailer = this._trailer(path);
    if (trailer.length) this._path.append(...trailer);
  }

  /**
   * The header's right end: the shown node's time with each instant counted once, else its time span (position in the tooltip). Overridable.
   */
  _trailer(path) {
    if (!this._model || !path.length) return [];
    const span = timeSpanOf(path[path.length - 1], this._model);
    if (!span) return [];
    const float = Object.assign(document.createElement('span'), { className: 'hv-float' });
    const length = this._model.root.exclusive ? path[path.length - 1].value : span[1] - span[0];
    const text = Object.assign(document.createElement('span'), { className: 'hv-total', textContent: formatDuration(length) });
    attachTooltip(text, `+${formatDuration(span[0] - this._model.start)} to +${formatDuration(span[1] - this._model.start)}`);
    float.append(text);
    return [float];
  }

  /** The nodes below the shown region on the way to the node `id`; none if it is not below it. */
  _ghostOf(id) {
    const path = id ? pathTo(this._model.root, id) : null, shown = this._shown;
    return path && shown.length && path.length >= shown.length && path[shown.length - 1].id === shown[shown.length - 1].id ? path.slice(shown.length) : [];
  }

  /** The header continues to the hovered node and the regions around it are outlined; null: the header is for the selection again. */
  _hover(node, ancestors) {
    this._outline([]);
    this._drawPath(this._shown, this._ghostOf(node ? node.id : this._selected));
    if (node) this._outline(ancestors);
  }

  /**
   * The outlines of the layout boxes `boxes` (d3 nodes), replacing the earlier ones. Outlines fade in and out, and the same boxes stay, so that a pointer
   * crossing the gaps between nodes does not flicker them: they go after a short rest.
   */
  _outline(boxes) {
    clearTimeout(this._outlineTimer);
    const frames = this._plot.querySelector('.hv-frames');
    if (!frames) return;
    const current = frames.querySelector('.hv-outlines:not(.hv-fading)');
    const fade = g => { if (!g) return; g.classList.add('hv-fading'); g.style.opacity = '0'; setTimeout(() => g.remove(), OUTLINE_FADE_MS + 60); };
    if (!boxes.length) { this._outlineTimer = setTimeout(() => fade(current), OUTLINE_REST_MS); return; }
    const half = 1.5;   // the border is inside the box, or the plot's edge cuts it
    const key = boxes.map(a => [a.x0, a.y0, a.x1, a.y1].join(',')).join(';');
    if (current && current.dataset.key === key) return;
    fade(current);
    const g = el('g', { class: 'hv-outlines' });
    g.dataset.key = key;
    g.style.opacity = '0';
    for (const a of boxes) el('rect', { x: a.x0 + half, y: a.y0 + half, width: Math.max(0, a.x1 - a.x0 - 2 * half), height: Math.max(0, a.y1 - a.y0 - 2 * half) }, g);
    frames.insertBefore(g, frames.firstChild);   // under the borders and the lifted node
    void g.getBoundingClientRect();   // the transition starts from here
    g.style.opacity = '1';
  }

  /** Outlines the region or group `id` (a name of the header's continuation under the pointer); null: none. */
  _outlineRegion(id) {
    const box = id != null && this._regionRects && this._regionRects.get(id);
    this._outline(box ? [box] : []);
  }

  _goto(id) {
    this._focus = id;
    this.render();
  }

  /** One region down toward the selected node (the selected region itself as the last step); whether it went. */
  dive() {
    if (!this._model || !this._selected) return false;
    const next = diveTarget(this._model.root, this._focus ?? 'root', this._selected);
    if (next) this._goto(next.id);
    return !!next;
  }

  /** One region up; whether it went. */
  surface() {
    if (!this._model || this._focus == null) return false;
    const path = pathTo(this._model.root, this._focus);
    this._goto(!path || path.length < 3 ? null : path[path.length - 2].id);
    return true;
  }

  _color(d) {
    const p = this._provider, mode = p.settings.get('node-color-call');
    if (mode === 'pattern') return p.patternColor(callCategory(d)) || '#778';
    if (mode === 'backend' && d.type === 'skeleton_call') return p.backendColor(d.backend) || '#778';
    return p.spectrumColor(p.normFromData('node-color-call', d));
  }

  /**
   * The label of a rectangle: along its width, or up its height if that leaves more room. LABEL_PX if it fits, down to LABEL_MIN_PX, then cut with an ellipsis to MIN_CHARS characters;
   * none if that does not fit.
   */
  _text(g, d, x, y, w, h, fill, rows = []) {
    const chars = [...d.label].length;
    if (!this._charW) {   // the font is monospace: one measure for all labels
      const probe = el('text', { class: 'hv-label' }, g);
      probe.textContent = 'MMMMMMMMMM';
      this._charW = probe.getComputedTextLength() / 10;
      probe.remove();
    }
    const fit = (room, across) => {
      if (across < LABEL_MIN_PX + 3) return null;
      let px = Math.min(LABEL_PX, LABEL_PX * room / (this._charW * chars)), n = chars;
      if (px < LABEL_MIN_PX) { px = LABEL_MIN_PX; n = Math.floor(room / (this._charW * LABEL_MIN_PX / LABEL_PX)); }
      return n < Math.min(MIN_CHARS, chars) ? null : { px: Math.min(px, across - 3), n };
    };
    const across = fit(w - 6, h), up = fit(h - 6, w);
    // along the width unless up the height gives the text more room
    const vertical = up && (!across || up.px > across.px || (up.px === across.px && up.n > across.n));
    const f = vertical ? up : across;
    if (!f) return;
    const ink = textOn(fill).fill;
    const line = (text, px, cls, at) => {   // at: the baseline across the lines, and where along the text it starts
      const t = el('text', { x: vertical ? at.across : x + 3, y: vertical ? y + h - 3 : at.across, 'font-size': px, class: cls }, g);
      this._record.get(d.id)?.labels.push(t);
      if (vertical) t.setAttribute('transform', `rotate(-90 ${at.across} ${y + h - 3})`);   // the bottom-left corner: the text starts there and reads upward
      t.textContent = text; t.style.fill = ink;
    };
    const first = vertical ? x + 3 + f.px * 0.8 : y + 3 + f.px * 0.8;
    line(f.n >= chars ? d.label : d.label.slice(0, f.n - 1) + '\u2026', f.px, 'hv-label', { across: first });
    // the rows under the name, smaller, one line each (one column when vertical), as many as fit
    const px2 = Math.max(LABEL_MIN_PX - 1, Math.round(f.px * 0.85 * 10) / 10), limit = (vertical ? x + w : y + h) - 1;
    const room = (vertical ? h : w) - 6, capacity = Math.floor(room / (this._charW * px2 / LABEL_PX));
    let at = first;
    for (const row of rows) {
        const total = [...row].length;
        at += px2 * 1.15;
        if (at + px2 * 0.25 > limit || capacity < Math.min(MIN_CHARS, total)) return;
        line(capacity >= total ? row : row.slice(0, capacity - 1) + '\u2026', px2, 'hv-label hv-label2', { across: at });
    }
  }

  /** The area's value as text, for the value row: the time, or the number that Size measures. */
  _valueText(node) {
    if (!this._measure()) return formatDuration(node.value);
    if (this._provider.settings.get('node-size-call') === 'fixed') return formatDuration(totalTime(node.data));   // the area is the same for all: the row has the time
    const v = node.value;
    return v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'k' : String(Math.round(v * 100) / 100);
  }

  /** The rows under a leaf's name that Nodes > Extra Labels has on, in its order; none for a node that is not a call. */
  _rows(node) {
    if (node.kind !== 'item') return [];
    const settings = this._provider.settings;
    return SECONDARY_LABELS.filter(mode => settings.get('label-' + mode)).map(mode => secondaryText(mode, node.data, this._valueText(node))).filter(Boolean);
  }

  _leaf(shape, node) {
    shape.setAttribute('data-id', node.id);
    shape.setAttribute('class', node.kind === 'other' ? 'hv-other' : 'hv-item');
    // inside a region that is collapsed in the graph: faded, as in the timeline
    if (node.hidden || node.data?.hidden) shape.classList.add('hv-hidden');
    if (node.kind === 'item') {
      shape.style.fill = this._color(node.data);
      shape.addEventListener('click', e => { e.stopPropagation(); if (!this._dragged) this._select(node.id); });
      const record = { el: shape, data: node.data, labels: [] };
      this._shapes.push(record);
      this._record.set(node.id, record);
      // the legend entry that this leaf is coloured by (1:1) while the pointer is on it
      shape.addEventListener('mouseenter', () => { this._border('hov', [shape]); this._pointAt(node.id); if (this.legend) this.legend.highlightKey(this.legend.swatchKeyOf(node.data)); });
      shape.addEventListener('mouseleave', () => { this._border('hov', []); this._pointAt(null); if (this.legend) this.legend.clearHighlight(); });
    }
    // untraced time is background
    else shape.addEventListener('click', e => { e.stopPropagation(); if (!this._dragged) this._clear(); });
    attachTooltip(shape, () => this._tip(node));
    if (node.kind === 'item') shape.addEventListener('contextmenu', e => this._nodeMenu(e, node));
  }

  /** The menu of a node or region of the model: its notes, in Circle Packing, and its links to the user guide. */
  _nodeMenu(event, node) {
    const notes = this.mode === 'circle-packing' && this.noteItems ? this.noteItems(node.id, { x: event.clientX, y: event.clientY }) : [];
    // a diagram with a menu of its own (graph.js) shows the node's items in it
    const own = this.viewMenu ? notes.concat(nodeLinkItems(node.data)) : [];
    if (own.length && this.viewMenu(event.clientX, event.clientY, own)) {
      event.preventDefault();
      event.stopPropagation();   // not the menu of the view as well
      return;
    }
    showNodeGuideMenu(event, node.data, notes);
  }

  /** The tooltip: the graph's for a node, then, if the area is not time, what it measures. */
  _tip(node) {
    if (node.kind === 'other') return 'untraced\n' + formatDuration(node.value);
    const mode = this._provider.settings.get('node-size-call');
    if (node.kind === 'group') return `${node.label}\n${node.children.length} ${node.children.length === 1 ? 'node' : 'nodes'}\n${this._valueText(node)}`;
    // an item that ran with others has a part of its time in the area
    const part = this._model?.root.exclusive && totalTime(node.data) - node.value > 0.5 ? `\nshown    ${formatDuration(node.value)}` : '';
    return nodeTooltipText(node.data) + part + (this._measure() && mode !== 'fixed' ? `\n${mode.replace(/^ctr-/, '').replace(/-/g, ' ')}  ${Math.round(node.value * 100) / 100}` : '');
  }

  _treemap(g, root, w, h) {
    const h0 = d3.hierarchy(root).sum(d => d.children ? 0 : d.value);
    d3.treemap().size([w, h]).tile(d3.treemapSquarify).paddingInner(2).paddingOuter(0).round(true)(h0);
    this._regionRects = new Map(h0.descendants().filter(n => n.data.kind === 'region' || n.data.kind === 'group').map(n => [n.data.id, n]));   // not drawn: outlined and pulsed to show where they are
    for (const n of h0.leaves()) {
      const x = n.x0, y = n.y0, rw = n.x1 - n.x0, rh = n.y1 - n.y0;
      const r = el('rect', { x, y, width: rw, height: rh }, g);
      this._leaf(r, n.data);
      // one that fills the plot, as the root does, holds every node: no outline
      const around = n.ancestors().slice(1).filter(a => a.x1 - a.x0 < w || a.y1 - a.y0 < h);
      r.addEventListener('mouseenter', () => this._hover(n.data, around));
      r.addEventListener('mouseleave', () => this._hover(null));
      if (n.data.kind === 'item') this._text(g, n.data, x, y, rw, rh, this._color(n.data.data), this._rows(n.data));
    }
  }

  _pack(svg, g, { root }, w, h) {
    // untraced time has no area in a packing
    const prune = n => ({ ...n, children: n.children && n.children.filter(c => c.kind !== 'other').map(prune) });
    const h0 = d3.hierarchy(prune(root)).sum(d => d.children ? 0 : d.value);
    // d3 calls this when the children of `node` have their radii, in its units; the root's radius is the scale to pixels (a pixel is 1 / (2 k) of a unit)
    const gap = node => {
      const radii = node.children.map(c => c.r).sort((a, b) => a - b), k = h0.r / Math.min(w, h);
      return Math.max(PACK_GAP_PX[0], Math.min(PACK_GAP_PX[1], PACK_GAP_SHARE * radii[radii.length >> 1] / (2 * k)));
    };
    d3.pack().size([w, h]).padding(gap)(h0);
    this._circles = new Map();
    this._g = g;
    this._parts = [];   // { node (of the layout), els }: what a playback that builds the packing shows and hides
    const parts = new Map();
    for (const n of h0.descendants()) {
      if (n.data.kind === 'region' || n.data.kind === 'item')   // a group is not a node: it is not shown by a selection
        this._circles.set(n.data.id, { x: n.x, y: n.y, r: n.r, region: n.data.kind === 'region', parent: n.parent ? { x: n.parent.x, y: n.parent.y, r: n.parent.r } : null });
      const circle = el('circle', { cx: n.x, cy: n.y, r: n.r, 'vector-effect': 'non-scaling-stroke' }, g);
      const drawn = this._circles.get(n.data.id);
      if (drawn) drawn.el = circle;
      if (n.data.kind === 'root') this._rootCircle = { x: n.x, y: n.y, r: n.r, el: circle };
      if (n.data.kind === 'region' || n.data.kind === 'group' || n.data.kind === 'root') {   // also one without calls left
        circle.setAttribute('class', 'hv-region');
        attachTooltip(circle, () => n.data.kind === 'root' ? 'program' : this._tip(n.data));
        // the shade of the region in the graph, by depth
        if (n.data.kind !== 'root') circle.style.fill = regionColor(n.data.data ? (n.data.data.region_depth ?? n.depth - 1) : n.depth - 1, document.documentElement.classList.contains('dark-mode'));
        if (n.data.kind === 'region') {
          circle.setAttribute('data-id', n.data.id);
          circle.addEventListener('mouseenter', () => this._border('hov', [circle]));
          circle.addEventListener('mouseleave', () => this._border('hov', []));
          circle.addEventListener('contextmenu', e => this._nodeMenu(e, n.data));
        }
        circle.addEventListener('click', e => { e.stopPropagation(); if (this._dragged) return; if (n.data.kind === 'region') this._select(n.data.id); else if (n.data.kind === 'root') this._clear(); });
      } else this._leaf(circle, n.data);
      if (n.data.kind === 'region' || n.data.kind === 'item') { const part = { node: n, els: [circle] }; this._parts.push(part); parts.set(n, part); }
    }
    // labels after the circles so that none is covered; a region's at the top of its circle
    for (const n of h0.descendants()) {
      if (n.data.kind === 'root' || (n.data.kind !== 'region' && n.data.kind !== 'group' && n.data.kind !== 'item')) continue;
      const region = n.data.kind !== 'item', t = el('text', { class: region ? 'hv-label hv-region-label' : 'hv-label hv-center', x: n.x, y: n.y }, g);
      t.textContent = n.data.label;
      if (!region) this._record.get(n.data.id)?.labels.push(t);
      parts.get(n)?.els.push(t);
      const ink = textOn(region ? regionColor(n.data.data ? (n.data.data.region_depth ?? n.depth - 1) : n.depth - 1, document.documentElement.classList.contains('dark-mode')) : this._color(n.data.data));
      t.style.fill = ink.fill;
      if (region) { t.style.stroke = ink.halo; t.style.paintOrder = 'stroke'; }   // a region's label can reach over the circles inside it
      const chars = [...n.data.label].length, rows = region ? [] : this._rows(n.data);
      const subs = rows.map(text => {
        const t2 = el('text', { class: 'hv-label hv-label2 hv-center', x: n.x, y: n.y }, g);
        t2.textContent = text; t2.style.fill = ink.fill;
        this._record.get(n.data.id)?.labels.push(t2);
        parts.get(n)?.els.push(t2);
        return { t: t2, text, shown: text, chars: [...text].length };
      });
      this._labels.push({ t, x: n.x, y: n.y, r: n.r, region, text: n.data.label, shown: n.data.label, chars, charW: t.getComputedTextLength() / chars, subs });
    }
    this._bindView(svg, g);
    this._applyView(g);
  }

  /** Pan (drag, wheel) and zoom (Ctrl/Cmd wheel, or the wheel per View > Graph > Scroll Behaviour) of the packing. */
  _bindView(svg, g) {
    const v = this._view;
    let drag = null;
    svg.addEventListener('wheel', e => {
      e.preventDefault();
      this._stopAnimation();
      this._homed = false;
      const r = svg.getBoundingClientRect();
      if (wheelAction(e) === 'zoom') {
        const k = Math.max(ZOOM_RANGE[0], Math.min(ZOOM_RANGE[1], v.k * wheelZoomFactor(e.deltaY, e.deltaMode, r.height))), px = e.clientX - r.left, py = e.clientY - r.top;
        v.x = px - (px - v.x) * k / v.k; v.y = py - (py - v.y) * k / v.k; v.k = k;
      } else {
        const p = wheelPan(e, r.height);
        v.x += p.x; v.y += p.y;
      }
      this._applyView(g);
    }, { passive: false });
    svg.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      this._stopAnimation();
      drag = { x: e.clientX, y: e.clientY, vx: v.x, vy: v.y, moved: false };
    });
    svg.addEventListener('pointermove', e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < DRAG_PX) return;
      if (!drag.moved) { drag.moved = true; svg.setPointerCapture(e.pointerId); svg.classList.add('hv-panning'); }
      v.x = drag.vx + dx; v.y = drag.vy + dy;
      this._homed = false;
      this._applyView(g);
    });
    const end = e => {
      if (drag && drag.moved) { svg.releasePointerCapture?.(e.pointerId); svg.classList.remove('hv-panning'); this._dragged = true; setTimeout(() => { this._dragged = false; }); }
      drag = null;
    };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
  }

  /**
   * The transform and the labels. A label's size on screen does not change with the zoom; its room does: LABEL_PX if it fits, down to LABEL_MIN_PX, then cut with an ellipsis
   * to MIN_CHARS characters. A region's label, at the top of its circle, has the chord there. The text outline is a fixed width on screen.
   */
  _applyView(g) {
    this._applyViewNow(g);
    this._placeNotes();
    this._syncLift();
    this._drawDeps();   // the arrowheads keep their size on the screen
  }

  _applyViewNow(g) {
    const { x, y, k } = this._view;
    g.setAttribute('transform', `translate(${x},${y}) scale(${k})`);
    for (const l of this._labels) {
      const rs = l.r * k;                                                    // the radius on the screen
      const room = l.region ? 2 * Math.sqrt(2 * rs * (LABEL_PX + 2)) : 1.9 * rs;
      let px = Math.min(LABEL_PX, LABEL_PX * room / (l.charW * l.chars)), chars = l.chars;
      if (px < LABEL_MIN_PX) {
        px = LABEL_MIN_PX;
        chars = Math.floor(room / (l.charW * LABEL_MIN_PX / LABEL_PX));
      }
      for (const sub of l.subs) sub.t.style.display = 'none';
      if (chars < Math.min(MIN_CHARS, l.chars)) { l.t.style.display = 'none'; continue; }
      const text = chars >= l.chars ? l.text : l.text.slice(0, chars - 1) + '…';
      if (text !== l.shown) { l.t.textContent = text; l.shown = text; }
      l.t.style.display = '';
      l.t.setAttribute('font-size', px / k);
      if (l.region) l.t.style.strokeWidth = 2 / k + 'px';
      let baseline = l.region ? l.y - l.r + (px + 2) / k : l.y + px / 3 / k;
      // the rows under the name, smaller, as many as fit the circle (the lines are centred together)
      if (l.subs.length) {
        const px2 = Math.max(LABEL_MIN_PX - 1, px * 0.85), step = px2 * 1.15;
        const fits = Math.max(0, Math.min(l.subs.length, Math.floor((1.4 * rs - px) / step)));
        const height = px + fits * step, chord = 1.7 * Math.sqrt(Math.max(0, rs * rs - (height / 2) * (height / 2)));
        const capacity = Math.floor(chord / (l.charW * px2 / LABEL_PX));
        let shown = 0;
        for (const sub of l.subs.slice(0, fits)) {
          if (capacity < Math.min(MIN_CHARS, sub.chars)) break;
          const text2 = capacity >= sub.chars ? sub.text : sub.text.slice(0, capacity - 1) + '…';
          if (text2 !== sub.shown) { sub.t.textContent = text2; sub.shown = text2; }
          sub.t.style.display = '';
          sub.t.setAttribute('font-size', px2 / k);
          shown++;
        }
        if (shown) {
          const total = px + shown * step;
          baseline = l.y + (-total / 2 + px * 0.8) / k;
          l.subs.slice(0, shown).forEach((sub, i) => sub.t.setAttribute('y', baseline + (i + 1) * step / k));
        }
      }
      l.t.setAttribute('y', baseline);
    }
  }

  /** Pans and zooms the packing to the node `id` unless it is in view; not for a node that it does not show. */
  reveal(id) {
    const circle = this._circles.get(id), plot = this._plot;
    if (!circle || !this._g || !plot.clientWidth) return;
    const area = this._area();
    const target = viewToShow(circle, area, this._view, { range: ZOOM_RANGE });
    if (target) this._animateTo(target);
    else this.pulse(id);   // no need to move: "here I am"
  }

  /** A ring over the node `id` that swells, shrinks and fades, to show where it is. Not for an undrawn node, or with reduced motion. */
  pulse(id) {
    let shape = this._plot.querySelector(`[data-id="${id}"]`), parent = shape && shape.parentNode, swell;
    const region = this.mode === 'treemap' && !shape && this._regionRects && this._regionRects.get(id);   // the Treemap draws no region: a ring over its area
    if (region) {
      parent = this._plot.querySelector('svg > g');
      if (!parent) return;
      const half = 2;   // inside the box: at the edge of the plot the border would be cut
      shape = el('rect', { x: region.x0 + half, y: region.y0 + half, width: Math.max(0, region.x1 - region.x0 - 2 * half), height: Math.max(0, region.y1 - region.y0 - 2 * half) });
      swell = 1 + Math.min(0.25, 24 / Math.max(region.x1 - region.x0, region.y1 - region.y0, 1));   // a large region swells by a few pixels, as a rectangle of the treemap does
    }
    if (!shape || shape.classList.contains('hv-other') || !shape.animate || (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches)) return;
    const ring = region ? shape : shape.cloneNode(false);
    ring.removeAttribute('data-id');
    ring.setAttribute('class', 'hv-pulse');
    ring.removeAttribute('style');
    parent.appendChild(ring);
    swell = swell ?? (shape.tagName === 'circle' ? 1.7 : 1.25);   // a rectangle of the treemap is as wide as its neighbours: it swells less
    ring.animate([{ transform: 'scale(1)', opacity: 1 }, { transform: `scale(${swell})`, opacity: 0.9, offset: 0.4 }, { transform: 'scale(1)', opacity: 0 }],
                 { duration: PULSE_MS, easing: 'ease-in-out' }).onfinish = () => ring.remove();
  }

  _stopAnimation() {
    if (this._frame) cancelAnimationFrame(this._frame);
    this._frame = 0;
  }

  /** A smooth move to the view `to` (zoom eased in its logarithm), which a wheel or drag ends. */
  _animateTo(to) {
    this._stopAnimation();
    this._homed = false;
    const from = { ...this._view }, start = performance.now(), g = this._g, v = this._view;
    const step = now => {
      const t = Math.min(1, (now - start) / ANIM_ZOOM_MS), e = 1 - Math.pow(1 - t, 3);
      v.k = Math.exp(Math.log(from.k) + (Math.log(to.k) - Math.log(from.k)) * e);
      v.x = from.x + (to.x - from.x) * e;
      v.y = from.y + (to.y - from.y) * e;
      this._applyView(g);
      this._frame = t < 1 ? requestAnimationFrame(step) : 0;
    };
    this._frame = requestAnimationFrame(step);
  }

  /** The part of the plot that the floating views of the beta page leave free (what is docked is outside it); the whole plot elsewhere. */
  _area() {
    // the packing is a circle; the treemap fills any area
    const plot = this._plot, free = freeRect(plot, true, this.mode === 'circle-packing' ? () => ({ w: 1, h: 1 }) : undefined);
    return free ? { x: free.x1, y: free.y1, w: free.x2 - free.x1, h: free.y2 - free.y1 } : { x: 0, y: 0, w: plot.clientWidth, h: plot.clientHeight };
  }

  /** The packing's pan and zoom back to the whole, in the free area. */
  resetView() {
    this._homed = true;
    this.render();
  }

  /** Marks the leaves whose data the predicate takes (what the hovered or locked legend entry stands for) and fades the others; null: none. Returns how many are marked. */
  markMatching(predicate) {
    this._legendMark = predicate;
    let count = 0;
    for (const { el: shape, data, labels } of this._shapes) {
      const on = !!predicate && predicate(data);
      shape.classList.toggle('hv-match', on);
      for (const part of [shape, ...labels]) part.classList.toggle('hv-dim', !!predicate && !on);   // the whole node fades: the name and the rows too
      if (on) count++;
    }
    this._plot.classList.toggle('hv-marking', !!predicate);
    this._border('match', this._shapes.filter(s => s.el.classList.contains('hv-match')).map(s => s.el));
    return count;
  }

  _select(id) {
    this._selected = id;
    this._mark(id);
    this._provider._emit('select', { nodeId: id, source: 'treemap' });
  }

  _clear() {
    if (this.legend) this.legend.releaseMark();   // a click on the background ends a mark that the legend keeps, as in the graph
    this._selected = null;
    this._mark(null);
    this._provider._emit('clear', { background: true });
  }

  /** Draws the borders of `shapes` as kind `kind` ('match': a legend mark, 'sel': the selection, 'hov': the pointer; later kinds are on top). */
  _border(kind, shapes) {
    const group = this._frames && this._frames[kind];
    if (!group) return;
    if (kind === 'hov') return this._hoverBorder(group, shapes);
    group.textContent = '';
    for (const shape of shapes) {
      const f = shape.cloneNode(false);
      f.removeAttribute('data-id');
      f.removeAttribute('style');
      f.setAttribute('class', 'hv-frame hv-frame-' + kind);
      group.appendChild(f);
    }
  }

  /**
   * The pointer's mark (LIFT_HOVERED says which for a node). It fades in and out, and stays for a short rest after the pointer leaves, so that crossing the gap between
   * two nodes does not flicker it; the same node keeps it.
   */
  _hoverBorder(group, shapes) {
    clearTimeout(this._hoverTimer);
    const current = [...group.children].filter(c => !c.classList.contains('hv-fading'));
    const fade = els => els.forEach(e => {
      if (this._lifted && this._lifted.el === e) this._lifted = null;
      e.classList.add('hv-fading');
      e.style.opacity = '0';
      setTimeout(() => e.remove(), OUTLINE_FADE_MS + 60);
    });
    if (!shapes.length) { this._hoverTimer = setTimeout(() => fade(current), OUTLINE_REST_MS); return; }
    const id = shapes[0].getAttribute('data-id');
    if (current.length && current[0].dataset.id === id) return;
    fade(current);
    for (const shape of shapes) {
      let mark;
      if (LIFT_HOVERED && shape.classList.contains('hv-item')) mark = this._lift(group, shape);
      else {
        mark = shape.cloneNode(false);
        mark.removeAttribute('data-id');
        mark.removeAttribute('style');
        mark.setAttribute('class', 'hv-frame hv-frame-hov');
        group.appendChild(mark);
      }
      mark.dataset.id = id;
      mark.style.opacity = '0';
      void mark.getBoundingClientRect();   // the transition starts from here
      mark.style.opacity = '1';
    }
  }

  /** The hovered node as a copy, name and rows included, a little larger and with a shadow, over its neighbours: the pointer's mark for a node (a region has a border). */
  _lift(group, shape) {
    const lift = el('g', { class: 'hv-lift' }, group);
    const copy = shape.cloneNode(false);
    copy.setAttribute('filter', `url(#${this._shadowId})`);   // on the shape only: filtered text is rasterized and looks lighter
    copy.removeAttribute('data-id');
    copy.setAttribute('class', 'hv-lifted');
    copy.style.fill = shape.style.fill;
    lift.appendChild(copy);
    const record = this._record.get(shape.getAttribute('data-id')), originals = record ? record.labels : [];
    const box = shape.getBBox();
    this._lifted = { el: lift, pairs: originals.map(label => { const c = label.cloneNode(true); lift.appendChild(c); return [label, c]; }), side: Math.max(box.width, box.height, 1) };
    lift.style.transformOrigin = `${box.x + box.width / 2}px ${box.y + box.height / 2}px`;
    this._syncLift(false);
    void lift.getBoundingClientRect();   // the transition starts from here
    this._syncLift(true);
    return lift;
  }

  /**
   * The lifted copy follows the zoom of the packing as the nodes do: its text takes the size and place that the original's has (they are in screen size), and the shadow and
   * the enlargement are the same on the screen at any zoom. `grown`: the enlarged state (false: the state that it grows from).
   */
  _syncLift(grown = true) {
    const lifted = this._lifted;
    if (!lifted || !lifted.el.isConnected) return;
    const k = this._view.k;
    for (const [from, to] of lifted.pairs) {
      for (const name of ['font-size', 'x', 'y']) { const v = from.getAttribute(name); if (v !== null) to.setAttribute(name, v); }
      to.style.display = from.style.display;
      if (to.textContent !== from.textContent) to.textContent = from.textContent;
    }
    this._blur.setAttribute('stdDeviation', 4 / k);
        lifted.el.style.transform = `scale(${grown ? Math.max(1.03, Math.min(1.25, 1 + 8 / (lifted.side * k))) : 1})`;
  }

  _mark(id) {
    this._selected = id;
    for (const s of this._plot.querySelectorAll('[data-id]'))
      s.classList.toggle('hv-selected', s.getAttribute('data-id') === id);
    const selected = id != null && this._plot.querySelector(`[data-id="${id}"]`);
    this._border('sel', selected ? [selected] : []);
    this._drawDeps();
    if (this._model && this._shown && this._shown.length) this._drawPath(this._shown, this._ghostOf(id));
  }
}
