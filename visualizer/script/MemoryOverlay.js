// MemoryOverlay.js — treemap of the containers live at a time picked in the memory plot: all memories side by side, colored by coherency state.
'use strict';
import { TreemapView } from './TreemapView.js';
import { spacesTree, memoryAt, formatBytes, stateAt } from './timeline/memory.js';
import { COHERENCY_COLORS } from './timeline/style.js';
import { formatDuration } from './format.js';
import { attachTooltip } from './tooltip.js';

/** The treemap of the containers holding memory at a time. A block is not a node of the graph: a click marks it here and tells no other view. */
class MemoryTreemap extends TreemapView {
  constructor(container, provider, onHover, onGhost) {
    super(container, { provider, standalone: true });
    this._snapshot = null;
    this._onGhost = onGhost || null;   // (the node under the pointer, or null): what the header says of it
    this._onHover = onHover || null;   // (the data of the container under the pointer, or null)
  }

  get mode() { return 'treemap'; }
  get active() { return true; }

  /** `{ spaces, time, start }` (timeline/memory.js: spacesTree). */
  setSnapshot(snapshot) {
    this._snapshot = snapshot;
    this._focus = null;
    this._selected = null;
  }

  emptyMessage() { return 'No memory is held at this time.'; }

  /** The tree of the containers; its root label, the header's first name, has the time. */
  _buildModel() {
    const s = this._snapshot, model = s && spacesTree(s.spaces, s.time, s.start);
    if (model) model.root.label = '+' + formatDuration(s.time - s.start);
    return model;
  }

  /** The header's right end: the total held at the time and the button that closes the overlay. */
  _trailer() { return this.trailer ? this.trailer() : []; }

  /** Color: coherency state. */
  _color(d) { return COHERENCY_COLORS[d.state] ?? '#8a8fa8'; }

  _valueText(node) { return formatBytes(node.value); }

  _rows(node) {
    if (node.kind !== 'item') return [];
    return [formatBytes(node.value), elements(node.data.range)].filter(Boolean);
  }

  /** Memories side by side, stacked in a tall view; leaf order is kept. */
  _treemap(g, root, w, h) {
    const h0 = d3.hierarchy(root).sum(d => d.children ? 0 : d.value), apart = w >= h ? d3.treemapDice : d3.treemapSlice;
    d3.treemap().size([w, h]).tile((node, ...box) => (node.data.kind === 'root' ? apart : d3.treemapSquarify)(node, ...box))
      .paddingInner(node => node.data.kind === 'root' ? SPACE_GAP : 2).paddingTop(node => node.data.kind === 'group' ? TITLE_H : 0).round(true)(h0);
    this._regionRects = new Map();
    for (const group of h0.descendants().filter(n => n.data.kind === 'group')) {
      const title = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      Object.entries({ class: 'mo-space', x: group.x0 + 2, y: group.y0 + TITLE_H - 4 }).forEach(([k, v]) => title.setAttribute(k, v));
      title.textContent = group.data.label;
      g.appendChild(title);
    }
    for (const n of h0.leaves()) {
      const x = n.x0, y = n.y0, rw = n.x1 - n.x0, rh = n.y1 - n.y0;
      const rect = g.appendChild(document.createElementNS('http://www.w3.org/2000/svg', 'rect'));
      Object.entries({ x, y, width: rw, height: rh }).forEach(([k, v]) => rect.setAttribute(k, v));
      this._leaf(rect, n.data);
      rect.addEventListener('mouseenter', () => this._hover(n.data, []));
      rect.addEventListener('mouseleave', () => this._hover(null, []));
      this._text(g, n.data, x, y, rw, rh, this._color(n.data.data), this._rows(n.data));
    }
  }

  _tip(node) {
    if (node.kind === 'group') return `${node.label}\n${formatBytes(node.value)}\n${node.children.length} container${node.children.length === 1 ? '' : 's'}`;
    const d = node.data, since = t => '+' + formatDuration(t - d.start);
    return [d.label, `${formatBytes(d.bytes)}${d.elementType ? '  ' + d.elementType : ''}`, stateAt(d, d.at) ?? '', elements(d.range), d.region ? `in ${d.region}` : '',
            `allocated ${since(d.t0)}`, d.t1 === null ? 'never freed' : `freed ${since(d.t1)}`].filter(Boolean).join('\n');
  }

  _leaf(shape, node) {
    super._leaf(shape, node);
    if (node.kind !== 'item') return;
    // the other copies of the container stand out with it
    const { object } = node.data, link = on => { if (object != null) this.markMatching(on ? d => d.object === object : null); };
    shape.addEventListener('mouseenter', () => { link(true); if (this._onHover) this._onHover(node.data); });
    shape.addEventListener('mouseleave', () => { link(false); if (this._onHover) this._onHover(null); });
  }

  /** The header has no room for the hovered node's path, which its block shows. */
  _hover(node, ancestors) {
    super._hover(null, ancestors);
    if (this._onGhost) this._onGhost(node);
  }

  _select(id) { this._selected = id; this._mark(id); }
  _clear() { this._selected = null; this._mark(null); }
}

const TITLE_H = 16, SPACE_GAP = 8;   // of a memory in the diagram of all of them

const elements = range => range ? `elements ${range[0]}\u2013${range[1] - 1}` : null;

/** A share as '50%', '3.2%' or '<1%'. */
const percent = share => share < 0.01 ? '<1%' : share < 0.1 ? (share * 100).toFixed(1) + '%' : Math.round(share * 100) + '%';

export class MemoryOverlay {
  /**
   * @param {HTMLElement} el  the overlay, over the graph area
   * @param {{ provider: object, onClose?: () => void, onHover?: (container: object | null) => void }} options  onHover: the container under the pointer (its profile data), or null
   */
  constructor(el, { provider, onClose, onHover }) {
    this._el = el;
    this._provider = provider;
    this._onClose = onClose || null;
    this._time = null;
    this._start = 0;
    el.innerHTML = '<div class="mo-body"></div>';
    this._total = Object.assign(document.createElement('span'), { className: 'hv-total' });
    this._ghost = Object.assign(document.createElement('span'), { className: 'hv-total hv-ghost' });   // "[10.4 MiB (50%) of] 20.8 MiB": the bracket is of what is hovered
    const close = Object.assign(document.createElement('button'), { className: 'mo-close', type: 'button', textContent: '\u00d7' });
    attachTooltip(close, 'Close (Esc)');
    close.addEventListener('click', () => this.close());
    this._onHover = onHover || null;
    this.tree = new MemoryTreemap(el.querySelector('.mo-body'), provider, c => { if (this._onHover) this._onHover(c); }, node => this._share(node));
    // total and button at the right; the color key is under the diagram
    const float = Object.assign(document.createElement('span'), { className: 'hv-float' });
    this._key = Object.assign(document.createElement('span'), { className: 'mo-key', hidden: true });
    for (const state of ['valid', 'modified', 'invalid']) {
      const entry = Object.assign(document.createElement('span'), { textContent: state });
      entry.style.setProperty('--state', COHERENCY_COLORS[state]);
      this._key.append(entry);
    }
    el.append(this._key);
    float.append(this._ghost, this._total, close);
    this.tree.trailer = () => [float];
    window.addEventListener('keydown', e => { if (e.key === 'Escape' && !e.defaultPrevented && this.isOpen) { e.preventDefault(); this.close(); } });
    provider.on('data', () => { if (this.isOpen) this._refresh(); });   // the settings changed what the data are: the same time, with them
  }

  get isOpen() { return !this._el.hidden; }

  /** Shows the memories at `time` (µs, trace clock). Readings count from `start`. */
  show(time, start) {
    this._time = time;
    this._start = start;
    this._el.hidden = false;
    this._refresh();
  }

  close() {
    if (!this.isOpen) return;
    this._el.hidden = true;
    if (this._onHover) this._onHover(null);
    if (this._onClose) this._onClose();
  }

  /** Hovered container's bytes and share of its memory, ghosted before the total. */
  _share(node) {
    const item = node && node.kind === 'item' ? node : null;
    const space = item && this._spaces.find(s => s.key === item.data.space);
    const held = space ? memoryAt(space.memory, this._time) : this._held;
    this._ghost.textContent = item && held > 0 ? `${formatBytes(item.value)} (${percent(item.value / held)}) of` : '';
    this._total.textContent = formatBytes(held);
  }

  /** The memories of the trace: the host's, then each device's. */
  _allSpaces() {
    const devices = (this._provider.lastDeviceMemory ?? []).map(d => ({ key: d.key, name: `${d.backend === 'OpenCL' ? 'CL' : d.backend} ${d.index}`, memory: d.memory }));
    return [{ key: 'host', name: 'Host', memory: this._provider.lastMemory }, ...devices];
  }

  _refresh() {
    this._spaces = this._allSpaces();
    if (!this._spaces.some(s => s.memory)) { this.close(); return; }
    this._held = this._spaces.reduce((sum, s) => sum + memoryAt(s.memory, this._time), 0);
    this._key.hidden = !this._spaces.some(s => s.memory?.containers.some(c => c.states));
    this.tree.setSnapshot({ spaces: this._spaces, time: this._time, start: this._start });
    this._share(null);
    this.tree.render();
  }
}
