// MemoryOverlay.js — the containers live at a time picked in the memory plot, as a treemap over the graph area. It is the graph area's treemap (TreemapView.js) with the memory profile's data.
'use strict';
import { TreemapView } from './TreemapView.js';
import { snapshotTree, memoryAt, formatBytes } from './timeline/memory.js';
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

  /** What to show: { memory, time, start }. */
  setSnapshot(snapshot) {
    this._snapshot = snapshot;
    this._focus = null;
    this._selected = null;
  }

  emptyMessage() { return 'No memory is held at this time.'; }

  /** The tree of the containers; its root label, the header's first name, has the time. */
  _buildModel() {
    const s = this._snapshot, model = s ? snapshotTree(s.memory, s.time, s.start) : null;
    if (model) model.root.label = `Memory at +${formatDuration(s.time - s.start)}`;
    return model;
  }

  /** The header's right end: the total held at the time and the button that closes the overlay. */
  _trailer() { return this.trailer ? this.trailer() : []; }

  /** Colour is age, new to old on the spectrum. */
  _color(d) { return this._provider.spectrumColor(d.age); }

  _valueText(node) { return formatBytes(node.value); }
  _rows(node) { return node.kind === 'item' ? [formatBytes(node.value), node.data.elementType].filter(Boolean) : []; }

  _tip(node) {
    if (node.kind === 'group') return `${node.label}\n${formatBytes(node.value)}\n${node.children.length} container${node.children.length === 1 ? '' : 's'}`;
    const d = node.data, since = t => '+' + formatDuration(t - d.start);
    return [d.label, `${formatBytes(d.bytes)}${d.elementType ? '  ' + d.elementType : ''}`, d.region ? `in ${d.region}` : '', `allocated ${since(d.t0)}`,
            d.t1 === null ? 'never freed' : `freed ${since(d.t1)}`].filter(Boolean).join('\n');
  }

  _leaf(shape, node) {
    super._leaf(shape, node);
    if (node.kind !== 'item') return;
    shape.addEventListener('mouseenter', () => { if (this._onHover) this._onHover(node.data); });
    shape.addEventListener('mouseleave', () => { if (this._onHover) this._onHover(null); });
  }

  /** The header also says what the hovered node is of the total. */
  _hover(node, ancestors) {
    super._hover(node, ancestors);
    if (this._onGhost) this._onGhost(node);
  }

  _select(id) { this._selected = id; this._mark(id); }
  _clear() { this._selected = null; this._mark(null); }
}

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
    // the total and the button are one group at the right end
    const float = Object.assign(document.createElement('span'), { className: 'hv-float' });
    float.append(this._ghost, this._total, close);
    this.tree.trailer = () => [float];
    window.addEventListener('keydown', e => { if (e.key === 'Escape' && this.isOpen) { e.preventDefault(); this.close(); } });
    provider.on('data', () => { if (this.isOpen) this._refresh(); });   // the settings changed what the data are: the same time, with them
  }

  get isOpen() { return !this._el.hidden; }

  /** Shows the memory at `time` (µs of the trace file); `start` is the first event's time, which the readings count from. */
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

  /** The hovered container's bytes and share of the total, ghosted before the total; none for anything else. */
  _share(node) {
    this._ghost.textContent = node && node.kind === 'item' && this._held > 0 ? `${formatBytes(node.value)} (${percent(node.value / this._held)}) of` : '';
  }

  _refresh() {
    const memory = this._provider.lastMemory;
    if (!memory) { this.close(); return; }
    this._held = memoryAt(memory, this._time);
    this._total.textContent = formatBytes(this._held);
    this._ghost.textContent = '';
    this.tree.setSnapshot({ memory, time: this._time, start: this._start });
    this.tree.render();
  }
}
