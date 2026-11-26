// FloatingTreemap.js — the floating Treemap of index-beta.html (treemap_float.js): a TreemapView fixed to the treemap mode and sized by time,
// drawn only while open.
'use strict';
import { TreemapView } from './TreemapView.js';

export class FloatingTreemap extends TreemapView {
  constructor(container, options) {
    super(container, options);
    this._open = false;
  }

  get mode() { return 'treemap'; }
  get active() { return this._open; }

  /** Independent of Nodes > Size. */
  _measure() { return undefined; }

  /** Grouped apart from Circle Packing. */
  _groupSetting() { return 'diagram-group-by'; }

  /** Draws the data of the last fetch. */
  setOpen(on) {
    this._open = !!on;
    if (!this._open) return;
    this._lastTimelineNodes = this._provider.lastTimelineNodes || [];
    this.render();
  }
}
