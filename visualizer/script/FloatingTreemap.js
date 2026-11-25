// FloatingTreemap.js — the Treemap of index-beta.html as a view of its own, floating over the graph (treemap_float.js). It is the graph area's TreemapView
// with the mode fixed to the treemap, whatever the graph mode is, sized by time, and drawn only while it is open.
'use strict';
import { TreemapView } from './TreemapView.js';

export class FloatingTreemap extends TreemapView {
  constructor(container, options) {
    super(container, options);
    this._open = false;
  }

  get mode() { return 'treemap'; }
  get active() { return this._open; }

  /** Areas are the time spent, whatever Nodes > Size sets for the graph. */
  _measure() { return undefined; }

  /** Its own grouping: Circle Packing has another. */
  _groupSetting() { return 'diagram-group-by'; }

  /** Opening draws it with the data of the last fetch. */
  setOpen(on) {
    this._open = !!on;
    if (!this._open) return;
    this._lastTimelineNodes = this._provider.lastTimelineNodes || [];
    this.render();
  }
}
