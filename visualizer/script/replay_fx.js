// replay_fx.js — draws the node of a simulation step into the graph: its incoming edges grow from their sources to a meeting point, then the node appears.
//
// The graph is not changed and no layout runs: real nodes and edges are hidden by style overrides, and the growing arrows are temporary mock
// elements. The camera shows the node with its sources. Node sizes are not animated, as that would resize containing regions.
//
// While the engine builds the views, unreached nodes (build_state.js) and their edges are hidden likewise ('simframe'). The state depends only on
// the step, so stepping back hides again. 'simend' shows everything.

import { animateFitUnlessInView, roomAround } from './panzoom.js';
import { reachedAt } from './build_state.js';

export const FX_EDGE_MS = 450;
export const FX_POP_MS  = 250;
const MOCK_CLASS = 'replay-fx';
const HIDING = 'opacity events';   // the style overrides of a hidden element

export class ReplayFx {
  /**
   * @param {object} provider  emits 'select'
   * @param {GraphView} view   gives cy and resolveVisible
   */
  constructor(provider, view) {
    this._view   = view;
    this._active = null;   // { node, edges, mocks, timers } of the animation under way
    this._hidden = null;   // collection hidden because its step has not come
    this._last     = null; // index of the previous step of the run
    this._animate  = false; // the step in progress is the one after the previous: only that is drawn, a jump or a step back shows its state
    this._speed    = 1;     // of the playback: a step is drawn within its time
    var self = this;
    provider.on('simframe', function(ev) { self._speed = ev.speed || 1; self._frame(ev.entries, ev.index, ev.step); });
    provider.on('simend',   function() { self.cancel(); self._unhide(); self._last = null; self._animate = false; });
    provider.on('select', function(ev) {
      if (ev.source !== 'simulation' || !self._animate) return;
      self.play(ev.focusId != null ? ev.focusId : ev.nodeId);
    });
    provider.on('fetchstart', function() { self.cancel(); self._hidden = null; self._last = null; self._animate = false; });
  }

  /** Ends an animation under way: the mock elements are removed and the real ones are shown as they are. */
  cancel() {
    var a = this._active;
    if (!a) return;
    this._active = null;
    a.timers.forEach(clearTimeout);
    a.mocks.stop(true, false);
    a.node.stop(true, false);
    a.edges.stop(true, false);
    a.regions.stop(true, false);
    var cy = this._view.cy;
    if (cy && !cy.destroyed()) cy.remove(a.mocks);
    a.node.removeStyle(HIDING);
    a.edges.removeStyle(HIDING);
    a.regions.removeStyle(HIDING);
  }

  _unhide() {
    if (this._hidden && this._view.cy && !this._view.cy.destroyed()) this._hidden.removeStyle(HIDING);
    this._hidden = null;
  }

  // Hides unreached nodes and their edges, including the node that step `index` draws and the regions it opens: play shows them.
  _frame(entries, index, step) {
    var cy = this._view.cy;
    if (!cy || cy.destroyed()) return;
    this.cancel();
    this._unhide();
    this._animate = !!step && (this._last === null || index === this._last + 1);
    this._last = index;
    var reached = reachedAt(entries, index);
    var drawn = this._animate ? entries[index].id : null;
    var shown = function(n) {
      var of = n.data('type') === 'note' ? n.incomers('node') : null;
      if (of && of.length) return there(of[0]);   // a note with an edge is there with its node
      if (n.id() === drawn && reached.firstStep(drawn) === index) return false;
      return reached.node(n.id(), n.data('total_order'));
    };
    // A region or fusion node is there with the first node inside it, at any depth.
    var there = function(n) { return n.isParent() ? n.descendants().some(function(d) { return !d.isParent() && shown(d); }) : shown(n); };
    var nodes = cy.nodes().filter(function(n) { return !there(n); });
    var hidden = nodes.union(nodes.connectedEdges());
    hidden.style({ opacity: 0, events: 'no' });   // no tooltips or clicks on what is not there yet
    this._hidden = hidden;
  }

  play(nodeId) {
    this.cancel();
    var cy = this._view.cy;
    if (!cy) return;
    var node = this._view.resolveVisible(nodeId);
    if (!node || node.length !== 1 || node.id() !== String(nodeId) || !node.isNode()) return;
    // not visible(): that is false for an element hidden by opacity, which is how the edges of a node ahead are hidden
    var shown = function(e) { return e.style('display') !== 'none' && e.style('visibility') === 'visible'; };
    var edges = node.incomers('edge').filter(function(e) { return shown(e) && shown(e.source()); });

    // the regions around the node that it is the first of, and its notes: they fade in with the arrows
    var notes = node.outgoers('edge[type="note-edge"]');
    var regions = this._hidden ? node.ancestors().union(notes).union(notes.targets()).intersection(this._hidden) : cy.collection();
    var a = this._active = { node: node, edges: edges, regions: regions, mocks: cy.collection(), timers: [] };
    node.removeStyle('events');
    edges.removeStyle('events');
    regions.removeStyle('events');
    node.style('opacity', 0);
    edges.style('opacity', 0);
    regions.animate({ style: { opacity: 1 } }, { duration: (edges.length ? FX_EDGE_MS : FX_POP_MS) / this._speed, easing: 'ease-out' });

    // Replaces the view's own move to the node (GraphView, 'select'), or stops it if the group is already in view.
    var group = node.union(edges.sources());
    cy.stop(true);
    animateFitUnlessInView(cy, group, roomAround(cy));

    var meet = this._meetingPoint(node, edges);
    // each arrow ends where its real edge ends, on the perimeter of the node, so that the real edge takes over without a jump
    var ends = edges.map(function(real) {
      var x = real.rscratch('endX'), y = real.rscratch('endY');
      return isFinite(x) && isFinite(y) ? { x: x, y: y } : meet;
    });
    var added = [];
    edges.forEach(function(real, i) {
      var src = real.source();
      var mid = '__fx_n' + i, eid = '__fx_e' + i;
      added.push(
        { group: 'nodes', data: { id: mid }, position: { x: src.position('x'), y: src.position('y') },
          classes: MOCK_CLASS, selectable: false, grabbable: false },
        // the data and classes of the real edge, so that the same style rules apply
        { group: 'edges', data: Object.assign({}, real.data(), { id: eid, source: src.id(), target: mid }),
          classes: real.classes().concat(MOCK_CLASS).join(' '), selectable: false });
    });
    cy.startBatch();
    a.mocks = cy.add(added);
    a.mocks.nodes().style({ width: 1, height: 1, opacity: 0, events: 'no', label: '' });
    a.mocks.edges().style({ 'events': 'no', 'label': '', 'z-index': 9999 });
    cy.endBatch();

    var self = this;
    if (!edges.length) { this._pop(a); return; }
    var pending = a.mocks.nodes().length;
    a.mocks.nodes().forEach(function(m, i) {
      m.animate({ position: ends[i] }, { duration: FX_EDGE_MS / self._speed, easing: 'ease-out', complete: function() {
        if (self._active === a && --pending === 0) self._pop(a);
      } });
    });
  }

  // The arrows end just outside the node, on the side of its sources
  _meetingPoint(node, edges) {
    var p = node.position(), sx = 0, sy = 0;
    edges.forEach(function(e) { sx += e.source().position('x'); sy += e.source().position('y'); });
    var n = edges.length;
    if (!n) return { x: p.x, y: p.y };
    var dx = sx / n - p.x, dy = sy / n - p.y, len = Math.hypot(dx, dy) || 1;
    var r = Math.max(node.outerWidth(), node.outerHeight()) / 2 + 4;
    return { x: p.x + dx / len * r, y: p.y + dy / len * r };
  }

  _pop(a) {
    var cy = this._view.cy;
    cy.remove(a.mocks);
    a.mocks = cy.collection();
    a.edges.style('opacity', 1);
    var self = this;
    a.node.animate({ style: { opacity: 1 } }, { duration: FX_POP_MS / this._speed, easing: 'ease-out', complete: function() {
      if (self._active !== a) return;
      self._active = null;
      a.node.removeStyle(HIDING);
      a.edges.removeStyle(HIDING);
      a.regions.removeStyle(HIDING);
    } });
  }
}
