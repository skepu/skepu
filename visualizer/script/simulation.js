// simulation.js — SimulationEngine: trace playback controller.
//
// Steps through graph nodes in total_order, emitting 'select' events on the
// injected TraceDataProvider so all attached views update in sync. Step 0, before
// the first node, is entry -1: nothing is selected.
//
// Usage (see graph.js):
//
//   import { SimulationEngine } from './simulation.js';
//
//   const engine = new SimulationEngine(provider, {
//     progressEl:  document.getElementById('sim-progress'),
//     fillEl:      document.getElementById('sim-progress-fill'),
//     handleEl:    document.getElementById('sim-progress-handle'),
//     ticksEl:     document.getElementById('sim-ticks'),
//     playPauseEl: document.getElementById('sim-btn-playpause'),
//   });
//
//   engine.start();   engine.pause();   engine.stop();   (a click in the canvas outside every item stops: 'clear' with background)
//   engine.toggle();  engine.step(+1);  engine.ganttClick(nodeId, iterIdx);
//   engine.stepFromSelection(+1)   (arrow key with a unique selection and no simulation: starts one, paused, one step on)
//   engine.setProgressBarEnabled(on)   (opts.onActivate is called when a simulation starts)
//   engine.setSpeed(factor)   (times the pace of SIM_STEP_DELAY_MS)
//   engine.setBuildUp(on)   (the graph is built as the run goes, replay_fx.js: 'simframe' says how far it is, 'simend' that all of it is shown)
//   engine.isActive   engine.isDragging
//
'use strict';

// Milliseconds between automatic steps during playback, at speed 1.
export const SIM_STEP_DELAY_MS = 1000;

// Ticks nearer to each other than this, in px, are left out.
export const SIM_TICK_MIN_PX = 5;

// Automatically restart from the beginning when the last node is reached.
export const SIM_WRAP = false;

// Node types to skip — synthetic container nodes with no direct trace-event
// counterpart.  Skeleton calls, transfers, etc. are all included.
export const SIM_SKIP_TYPES = new Set(['region', 'fusion', 'note']);

export class SimulationEngine {
  // provider   — TraceDataProvider instance; 'select' events are emitted through it.
  // opts.progressEl  — #sim-progress bar container element (it is shown and hidden)
  // opts.trackEl     — the part of it that is scrubbed (optional: progressEl itself)
  // opts.fillEl      — #sim-progress-fill element
  // opts.handleEl    — #sim-progress-handle element (optional)
  // opts.ticksEl     — #sim-ticks element (optional)
  // opts.playPauseEl — play/pause button element (optional)
  // opts.onActivate  — called when the simulation starts (the page shows the progress bar then)
  constructor(provider, opts) {
    opts = opts || {};
    this._provider    = provider;
    this._progressEl  = opts.progressEl  || null;
    this._trackEl     = opts.trackEl     || null;
    this._fillEl      = opts.fillEl      || null;
    this._handleEl    = opts.handleEl    || null;
    this._ticksEl     = opts.ticksEl     || null;
    this._playPauseEl = opts.playPauseEl || null;
    this._onActivate  = opts.onActivate  || null;
    this._barEnabled  = false;  // the progress bar is shown (a setting of the page; the bar says where the selected node, or the simulation, is in the sequence)
    this._preview     = null;   // without a simulation: [entry, length] of the selected node in the sequence, if it is unique
    this._elsewhere   = false;  // during a simulation the selection is not one entry of it: the bar shows no position
    this._buildUp     = false;  // the graph holds only what has happened
    this._speed       = 1;

    this._running  = false;   // timer is active and stepping
    this._paused   = false;   // paused mid-sequence (index preserved)
    this._dragging = false;   // scrubber drag in progress
    this._hovered  = false;   // the pointer is on the scrubber
    this._timer    = null;
    this._entries  = [];      // flat sequence of {id, iterIdx, order, traceIdx}
    this._index    = 0;       // next entry to visit

    // What the user has selected in any view (the last 'select' of the provider), to start from: { id, iterIdx, ambiguous }.
    // A new graph has new node ids, so a selection does not outlive the graph that it was made in.
    this._selection = null;
    var self = this;
    provider.on('select', function(ev) {
      self._selection = {
        id:        ev.focusId != null ? ev.focusId : ev.nodeId,
        iterIdx:   ev.iterIdx,                                    // undefined: the node as a whole, as a click in the graph says
        ambiguous: !!(ev.allIds && ev.allIds.length > 1),         // a gutter badge of several nodes
      };
      if (self.isActive && ev.source !== 'simulation') self._follow(); else self._refreshPreview();
    });
    // a click in the canvas, outside of every item, deselects: that also ends a simulation, which is the way to stop it
    provider.on('clear',      function(ev) {
      self._selection = null;
      if (ev && ev.background && self.isActive) self.stop(); else self._refreshPreview();
    });
    provider.on('fetchstart', function() {
      self._selection = null;
      self._preview = null;
      if (self._ticksEl) self._ticksEl.innerHTML = '';
      // a new graph has none of the sequence's nodes to build
      if (self._buildUp && self.isActive) self.stop(); else self._updateProgress();
    });

    this._initScrubber();
  }

  // ── Public read-only state ──────────────────────────────────────────────────

  setProgressBarEnabled(on) {
    this._barEnabled = !!on;
    this._refreshPreview();
  }

  setBuildUp(on) {
    if (this._buildUp === !!on) return;
    this._buildUp = !!on;
    if (!this._buildUp) this._provider._emit('simend');
    else if (this.isActive) this._emitFrame(this._index - 1, false);
  }

  setSpeed(speed) {
    speed = speed > 0 ? speed : 1;
    if (speed === this._speed) return;
    this._speed = speed;
    // the wait under way is for the old speed
    if (this._running && this._timer !== null) { clearTimeout(this._timer); this._schedule(); }
  }

  // True when playing or paused mid-sequence.
  get isActive()   { return this._running || this._paused; }

  // True while the user is dragging the scrubber handle.
  get isDragging() { return this._dragging; }

  // ── Public playback controls ────────────────────────────────────────────────

  // Start playback from the selected node (if it is unique) or from the beginning, or resume after a pause.
  start() {
    if (this._running) return;
    if (this._paused) {
      this._paused  = false;
      this._running = true;
    } else {
      this._buildNodeList();
      // From the selected node, if there is one and it is unique (and not the last): its next one is the first step; otherwise from the beginning
      var at = this._selection && !this._selection.ambiguous ? this._uniqueEntry(this._selection) : -1;
      this._index   = at >= 0 && at + 1 < this._entries.length ? at + 1 : 0;
      this._running = true;
      this._paused  = false;
      if (!this._entries.length) { this._running = false; this._syncMenuIcons(); return; }
      if (this._index === 0) this._jumpToStart(); else this._emitFrame(this._index - 1, false);
    }
    this._activated();
    this._syncMenuIcons();
    this._step();
  }

  // Pause playback, preserving the current position for a later resume.
  pause() {
    if (!this._running) return;
    clearTimeout(this._timer);
    this._timer   = null;
    this._running = false;
    this._paused  = true;
    this._syncMenuIcons();
  }

  // Stop playback and reset all simulation state.
  stop() {
    clearTimeout(this._timer);
    this._timer   = null;
    this._running = false;
    this._paused  = false;
    this._entries = [];
    this._index   = 0;
    this._elsewhere = false;
    this._provider._emit('simend');
    this._refreshPreview();
    this._syncMenuIcons();
  }

  // Toggle between playing and paused/stopped.
  toggle() {
    if (this._running) this.pause(); else this.start();
  }

  // Step forward (delta = +1) or backward (delta = -1).  Pauses automatically
  // if currently playing.  No-op when the engine is not active.
  step(delta) {
    if (!this._running && !this._paused) return;
    if (this._running) this.pause();
    // _index is the *next* entry to visit; _index-1 is the currently shown one.
    var current = this._index - 1;
    var target  = Math.max(-1, Math.min(this._entries.length - 1, current + delta));
    if (target === current && !this._elsewhere) return;
    this._jumpToDisplay(target);
  }

  // Arrow keys with no simulation: starts one, paused, at the selected point and steps from it (+1 next, -1 previous). The point must be
  // unique (one node with one entry in the sequence); otherwise nothing is done. Returns whether it did something.
  stepFromSelection(delta) {
    if (this.isActive || !this._selection || this._selection.ambiguous) return false;
    this._buildNodeList();
    var at = this._uniqueEntry(this._selection);
    var target = at + delta;
    if (at < 0 || target >= this._entries.length) { this._entries = []; return false; }
    this._index   = at + 1;   // the selection is the one that is shown
    this._paused  = true;
    this._activated();
    this._syncMenuIcons();
    this._emitFrame(at, false);
    this._jumpToDisplay(target);
    return true;
  }

  // Called by the Gantt bar click handler when the simulation is active.
  // Finds the matching entry, pauses if playing, and jumps to that point.
  // Returns true when the click was handled (caller should skip normal selection).
  ganttClick(nodeId, iterIdx) {
    if (!this.isActive) return false;
    for (var i = 0; i < this._entries.length; i++) {
      if (this._entries[i].id === nodeId && this._entries[i].iterIdx === iterIdx) {
        if (this._running) this.pause();
        this._jumpToDisplay(i);
        return true;
      }
    }
    return false;   // node not in the entry list (e.g. a collapsed region)
  }

  // ── Private machinery ───────────────────────────────────────────────────────

  _activated() {
    if (this._onActivate) this._onActivate();
  }

  // The place of the selected node in the sequence, when there is no simulation: the progress bar says it, if the node is unique in the sequence
  // (the same rule as for the arrow keys), and nothing otherwise.
  _refreshPreview() {
    if (this.isActive) { this._updateProgress(); return; }
    var sel = this._selection;
    this._preview = null;
    if (sel && !sel.ambiguous) {
      this._buildNodeList();
      var at = this._uniqueEntry(sel);
      if (at >= 0) this._preview = [at, this._entries.length];
      this._entries = [];
    }
    this._updateProgress();
  }

  // A selection made in a view during a simulation moves it there, paused; one that is not a single entry leaves it, without a position on the bar.
  _follow() {
    var sel = this._selection, at = sel && !sel.ambiguous ? this._uniqueEntry(sel) : -1;
    if (at >= 0) { this._index = at + 1; this._emitFrame(at, false); }
    this._elsewhere = at < 0;
    if (this._running) this.pause(); else this._updateProgress();
  }

  // The index of the entry of the selection if there is exactly one, else -1.
  _uniqueEntry(sel) {
    var at = -1, found = 0;
    for (var i = 0; i < this._entries.length; i++) {
      var e = this._entries[i];
      if (e.id === sel.id && (sel.iterIdx == null || e.iterIdx === sel.iterIdx)) { at = i; found++; }
    }
    return found === 1 ? at : -1;
  }

  _buildNodeList() { this._entries = this._sequence(); }

  // A flat, total_order-sorted sequence from the provider's current graph.
  // Aggregated nodes (total_orders array) are expanded into one entry per
  // iteration so they interleave correctly with other nodes.
  _sequence() {
    var nodes = this._provider.lastGraphNodes;
    if (!nodes || !nodes.length) return [];
    var flat = [];
    nodes.forEach(function(n) {
      if (SIM_SKIP_TYPES.has(n.data.type)) return;
      var orders   = n.data.total_orders  || [n.data.total_order];
      var tIndices = n.data.trace_indices || [n.data.trace_index];
      orders.forEach(function(order, idx) {
        if (order != null)
          flat.push({ id: n.data.id, iterIdx: idx, order: order, traceIdx: tIndices[idx] });
      });
    });
    flat.sort(function(a, b) { return a.order - b.order; });
    return flat;
  }

  // Navigate to the entry at displayIdx and update all views via the provider.
  _jumpToDisplay(displayIdx) {
    displayIdx = Math.max(-1, Math.min(this._entries.length - 1, displayIdx));
    if (displayIdx < 0) { this._jumpToStart(); return; }
    var entry = this._entries[displayIdx];
    this._elsewhere = false;
    this._emitFrame(displayIdx, !this._dragging);
    this._provider._emit('select', {
      nodeId:   entry.id,
      source:   'simulation',
      focusId:  entry.id,
      allIds:   [entry.id],
      iterIdx:  entry.iterIdx,   // 0-based; TimelineView uses this to scrollToInterval
      traceIdx: entry.traceIdx,  // raw trace-file index; InfoView uses this for line highlight
    });
    this._index = displayIdx + 1;
    this._updateProgress();
  }

  // `step`: a move that is drawn if it goes to the next entry
  _emitFrame(index, step) {
    if (this._buildUp) this._provider._emit('simframe', { entries: this._entries, index: index, step: step, speed: this._speed });
  }

  // Step 0
  _jumpToStart() {
    this._elsewhere = false;
    this._index = 0;
    this._emitFrame(-1, false);
    this._provider._emit('clear', { background: false });
    this._updateProgress();
  }

  _step() {
    if (!this._running) return;
    if (this._index >= this._entries.length) {
      if (SIM_WRAP) {
        this._index = 0;
      } else {
        this.stop();
        return;
      }
    }
    this._jumpToDisplay(this._index);
    this._schedule();
  }

  _schedule() {
    var self = this;
    this._timer = setTimeout(function() { self._step(); }, SIM_STEP_DELAY_MS / this._speed);
  }

  _updateProgress() {
    var bar    = this._progressEl;
    var fill   = this._fillEl;
    var handle = this._handleEl;
    if (!bar || !fill) return;
    var active = this._running || this._paused;
    bar.style.display = this._barEnabled ? 'block' : 'none';
    var at = null, n = 0;
    if (active) {
      if (!this._elsewhere) { at = this._index - 1; n = this._entries.length; }
    } else if (this._preview) {
      at = this._preview[0]; n = this._preview[1];
    }
    var pct = at === null ? 0 : this._percent(at, n);
    fill.style.width = pct + '%';
    if (handle) {
      handle.style.left = pct + '%';
      handle.style.visibility = at === null ? 'hidden' : '';
    }
  }

  // Where entry `at` of `n` lies on the bar: step 0 at the left end, the last entry at the right end. The ticks and the pointer use the same places.
  _percent(at, n) { return n > 0 ? (at + 1) / n * 100 : 0; }

  // One tick mark per position into the ticks element; none if the track is too narrow to tell them apart.
  _renderTicks() {
    var container = this._ticksEl, bar = this._trackEl || this._progressEl;
    if (!container || !bar) return;
    container.innerHTML = '';
    var n = this.isActive ? this._entries.length : this._sequence().length;
    if (!n || bar.getBoundingClientRect().width / n < SIM_TICK_MIN_PX) return;
    var frag = document.createDocumentFragment();
    for (var i = -1; i < n; i++) {
      var tick = document.createElement('div');
      tick.className = 'sim-tick';
      tick.style.left = this._percent(i, n) + '%';
      frag.appendChild(tick);
    }
    container.appendChild(frag);
  }

  _syncMenuIcons() {
    var btn = this._playPauseEl;
    if (btn) btn.firstChild.textContent = this._running ? 'Pause' : 'Simulate';
    if (this._progressEl && this._progressEl.classList && this._progressEl.classList.toggle) this._progressEl.classList.toggle('sim-running', this._running);   // the playback control's button shows pause by it
    this._updateProgress();
  }

  // Wire up the progress-bar scrubber: click to jump, drag to scrub.
  _initScrubber() {
    var bar = this._trackEl || this._progressEl;
    if (!bar) return;
    var self = this;

    // shown by the style while the pointer is on the track or drags
    bar.addEventListener('mouseenter', function() { self._hovered = true; self._renderTicks(); });
    bar.addEventListener('mouseleave', function() { self._hovered = false; });
    if (typeof ResizeObserver !== 'undefined')
      new ResizeObserver(function() { if (self._hovered || self._dragging) self._renderTicks(); }).observe(bar);

    bar.addEventListener('mousedown', function(e) {
      if (!self.isActive) {
        // the bar is shown without a simulation, with the selected node on it: a click or a drag on it starts one, paused
        self._buildNodeList();
        if (!self._entries.length) return;
        self._index  = self._preview ? self._preview[0] + 1 : 0;   // the selection is the one that is shown
        self._elsewhere = !self._preview;   // without one, any place that is clicked is a move, step 0 too
        self._paused = true;
        self._activated();
        self._syncMenuIcons();
        self._emitFrame(self._index - 1, false);
      }
      e.preventDefault();

      var startX   = e.clientX;
      var dragging = false;
      if (self._running) self.pause();

      function fraction(clientX) {
        var rect = bar.getBoundingClientRect();
        return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      }
      function nearestIdx(f) {
        return Math.round(f * self._entries.length) - 1;
      }
      // the views are told when the handle reaches another entry, not for the movements between two
      function scrubTo(clientX) {
        var idx = nearestIdx(fraction(clientX));
        if (idx !== self._index - 1 || self._elsewhere) self._jumpToDisplay(idx);
      }

      function onMove(e) {
        if (!dragging) {
          if (Math.abs(e.clientX - startX) < 4) return;
          dragging = true;
          bar.classList.add('sim-dragging');
          self._dragging = true;
          self._renderTicks();
        }
        scrubTo(e.clientX);
      }

      function onUp(e) {
        document.removeEventListener('mousemove', onMove);
        document.removeEventListener('mouseup', onUp);
        if (dragging) {
          bar.classList.remove('sim-dragging');
          self._dragging = false;
        } else {
          scrubTo(e.clientX);
        }
      }

      document.addEventListener('mousemove', onMove);
      document.addEventListener('mouseup', onUp);
    });
  }
}
