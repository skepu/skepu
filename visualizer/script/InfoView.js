// InfoView.js — Info pane: fetches per-node detail data and renders it.
//
// Extracted from the former fetchAndOpenInfo / _renderDurationPlot helpers.
// All data access goes through TraceDataProvider; cross-view side effects
// (graph opacity, source highlighting, Gantt scrolling) are delivered via
// constructor callbacks so InfoView has no imports from the other view modules.
//
// ── Usage ─────────────────────────────────────────────────────────────────────
//
//   const info = new InfoView({
//       provider:          myProvider,          // TraceDataProvider instance
//       onOpaqueNodes:     ids  => …,           // update graph node opacity
//       onHighlightNode:   data => …,           // highlight source/trace in active tab
//       onSelectIteration: (nodeId, iterIdx) => …, // duration-plot bar click
//       onOpen:            ()   => …,           // show / resize the info pane
//       onError:           err  => …,           // surface fetch errors
//   });
//
//   info.open(nodeId, 'graph');          // called when a graph node is clicked
//   info.open(nodeId, 'gantt');          // called from the Gantt chart
//   info.open(nodeId, 'code-listing');   // called from source-gutter badges

'use strict';

import { formatDuration } from './format.js';
import { renderHeatmap } from './heatmap.js';
import { renderScalarPlot } from './scalarplot.js';
import { definitionPlace } from './badges.js';

// ── Helpers ───────────────────────────────────────────────────────────────────

function _durationStats(vals) {
  var n = vals.length;
  var min = Infinity, max = -Infinity, sum = 0;
  for (var i = 0; i < n; i++) {
    if (vals[i] < min) min = vals[i];
    if (vals[i] > max) max = vals[i];
    sum += vals[i];
  }
  var mean   = sum / n;
  var sorted = vals.slice().sort(function(a, b) { return a - b; });
  var median = (n % 2 === 0)
    ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    : sorted[Math.floor(n / 2)];
  var variance = 0;
  for (var i = 0; i < n; i++) variance += (vals[i] - mean) * (vals[i] - mean);
  return { n: n, min: min, max: max, mean: mean, median: median,
           stddev: Math.sqrt(variance / n) };
}

// ── Constants ─────────────────────────────────────────────────────────────────

const NODE_HEADINGS = {
  'skeleton_call'   : 'Skeleton Call',
  'allocation'      : 'Container Allocation',
  'deallocation'    : 'Container Deallocation',
  'transfer'        : 'Data Transfer',
  'compile'         : 'Kernel Build (OpenCL)',
  'forward'         : 'Random Stream Forwarding',
  'sync'            : 'Synchronization',
  'communication'   : 'Communication (MPI)',
  'container_update': 'Container Write',
  'region'          : 'Instrumented Region',
  'fusion'          : 'Suggested Skeleton Call Fusion',
  'external'        : 'External Data Access',
  'scalar'          : 'Scalar',
};

// Keys excluded from the info key/value table.
const HIDDEN_KEYS = new Set([
  'type', 'durations', 'trace_index',
  'content_snapshot', 'content_snapshots',
  'content_snapshot_labels', 'content_snapshot_virtual_label',
  'scalar_values',
  'definitions',
  'counters_data', 'counters_runs', 'counters_source',
  'notes',
  'memory_states',
]);

// ── Definitions ───────────────────────────────────────────────────────────────

function _escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function _basename(path) { return String(path).split('\\').pop().split('/').pop(); }

/**
 * The rows for where the instance of a skeleton call and its user functions are defined (the "definitions" of the info
 * data: { instance, user_functions }): each is a link that shows the lines in the source, unless the file is not there.
 * `canShow(file)` says whether it is.
 */
/** The file of a node as a link to its line (as the links of the definitions), if the file can be shown; else as it is. */
export function fileLink(file, line, canShow) {
  if (!(line > 0) || (canShow && !canShow(file))) return _escapeHtml(String(file));
  return '<a href="#" class="info-link" data-file="' + _escapeHtml(String(file)) + '" data-line="' + line + '" data-end-line="' + line + '">' + _escapeHtml(String(file)) + '</a>';
}

export function definitionRows(definitions, canShow) {
  if (!definitions) return '';
  var rows = [];
  function row(key, text, place) {
    var label = _escapeHtml(text + ' @ ' + _basename(place.file) + ':' + place.line);
    var shown = canShow ? canShow(place.file) : true;
    var link = shown
      ? '<a href="#" class="info-link" data-file="' + _escapeHtml(place.file) + '" data-line="' + place.line + '" data-end-line="' + (place.end_line || place.line) + '">' + label + '</a>'
      : '<span class="info-link-disabled" title="The source file is not open">' + label + '</span>';
    rows.push('<div class="info-row"><span class="info-key">' + key + '</span><span class="info-value">' + link + '</span></div>');
  }
  var inst = definitions.instance;
  row('Instance', (definitions.label || 'instance') + (inst.anonymous ? ' (anonymous)' : ''), inst);
  var fns = definitions.user_functions || [];
  fns.forEach(function(f, i) {
    row(fns.length > 1 ? 'User function ' + (i + 1) : 'User function', f.kind === 'lambda' ? 'lambda' : (f.name || 'function'), f);
  });
  return rows.join('');
}

/**
 * The copies of a data node's container per memory. `states`: [[memory, text]] or null per iteration; `iteration` selects one, else all are
 * combined, marking memories that differ.
 */
export function memoryRows(states, iteration) {
  if (!states) return '';
  var one = states.length === 1 ? 0 : iteration;
  var shown = one != null && one >= 0 ? states[one] : states.filter(Boolean)[0];
  if (!shown) return '';
  var rows = shown.map(function(row, i) {
    var differs = !(one >= 0) && states.some(function(s) { return s && s[i][1] !== row[1]; });
    return [row[0], differs ? 'differs between iterations' : row[1]];
  });
  var when = states.length === 1 ? 'after this event' : one >= 0 ? 'after iteration ' + (one + 1) : 'after each of ' + states.length + ' iterations';
  return [['Memory', when]].concat(rows).map(function(row) {
    return '<div class="info-row"><span class="info-key">' + _escapeHtml(row[0]) + '</span><span class="info-value">' + _escapeHtml(row[1]) + '</span></div>';
  }).join('');
}

/**
 * The counters of a call: what the host did during it. `data` is the mean of the iterations (node.js: meanCounters), `source` the header's account of where the values
 * come from (a tooltip on each row). Rows for what the trace has.
 */
export function counterRows(data, runs, source) {   // (the keys: TRACE_FORMAT.md, Counters)
  if (!data) return '';
  var rows = [];
  function row(key, text, tip) {
    rows.push('<div class="info-row"' + (tip ? ' title="' + _escapeHtml(tip) + '"' : '') + '><span class="info-key">' + key + '</span><span class="info-value">' + _escapeHtml(text) + '</span></div>');
  }
  function count(v) { return v >= 1e9 ? (v / 1e9).toFixed(2) + ' G' : v >= 1e6 ? (v / 1e6).toFixed(2) + ' M' : v >= 1e3 ? (v / 1e3).toFixed(1) + ' k' : String(Math.round(v)); }
  var s = source || {};
  row('Host counters', runs > 1 ? 'mean of ' + runs + ' iterations' : 'one call', s.calls);
  if ('cpu_time_us' in data) row('CPU time', formatDuration(Math.round(data.cpu_time_us)) + ' (all threads)', s.cpu_time_us);
  if ('busy_threads' in data) row('Busy threads', data.busy_threads.toFixed(1), s.cpu_time_us);
  if ('ipc' in data) row('IPC', data.ipc.toFixed(2) + ('ipc_p_core' in data && 'ipc_e_core' in data ? ' (P-cores ' + data.ipc_p_core.toFixed(2) + ', E-cores ' + data.ipc_e_core.toFixed(2) + ')' : ''), s.hardware);
  if ('p_core_share' in data) row('Time on P-cores', Math.round(100 * data.p_core_share) + ' %' + (data.p_core_share < 0.999 ? ', the rest on E-cores' : ''), s.hardware);
  if ('coverage' in data) row('Counter coverage', Math.round(100 * data.coverage) + ' % of the time of the threads: the counts are short', s.hardware);
  if ('instructions' in data) row('Instructions', count(data.instructions), s.hardware);
  if ('cycles' in data) row('Cycles', count(data.cycles), s.hardware);
  if ('cache_misses' in data) row('Cache misses', count(data.cache_misses) + (data.instructions > 0 ? ' (' + (1000 * data.cache_misses / data.instructions).toFixed(1) + ' per 1000 instructions)' : ''), s.hardware);
  if ('branch_misses' in data) row('Branch misses', count(data.branch_misses) + (data.instructions > 0 ? ' (' + (1000 * data.branch_misses / data.instructions).toFixed(3) + ' per 1000 instructions)' : ''), s.hardware);
  if (!('cycles' in data) && s.hardware) row('Hardware counters', String(s.hardware).split(':')[0], s.hardware);
  if ('minor_faults' in data) row('Page faults', count(data.minor_faults) + ' minor, ' + count(data.major_faults || 0) + ' major', s.faults_switches);
  if ('voluntary_switches' in data) row('Context switches', count(data.voluntary_switches) + ' voluntary, ' + count(data.involuntary_switches || 0) + ' involuntary', s.faults_switches);
  return rows.join('');
}

// ── InfoView ──────────────────────────────────────────────────────────────────

export class InfoView {

  // ── Constructor ─────────────────────────────────────────────────────────────

  /**
   * @param {object}          options
   * @param {TraceDataProvider} options.provider         Required.
   * @param {Function}        [options.onOpaqueNodes]    ids → void
   * @param {Function}        [options.onHighlightNode]  data → void
   *                          Called (except for 'code-listing' source) with the
   *                          node's server-response data object so the receiver
   *                          can decide whether to highlight source or trace
   *                          based on its own active-tab state.
   *                          SourceCodeView.highlightNode() is the canonical handler.
   * @param {Function}        [options.onSelectIteration] (nodeId, iterIdx) → void
   * @param {Function}        [options.onOpen]            () → void
   * @param {Function}        [options.onError]           err → void
   * @param {Function}        [options.onShowSource]      ({ file, line, end_line }) → void; a link to a definition
   * @param {Function}        [options.canShowSource]     file → boolean; whether the source file of a definition is open
   * @param {Function}        [options.onDefinitions]     (definitions | null, { file, line } of the call) → void; the definitions of the selected call (shading in the source)
   * @param {Function}        [options.noteEntry]         { id, text, tint } → element | null; the entry of a note of the node
   */
  constructor(options) {
    options = options || {};
    if (!options.provider)
      throw new Error('InfoView: options.provider is required');

    this._provider = options.provider;

    this._onOpaqueNodes     = options.onOpaqueNodes     || null;
    this._onHighlightNode   = options.onHighlightNode   || null;
    this._onSelectIteration = options.onSelectIteration || null;
    this._onOpen            = options.onOpen            || null;
    this._onError           = options.onError           || null;
    this._onShowSource      = options.onShowSource      || null;
    this._canShowSource     = options.canShowSource     || null;
    this._onDefinitions     = options.onDefinitions     || null;
    this._noteEntry         = options.noteEntry         || null;
    this._notes             = [];   // of the node that is shown
    this._revealIndex       = {};   // node id -> the user function that the last 'function' reveal showed
  }

  // ── Public API ───────────────────────────────────────────────────────────────

  /**
   * Fetch detail data for `nodeId` and populate the info pane.
   *
   * @param {string}  nodeId    Graph node UUID.
   * @param {string}  [source]  Originating view: 'graph' | 'gantt' | 'code-listing' | 'info-panel' (the panel was turned on: the selection is already shown elsewhere)
   * @param {number}  [traceIdx] Per-iteration trace_index override (simulation mode).
   * @param {string}  [reveal]   'instance' | 'function': also show that definition of the call in the source (the
   *                             shortcuts of the graph: shift-click, alt-click); 'function' goes on to the next user function each time.
   * @param {number}  [iteration] The iteration of a merged node that is selected, from 0.
   */
  open(nodeId, source, traceIdx, reveal, iteration) {
    var self = this;
    this._provider.fetchNodeData(nodeId)
      .then(function(data) { self._render(data, nodeId, source, traceIdx, reveal, iteration); })
      .catch(function(err) {
        console.error('[InfoView] fetch error:', err);
        if (self._onError) self._onError(err);
      });
  }

  /** A note was changed (`changes`: { text } or { tint }) or removed (null). */
  noteChanged(id, changes) {
    var at = this._notes.findIndex(function(n) { return n.id === id; });
    if (at < 0) return;
    if (changes) Object.assign(this._notes[at], changes); else this._notes.splice(at, 1);
    this._renderNotes(document.getElementById('info'));
  }

  /** The row of the node's notes, at the top of the table, where the panel shows it without scrolling. */
  _renderNotes(bodyEl) {
    if (!bodyEl) return;
    var old = bodyEl.querySelector('.info-notes');
    if (old) old.remove();
    var entries = this._noteEntry ? this._notes.map(this._noteEntry).filter(Boolean) : [];
    if (!entries.length) return;
    var row = Object.assign(document.createElement('div'), { className: 'info-row info-notes' });
    var value = Object.assign(document.createElement('span'), { className: 'info-value' });
    value.append.apply(value, entries);
    row.append(Object.assign(document.createElement('span'), { className: 'info-key', textContent: 'Notes' }), value);
    bodyEl.prepend(row);
  }

  /** Clear the info pane — called on background click / deselection. */
  close() {
    this._notes = [];
    if (this._onDefinitions) this._onDefinitions(null);
    var headingEl = document.getElementById('info-heading');
    var bodyEl    = document.getElementById('info');
    var heatmapEl = document.getElementById('heatmap-container');
    var plotEl    = document.getElementById('plot');
    var scalarEl  = document.getElementById('scalar-plot-container');
    if (headingEl) headingEl.textContent = '';
    if (bodyEl)    bodyEl.innerHTML      = '';
    if (heatmapEl) heatmapEl.innerHTML   = '';
    if (plotEl)    plotEl.innerHTML      = '';
    if (scalarEl)  scalarEl.innerHTML    = '';
  }

  // ── Internal render ──────────────────────────────────────────────────────────

  _render(data, nodeId, source, traceIdx, reveal, iteration) {
    // ── Heading ───────────────────────────────────────────────────────────────
    var headingEl = document.getElementById('info-heading');
    if (headingEl) headingEl.textContent = NODE_HEADINGS[data.type] || data.type || '';

    // ── Key/value table ───────────────────────────────────────────────────────
    var bodyEl = document.getElementById('info');
    if (bodyEl) {
      var html = '';
      for (var key in data) {
        if (!data.hasOwnProperty(key)) continue;
        if (HIDDEN_KEYS.has(key) || /internal/.test(key)) continue;
        var value = data[key];
        if (key === 'file')     value = String(value).split('\\').pop().split('/').pop();
        if (key === 'Duration' || key === 'Copy time' || key === 'Host call') value = formatDuration(parseInt(value)) || value;
        if (key === 'File' && this._onShowSource) value = fileLink(value, data.Line, this._canShowSource);
        html += '<div class="info-row"><span class="info-key">' + key +
                '</span><span class="info-value">' + value + '</span></div>';
      }
      html += memoryRows(data.memory_states, iteration);
      html += counterRows(data.counters_data, data.counters_runs, data.counters_source);
      html += definitionRows(data.definitions, this._onShowSource ? this._canShowSource : function() { return false; });
      bodyEl.innerHTML = html;
      this._notes = data.notes || [];
      this._renderNotes(bodyEl);
      var onShowSource = this._onShowSource;
      bodyEl.onclick = function(ev) {
        var link = ev.target.closest && ev.target.closest('a.info-link');
        if (!link) return;
        ev.preventDefault();
        if (onShowSource) onShowSource({ file: link.dataset.file, line: +link.dataset.line, end_line: +link.dataset.endLine });
      };
    }

    // ── Heatmap ───────────────────────────────────────────────────────────────
    var heatmapEl = document.getElementById('heatmap-container');
    if (heatmapEl) {
      renderHeatmap(
        heatmapEl,
        data.content_snapshots               || null,
        data.content_snapshot_labels         || null,
        data.content_snapshot_virtual_label  || null
      );
    }

    // ── The values of a scalar over its iterations ───────────────────────────
    var scalarEl = document.getElementById('scalar-plot-container');
    if (scalarEl) renderScalarPlot(scalarEl, data.scalar_values || null, { nodeId: nodeId, onSelectIteration: this._onSelectIteration });

    // ── Open the pane ─────────────────────────────────────────────────────────
    if (this._onOpen) this._onOpen();

    // ── Source / trace highlighting ───────────────────────────────────────────
    // Delegate entirely to the receiver (SourceCodeView.highlightNode) which
    // knows which of its own tabs is active.  Pass a copy of data so the
    // traceIdx override does not mutate the cached object.
    if (source !== 'code-listing' && source !== 'info-panel' && this._onHighlightNode) {
      data.node_id = nodeId;
      var nodeData = Object.assign({}, data);
      if (traceIdx != null) nodeData.trace_index = traceIdx;
      this._onHighlightNode(nodeData);
    }

    // ── The marks of the definitions in the source, and the shortcut that shows one ──────
    if (this._onDefinitions) this._onDefinitions(data.definitions || null, { file: data.File, line: data.Line });
    if (reveal && data.definitions && this._onShowSource) {
      var index = reveal === 'function' ? (this._revealIndex[nodeId] = nodeId in this._revealIndex ? this._revealIndex[nodeId] + 1 : 0) : 0;
      var place = definitionPlace(data.definitions, reveal, index);
      if (place && (!this._canShowSource || this._canShowSource(place.file))) this._onShowSource(place);
    }

    // ── Opaque-node dimming ───────────────────────────────────────────────────
    // For container_update nodes, dim everything except the live-set members.
    if (this._onOpaqueNodes) {
      var liveSet = (data.type === 'container_update' && data.internal)
        ? (data.internal.is_live || [])
        : [];
      this._onOpaqueNodes(liveSet);
    }

    // ── Duration plot ─────────────────────────────────────────────────────────
    this._renderDurationPlot(
      document.getElementById('plot'),
      data.durations,
      nodeId
    );
  }

  // ── Duration plot ────────────────────────────────────────────────────────────
  // SVG bar chart of per-iteration durations, coloured by the provider's current
  // spectrum using the trace-wide min/max range for consistency with the graph.

  _renderDurationPlot(container, durations, nodeId) {
    if (!container) return;
    container.innerHTML = '';

    if (!durations || durations.length < 2) {
      container.style.display = 'none';
      return;
    }
    container.style.display = 'block';

    var vals  = durations.map(function(d) { return d.y; });
    var st    = _durationStats(vals);
    var n     = vals.length;
    var dark  = document.documentElement.classList.contains('dark-mode');

    // ── Stats grid ────────────────────────────────────────────────────────────
    function _statCell(k, v) {
      return '<div class="stat-cell"><span class="stat-key">' + k +
             '</span><span class="stat-val">' + v + '</span></div>';
    }
    var statsHtml =
      '<div class="stat-grid">' +
      _statCell('Min',     formatDuration(st.min))    +
      _statCell('Max',     formatDuration(st.max))    +
      _statCell('Iters',   n)                  +
      _statCell('Mean',    formatDuration(st.mean))   +
      _statCell('Median',  formatDuration(st.median)) +
      _statCell('Std Dev', formatDuration(st.stddev)) +
      '</div>';

    // ── SVG bar chart ─────────────────────────────────────────────────────────
    // Three-part layout (fixed label SVG + stretchy bar SVG + plain HTML axis)
    // so text is never distorted by horizontal scaling.
    var LABEL_W  = 40;
    var VW       = 260;
    var R_PAD    = 10;
    var BAR_AREA = VW - R_PAD;
    var BAR_MIN  = 8;
    var ROW_H    = 10;
    var BAR_H    = 7;
    var svgH     = n * ROW_H + 1;
    var localRange = st.max - st.min || 1;

    // Use the trace-wide duration range (same scale as graph/Gantt node colours)
    // so the spectrum is consistent across all views.
    var mm         = this._provider.lastMinmax && this._provider.lastMinmax['duration-total'];
    var globalMin   = mm ? mm.min : st.min;
    var globalRange = mm ? (mm.max - mm.min) || 1 : localRange;

    var textColor = dark ? '#9a9a9a' : '#888888';
    var axisColor = dark ? '#444444' : '#cccccc';

    // Label SVG (fixed width, no distortion)
    var lblLines = [
      '<svg xmlns="http://www.w3.org/2000/svg"',
      ' width="' + LABEL_W + '" height="' + svgH + '"',
      ' style="flex-shrink:0;display:block;font-family:sans-serif;font-size:8px">',
    ];
    for (var i = 0; i < n; i++) {
      var yTop = i * ROW_H + 1;
      lblLines.push(
        '<text x="' + (LABEL_W - 3) + '" y="' + (yTop + BAR_H - 1) + '"' +
        ' text-anchor="end" fill="' + textColor + '">' + (i + 1) + '</text>'
      );
    }
    lblLines.push('</svg>');

    // Bar SVG (stretchy, preserveAspectRatio=none)
    var provider = this._provider;
    var barLines = [
      '<svg xmlns="http://www.w3.org/2000/svg"',
      ' width="100%" height="' + svgH + '"',
      ' viewBox="0 0 ' + VW + ' ' + svgH + '"',
      ' preserveAspectRatio="none"',
      ' style="flex:1;min-width:0;display:block">',
    ];
    for (var i = 0; i < n; i++) {
      var yTop      = i * ROW_H + 1;
      var localNorm = (vals[i] - st.min) / localRange;
      var bw        = BAR_MIN + localNorm * (BAR_AREA - BAR_MIN);
      var colorNorm = mm && provider.settings.get('node-color-log') ? provider.normValue('duration-total', vals[i], undefined, true)
        : Math.max(0, Math.min(1, (vals[i] - globalMin) / globalRange));
      var fill      = provider.spectrumColor(colorNorm);
      barLines.push(
        '<rect x="0" y="' + yTop + '" width="' + bw.toFixed(1) + '"' +
        ' height="' + BAR_H + '" fill="' + fill + '" rx="1"' +
        ' data-node-id="' + nodeId + '" data-iter-idx="' + i + '"' +
        ' style="cursor:pointer">' +
        '<title>Iteration ' + (i + 1) + ': ' + formatDuration(vals[i]) + '</title>' +
        '</rect>'
      );
    }
    barLines.push(
      '<line x1="0" y1="' + (n * ROW_H) + '" x2="' + (VW - R_PAD) + '" y2="' + (n * ROW_H) + '"' +
      ' stroke="' + axisColor + '" stroke-width="1"/>'
    );
    barLines.push('</svg>');

    // X-axis labels (plain HTML, no SVG distortion)
    var axisRow =
      '<div style="display:flex;justify-content:space-between;' +
      'padding-left:' + LABEL_W + 'px;' +
      'font-family:sans-serif;font-size:0.75em;color:' + textColor + '">' +
      '<span>' + formatDuration(st.min) + '</span>' +
      '<span>' + formatDuration(st.max) + '</span>' +
      '</div>';

    // Delegated click handler — fires _onSelectIteration callback.
    var onSelectIteration = this._onSelectIteration;
    container.onclick = function(ev) {
      var bar = ev.target.closest('rect[data-iter-idx]');
      if (!bar) return;
      if (onSelectIteration)
        onSelectIteration(bar.dataset.nodeId, parseInt(bar.dataset.iterIdx, 10));
    };

    container.innerHTML =
      '<div class="plot-heading">Iteration Durations</div>' +
      statsHtml +
      '<div style="display:flex;align-items:flex-start;padding:4px 0 0">' +
      lblLines.join('') + barLines.join('') +
      '</div>' +
      axisRow;
  }
}
