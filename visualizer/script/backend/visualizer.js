// visualizer.js — Web Worker replacement for Flask's visualizer.py.
//
// Loaded as an ES-module worker:
//   const worker = new Worker('./backend-js/visualizer.js', { type: 'module' });
//
// ── Message protocol ──────────────────────────────────────────────────────────
//
// Main thread → Worker:  { id: <string>, type: <string>, ...payload }
// Worker → Main thread:  { id: <string>, type: 'result',  ...result  }
//                    or:  { id: <string>, type: 'error',   error: <string> }
//
// Message types (replace the corresponding Flask routes):
//
//   'load'          POST /upload     — receive trace JSON + source files
//   'loadExample'   GET  /load_example — fetch a built-in example by index
//   'loadSnapshots' POST /upload_snapshots — merge additional snapshot files
//   'graph'         GET  /graph      — build graph and return Cytoscape data
//   'getData'       GET  /get_data   — return node info + snapshot content
//   'note'          add, change, remove, list and export the notes
//
// All parameter names in 'graph' match the Flask query-string keys exactly so
// the existing frontend fetchGraphDataAndRender() can be adapted with minimal
// changes (just swap fetch() for postMessage()).

'use strict';

import { UpdateNode } from './node.js';
import { eventCounts as _eventCountsOf } from './event_counts.js';
import { buildDisplayGraph } from './pipeline.js';
import { Notes, traceMark } from './notes.js';
import { notesMarkdown } from './notes_markdown.js';
import { computeTraceLineRanges as _computeTraceLineRanges, formatTraceForDisplay as _formatTraceForDisplay, preprocessFilePaths as _preprocessFilePaths, parseTrace as _parseTrace, headerInstances, threadRunsOf, withNotes } from './trace.js';
import { evictEvents, isInitialization, isKernelCompile, isInternalData } from '../initialization.js';
import { presentCategories } from '../categories.js';
import { memoryProfile, mockAllocationSizes, deviceMemory, coherency, copyStates, hostStates } from './memory.js';
import { isMpiHeader as _isMpiHeader, mergeMpiTraces as _mergeMpiTraces } from './mpi.js';

// ── Module-level state (mirrors Flask globals) ────────────────────────────────

let _eventData       = null;   // parsed trace events array
let _eventCounts     = null;
let _counterSources  = null;        // where the counters of the calls come from (the header of the trace says)
let _instances       = new Map();   // where the instances of the trace are defined (headerInstances of its header)
let _traceHeader     = null;   // the header of the trace, if it has one ({ header, data } traces)
let _mpi             = null;   // what the merge of the trace files of an MPI program says: { mpi, warnings, divergence }, or null
let _cppFiles        = {};     // { basename: content }
let _traceFilename   = null;
let _traceJsonRaw    = null;   // original file text (verbatim for source pane)
let _traceLineRanges = [];     // [[startLine, endLine], …] per top-level event
let _traceDisplayText = null;   // the code view's text of the trace (formatted if the file is unreadable) and the line ranges of its events
let _traceDisplayRanges = [];
let _snapshotFiles   = {};     // { basename: text } — extracted by main thread
let _graph           = null;   // DirectedGraph from the most recent 'graph' call
const _notes         = new Notes();   // of the loaded trace
let _fileNotes       = new Set();   // the uids of the notes of the trace file
let _traceMark       = null;
let _fusionOptions   = {};     // those of the last 'graph' request: what a note on a fusion node was made with

// Base URL for fetching examples and library files — one level above this
// script, i.e. the visualizer root.
// the bundle that an editor runs as a worker has no import.meta: no base, and it is given the URLs it needs
const _BASE_URL     = import.meta.url ? new URL('..', import.meta.url).href : '';
// the page, or the extension that hosts it, can set where the library headers are
let _LIB_ROOT_URL = _BASE_URL + '../static/skepu-lib/';
let _LIB_DNN_URL  = _BASE_URL + '../static/skepu-lib/dnn/';

export function setLibRootUrl(url) {
    _LIB_ROOT_URL = url;
}

export function setLibDNNUrl(url) {
    _LIB_DNN_URL = url;
}

// ── How the worker gets a file by its URL ─────────────────────────────────────
// By fetch in a browser. A worker in an editor's webview cannot: it is made of a copy of this script (a blob), and the webview does not serve such a
// worker's requests: they wait 30 seconds and fail (408). There the page fetches for the worker: the request goes to the page as the message
// { type: 'fetch', fetchId, url }, and the reply is { type: 'fetched', fetchId, ok, status, statusText, text }.
let _fetch = url => fetch(url);
const _fetchesOfPage = new Map();   // fetchId → resolve
let _fetchSeq = 0;

function _fetchByPage() {
    _fetch = url => new Promise(resolve => {
        const fetchId = ++_fetchSeq;
        _fetchesOfPage.set(fetchId, resolve);
        self.postMessage({ type: 'fetch', fetchId, url });
    }).then(r => ({ ok: r.ok, status: r.status, statusText: r.statusText, text: async () => r.text, json: async () => JSON.parse(r.text) }));
}

// Cached index of available library headers: { root: [...], dnn: [...] }.
// null = not yet fetched; { root: [], dnn: [] } = fetched but unavailable.
let _libIndex = null;


// ── Library file loading ──────────────────────────────────────────────────────
// Port of find_library_files() in visualizer.py.
//
// Reads static/skepu-lib/index.json (generated by `make skepu-lib`) to learn
// which headers are available, then fetches whichever ones are actually
// referenced in the loaded trace.  Results are merged into _cppFiles so they
// appear in the source pane alongside user-uploaded files.
//
// Silently does nothing if the index is absent (skepu-lib not bundled) or if
// a referenced file cannot be fetched.

async function _ensureLibIndex() {
    if (_libIndex !== null) return;
    try {
        const r = await _fetch(_LIB_ROOT_URL + 'index.json');
        _libIndex = r.ok ? await r.json() : { root: [], dnn: [] };
    } catch {
        _libIndex = { root: [], dnn: [] };
    }
}

async function _fetchLibraryFiles() {
    await _ensureLibIndex();
    if (!_libIndex.root.length && !_libIndex.dnn.length) return;

    // Collect basenames of every file referenced in the trace.
    const referenced = new Set(
        _eventData
            .map(ev => ev.file || '')
            .filter(Boolean)
            .map(f => f.split('/').pop().split('\\').pop())
    );

    const fetches = [];

    for (const name of _libIndex.root) {
        if (referenced.has(name) && !(name in _cppFiles)) {
            fetches.push(
                _fetch(_LIB_ROOT_URL + name)
                    .then(r => r.ok ? r.text() : null)
                    .then(text => { if (text !== null) _cppFiles[name] = text; })
                    .catch(() => {})
            );
        }
    }

    for (const name of _libIndex.dnn) {
        if (referenced.has(name) && !(name in _cppFiles)) {
            fetches.push(
                _fetch(_LIB_DNN_URL + name)
                    .then(r => r.ok ? r.text() : null)
                    .then(text => { if (text !== null) _cppFiles[name] = text; })
                    .catch(() => {})
            );
        }
    }

    await Promise.all(fetches);
}

// ── The trace files of a program ──────────────────────────────────────────────
// A program is one trace file, or the trace files of an MPI program (one for each process: see
// TRACE_FORMAT.md), which are merged into the trace of the first process with what every process did added to
// the calls (mpi.js).  files: [{ name, text }].  Sets the state; returns what the loaders reply with, and the
// text of the trace that the trace pane shows (the one that the events and their line ranges are of).

function _installTraces(files) {
    const parsed = files.map(f => ({ name: f.name, text: f.text, ..._parseTrace(f.text) }));
    let primary = parsed[0];
    _mpi = null;
    if (parsed.some(f => _isMpiHeader(f.header))) {
        const merged = _mergeMpiTraces(parsed.map(f => ({ name: f.name, trace: { header: f.header, events: f.events } })));
        primary = parsed.find(f => f.header?.mpi?.role === 'full') ?? parsed[0];
        _eventData   = merged.events;
        _traceHeader = merged.header;
        _mpi = { mpi: merged.mpi, warnings: merged.warnings, divergence: merged.divergence,
                 rankTraces: _rankTraces(parsed, primary, merged.events) };
    } else {
        if (parsed.length > 1) throw new Error('Several trace files, but they are not the files of an MPI program');
        _eventData   = primary.events;
        _traceHeader = primary.header;
    }
    _eventCounts     = _eventCountsOf(_eventData);
    mockAllocationSizes(_eventData);   // TEMPORARY(mock-allocation-sizes)
    _instances       = headerInstances(_traceHeader);
    _counterSources  = _traceHeader?.counters ?? null;
    _traceJsonRaw    = primary.text;
    _traceFilename   = primary.name;
    // the ranges of the file are for the editor, which shows the file; the code view of the page shows a formatted copy of a trace that is compact
    const display = _formatTraceForDisplay(primary.text);
    _traceDisplayText   = display.text;
    _traceDisplayRanges = display.ranges;
    _traceLineRanges    = display.text === primary.text ? display.ranges : _computeTraceLineRanges(primary.text);
    _graph           = null;
    _notes.clear();
    _notes.load(primary.notes);
    _fileNotes       = new Set(_notes.saved().map(note => note.uid));
    _preprocessFilePaths(_eventData);
}

// The other trace files of an MPI program, for the trace pane: [{ rank, name, text, ranges }], where ranges[i] is the
// range of lines in the file of the i-th event of the primary trace (null if the file has nothing for it).
function _rankTraces(parsed, primary, events) {
    const out = [];
    for (const f of parsed) {
        if (f === primary) continue;
        const shown = _formatTraceForDisplay(f.text);   // these files are only shown, in the trace pane: the text and the ranges are those of the formatted copy
        const lines = shown.ranges;
        const calls = new Map(), comms = new Map();
        f.events.forEach((e, i) => {
            if (e.type === 'rank_call') calls.set(e.seq, lines[i]);
            else if (e.type === 'rank_communication') comms.set(e.comm_seq, lines[i]);
        });
        const ranges = events.map(e =>
            e.type === 'communication' ? comms.get(e.comm_seq) ?? null
            : (e.type === 'skeleton_call' || e.type === 'external') && e.seq != null ? calls.get(e.seq) ?? null : null);
        out.push({ rank: f.header.mpi.rank, name: f.name, text: shown.text, ranges });
    }
    return out;
}

// What a reply says about the merge of the files of an MPI program (nothing for other traces)
function _mpiReply() {
    return _mpi ? { mpi: _mpi.mpi, warnings: _mpi.warnings, divergence: _mpi.divergence, rankTraces: _mpi.rankTraces } : {};
}

// ── Handler: load ─────────────────────────────────────────────────────────────
// Replaces POST /upload.
// Payload: { traceJson, traceFilename?, traceFiles?, cppFiles?, snapshotFiles? }
//   traceJson      — raw JSON text of the trace file
//   traceFilename  — display name (default 'trace.json')
//   traceFiles     — [{ name, text }]: the trace files of an MPI program, instead of traceJson
//   cppFiles       — { basename: content } source files
//   snapshotFiles  — { basename: content } already-extracted snapshot data
// Result: { traceFilename, traceLineRanges, cppFiles, eventCount }

async function _handleLoad({ traceJson, traceFilename = 'trace.json', traceFiles = null, cppFiles = {}, snapshotFiles = {} }) {
    _installTraces(traceFiles ?? [{ name: traceFilename, text: traceJson }]);
    _traceMark       = await traceMark(_traceJsonRaw);
    _cppFiles        = { ...cppFiles };
    _snapshotFiles   = { ...snapshotFiles };
    await _fetchLibraryFiles();
    return {
        traceFilename:   _traceFilename,
        traceLineRanges: _traceLineRanges,
        traceJsonRaw:    _traceJsonRaw,
        traceDisplayText:   _traceDisplayText,
        traceDisplayRanges: _traceDisplayRanges,
        cppFiles:        _cppFiles,
        eventCount:      _eventData.length,
        header:          _traceHeader,
        eventCounts:     _eventCounts,
        traceMark:       _traceMark,
        ..._mpiReply(),
    };
}

// ── Handler: loadExample ──────────────────────────────────────────────────────
// Replaces GET /load_example.
// Payload: { index, backend? }
// Fetches examples/examples.json relative to the visualizer root, then fetches
// the trace and source files for the chosen example.
// Result: same as _handleLoad

async function _handleLoadExample({ index, backend }) {
    const exUrl   = new URL('../examples/examples.json', _BASE_URL).href;
    const examples = await _fetch(exUrl).then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); });

    if (index < 0 || index >= examples.length)
        throw new RangeError('Example index out of range: ' + index);

    const ex         = examples[index];
    const traceDict  = ex.trace ?? {};
    const chosen     = backend ?? Object.keys(traceDict)[0];
    if (!(chosen in traceDict))
        throw new Error('Backend not available for this example: ' + chosen);

    // the trace files of an MPI program are an array of paths
    const traceRelPaths = [].concat(traceDict[chosen]);
    const traceFiles = await Promise.all(traceRelPaths.map(async rel => {
        const url = new URL('../examples/' + rel, _BASE_URL).href;
        const text = await _fetch(url).then(r => { if (!r.ok) throw new Error(r.statusText); return r.text(); });
        return { name: rel.split('/').pop(), text };
    }));
    _installTraces(traceFiles);
    _traceMark       = await traceMark(_traceJsonRaw);
    _cppFiles        = {};
    _snapshotFiles   = {};

    // Fetch accompanying source files.
    // the source files: one list, or a list for each backend, with "default" for the others: the MPI version of a program can differ
    const cppList = Array.isArray(ex.cpp_files) ? ex.cpp_files : (ex.cpp_files?.[chosen] ?? ex.cpp_files?.default ?? []);
    for (const relPath of cppList) {
        const url = new URL('../examples/' + relPath, _BASE_URL).href;
        try {
            const content = await _fetch(url).then(r => r.ok ? r.text() : Promise.reject(r.statusText));
            _cppFiles[relPath.split('/').pop()] = content;
        } catch { /* missing file — skip silently */ }
    }

    await _fetchLibraryFiles();

    // Snapshot archives must be pre-extracted by the main thread (we have no
    // zip library here) and sent as a subsequent 'loadSnapshots' message.
    // As a fallback, note which archive the main thread should fetch+extract.
    const sa = ex.snapshot_archive;
    const archiveRel = typeof sa === 'string' ? sa
                     : (sa && typeof sa === 'object') ? (sa[chosen] ?? null)
                     : null;

    return {
        traceFilename:    _traceFilename,
        traceLineRanges:  _traceLineRanges,
        traceJsonRaw:     _traceJsonRaw,
        traceDisplayText:   _traceDisplayText,
        traceDisplayRanges: _traceDisplayRanges,
        cppFiles:         _cppFiles,
        eventCount:       _eventData.length,
        header:           _traceHeader,
        eventCounts:      _eventCounts,
        traceMark:        _traceMark,
        ..._mpiReply(),
        // Tell the main thread which archive to extract + send back, if any.
        snapshotArchiveUrl: archiveRel
            ? new URL('../examples/' + archiveRel, _BASE_URL).href
            : null,
    };
}

// ── Handler: loadSnapshots ────────────────────────────────────────────────────
// Replaces POST /upload_snapshots.
// Payload: { snapshotFiles }   — { basename: text } merged into current set
// Result:  { count }           — total number of snapshot files now held

function _handleLoadSnapshots({ snapshotFiles = {} }) {
    Object.assign(_snapshotFiles, snapshotFiles);
    return { count: Object.keys(_snapshotFiles).length };
}

// ── Handler: graph ────────────────────────────────────────────────────────────
// Replaces GET /graph.
// Parameter names match the Flask query-string keys exactly so the frontend
// requires only a minimal shim (postMessage instead of fetch).
//
// Payload: {
//   container_allocations, container_deallocations, container_snapshots, container_transfers, kernel_compiles, prng_forwards, synchronizations,
//   show_scalars, anti_deps, data_as_edges,
//   show_regions, expand_all_regions, first_load,
//   collapse_iteration, fusion_analysis, fusion_ignore_regions, fusion_ignore_snapshots, show_virtual_alias,
//   expanded_regions      — comma-separated persistent_region_id list
//   collapsed_fusions     — comma-separated persistent_fusion_id list (fusion nodes start expanded)
//   aggregate_by          — 'name' | 'name-location': what iterations are aggregated by (collapse_iteration)
// }
// All boolean params are actual JS booleans (not "true"/"false" strings).
//
// Result: { nodes, edges, event_count, snapshot_count, fusion_hints,
//           all_region_pids, auto_expand_regions, timeline_nodes, badge_nodes,
//           request_time, response_time }

// The runs of the threads of the trace (SKEPU_TRACE_THREADS): [[thread, start, end, cpu]], and what the header says about the threads and the CPUs; nothing for a
// trace that has none. The events themselves are not nodes of the graph.
function _threadReply() {
    const runs = threadRunsOf(_eventData);
    if (!runs.length) return {};
    return { thread_runs: runs, thread_info: { threads: _traceHeader?.threads ?? [], cpus: _traceHeader?.cpus ?? [], sampling: _traceHeader?.thread_sampling ?? null } };
}

// The memory of the devices and the coherency of the containers on them, for a trace with device buffers; the states of the host's copies, where known.
function _deviceReply(events) {
    const devices = deviceMemory(events, _traceHeader), host = hostStates(events);
    return { ...(devices.length ? { device_memory: devices, coherency: coherency(events) } : {}), ...(host ? { host_states: host } : {}) };
}

function _handleGraph({
    mode                    = 'dependence-dag',
    container_allocations   = false,
    container_deallocations = false,
    container_snapshots     = false,
    container_transfers     = false,
    kernel_compiles         = false,
    internal_data,                     // temporaries of SkePU. true: nodes as other data; false: dropped; not given: kept, without nodes
    prng_forwards           = false,
    synchronizations        = false,
    transfer_copy_times     = false,
    show_communications     = true,
    show_scalars            = false,
    anti_deps               = false,
    data_as_edges           = false,
    show_regions            = false,
    expand_all_regions      = false,
    first_load              = false,
    collapse_iteration      = false,
    fusion_analysis         = false,
    fusion_ignore_regions   = false,
    fusion_ignore_snapshots = false,
    show_virtual_alias      = false,
    expanded_regions        = '',
    collapsed_fusions       = '',
    aggregate_by            = 'name',
    ignore_initialization   = false,
} = {}) {
    if (!_eventData) {
        // No trace loaded yet.  Return a minimal empty-graph response so the
        // page initialises cleanly without a console error.  This only happens
        // in static/worker mode where the page loads before any trace is chosen;
        // Flask always has a trace in server state before serving the main page.
        const t = Date.now() / 1000;
        return {
            nodes: [], edges: [],
            event_count: 0, snapshot_count: 0,
            fusion_hints: [], all_region_pids: [], all_fusion_pids: [], region_parents: {},
            auto_expand_regions: false,
            timeline_nodes: [], badge_nodes: [],
            request_time: t, response_time: t,
        };
    }

    _fusionOptions = { fusion_ignore_regions, fusion_ignore_snapshots };
    const t0 = Date.now() / 1000;   // seconds since epoch — matches Flask's time.time()
    let fusionHints;

    // Re-preprocess paths on every build (idempotent after first call, matches Flask).
    // dropped events never reach a view: the initialization events, the kernel builds and the temporaries, if left out
    const events = evictEvents(_eventData, e => (ignore_initialization && isInitialization(e)) || (!kernel_compiles && isKernelCompile(e))
        || (internal_data === false && isInternalData(e)));
    ({ graph: _graph, fusionHints } = buildDisplayGraph(events, {
        mode, container_allocations, container_deallocations, container_snapshots, container_transfers, kernel_compiles, prng_forwards, synchronizations, transfer_copy_times, show_communications,
        internal_data: internal_data === true, show_scalars, anti_deps, data_as_edges, show_regions,
        collapse_iteration, fusion_analysis, fusion_ignore_regions, fusion_ignore_snapshots, show_virtual_alias, aggregate_by, instances: _instances, counter_sources: _counterSources,
        notes: _notes,
    }));

    const snapshotEvents = events.filter(e => e.type === 'snapshot');

    // Small traces are pre-expanded on first load so the user sees the full
    // structure without manually opening every region.
    const REGION_AUTO_EXPAND_THRESHOLD = 200;
    const autoExpandRegions = first_load && events.length < REGION_AUTO_EXPAND_THRESHOLD;
    const expandAll         = expand_all_regions || autoExpandRegions;

    const expandedPids = expanded_regions
        ? new Set(expanded_regions.split(',').filter(Boolean))
        : new Set();

    const collapsedFusions = collapsed_fusions ? collapsed_fusions.split(',').filter(Boolean) : [];

    const [nodes, edges, allRegionPids, allFusionPids, nesting] = _graph.toCytoscape([...expandedPids], expandAll, collapsedFusions);
    const [timelineNodes, badgeNodes]                  = _graph.toTimelineAndBadges([...expandedPids], expandAll, collapsedFusions);

    const t1 = Date.now() / 1000;   // seconds since epoch

    return {
        nodes,
        edges,
        event_count:         events === _eventData ? events.length : events.filter(e => e.type !== 'evicted').length,
        snapshot_count:      snapshotEvents.length,
        fusion_hints:        fusionHints,
        all_region_pids:     allRegionPids,
        all_fusion_pids:     allFusionPids,
        region_parents:      nesting,
        auto_expand_regions: autoExpandRegions,
        timeline_nodes:      timelineNodes,
        // all of them, also those that the graph hides: the timeline and Circle Packing mark their nodes
        notes:               _graph.getAllNodes().filter(n => n.type === 'note').map(n => ({ id: n.noteId, anchor_id: n.anchorId, of: n.of, text: n.text, tint: n.tint })),
        categories:          presentCategories(events),
        memory:              memoryProfile(events),
        ...(_deviceReply(events)),
        ...(_threadReply()),
        badge_nodes:         badgeNodes,
        request_time:        t0,
        response_time:       t1,
    };
}

const _DATA_NODES = new Set(['allocation', 'deallocation', 'transfer', 'container_update']);

// The copies of the container of a data node after each of its iterations (memory.js: copyStates). A merged node can have a container for each.
function _memoryStates(node) {
    if (!_DATA_NODES.has(node.type)) return null;
    const containerAt = event => {
        if (node.type !== 'container_update') return event?.object_id;
        const outputs = event?.outputs ?? [];
        return outputs.includes(node.objectId) ? node.objectId : outputs.find(id => _graph.labelForID(id) === node.label) ?? node.objectId;
    };
    const states = copyStates(_eventData, node.traceIndices.map(i => [i, containerAt(_eventData[i])]));
    return states?.some(Boolean) ? states : null;
}

// ── Handler: getData ──────────────────────────────────────────────────────────
// Replaces GET /get_data.
// Payload: { nodeId }  — node UUID (worker mode); Flask mode passes { id } via query string
// Result:  infoData object (see Node.infoData()), extended with optional keys:
//   content_snapshots              — array of snapshot file texts
//   content_snapshot_labels        — parallel array of display labels
//   content_snapshot_virtual_label — virtual-container group label (if applicable)
//   notes                          — [{ id, text, tint }], the notes of the node
//   memory_states                  — of a data node, for each iteration: [[memory, text]] or null

function _handleGetData({ id, nodeId }) {
    // Accept both 'nodeId' (worker-mode RPC, avoids collision with seq id) and
    // legacy 'id' (Flask query-string forwarded directly) so both modes work.
    const resolvedId = nodeId !== undefined ? nodeId : id;
    if (!_graph) throw new Error('No graph built yet — send a "graph" message first');
    const node = _graph.getNodeById(resolvedId);
    if (!node)  throw new Error('Node not found: ' + resolvedId);

    const infoData = node.infoData();
    const notes = _graph.getAllNodes().filter(n => n.anchorId === node.id).map(n => ({ id: n.noteId, text: n.text, tint: n.tint }));
    if (notes.length) infoData.notes = notes;
    const states = _memoryStates(node);
    if (states) infoData.memory_states = states;
    const hasSnapshots = Object.keys(_snapshotFiles).length > 0;

    // ── Virtual-container path ────────────────────────────────────────────────
    // When iteration-coalescing is active and the node belongs to a virtual
    // container group, interleave snapshots from all sibling members ordered
    // by execution (total_order).

    const virtualId    = node.virtualId ?? null;
    const isAggregated = (node.iterationCount ?? 1) > 1;

    if (virtualId !== null && isAggregated && virtualId in _graph._virtual_containers) {
        const vcInfo   = _graph._virtual_containers[String(virtualId)];
        const vcLabel  = vcInfo.label;
        const vcObjIds = vcInfo.object_ids;

        // Collect the UpdateNodes of each object_id in the group. A container is usually
        // updated by several nodes (its initialisation and the iterations, which are
        // coalesced into one node), and its snapshots are spread over all of them.
        const oidToNodes = {};
        for (const n of _graph.getAllNodes()) {
            if (n instanceof UpdateNode && String(n.virtualId ?? '') === String(virtualId))
                (oidToNodes[n.objectId] ??= []).push(n);
        }

        const siblings      = vcObjIds.map(oid => oidToNodes[oid]).filter(Boolean);
        const siblingLabels = siblings.map(ns => ns[0].label);

        if (hasSnapshots && siblings.length > 0) {
            // each container's snapshots in execution order: [total_order, file] pairs
            const fileLists = siblings.map(ns => ns
                .flatMap(n => n.snapshotDataFiles ?? [])
                .sort((a, b) => (a[0] == null ? 1 : 0) - (b[0] == null ? 1 : 0)
                             || (a[0] ?? 0) - (b[0] ?? 0)));
            const maxIters  = Math.max(...fileLists.map(fl => fl.length), 0);

            const combinedFiles  = [];
            const combinedLabels = [];

            for (let j = 0; j < maxIters; j++) {
                // Gather this iteration's slot across all members, sort by total_order.
                const slot = [];
                for (let i = 0; i < fileLists.length; i++) {
                    if (j < fileLists[i].length) {
                        const [order, file] = fileLists[i][j];
                        slot.push({ order, file, label: `${siblingLabels[i]}@${j + 1}` });
                    }
                }
                slot.sort((a, b) => (a.order == null ? 1 : 0) - (b.order == null ? 1 : 0)
                                 || (a.order ?? 0) - (b.order ?? 0));
                for (const { file, label } of slot) {
                    combinedFiles.push(file);
                    combinedLabels.push(label);
                }
            }

            const snapshots = [], validLabels = [];
            for (let i = 0; i < combinedFiles.length; i++) {
                const basename = combinedFiles[i].split(/[/\\]/).pop();
                const content  = _snapshotFiles[basename];
                if (content != null) { snapshots.push(content); validLabels.push(combinedLabels[i]); }
            }
            if (snapshots.length > 0) {
                infoData.content_snapshots              = snapshots;
                infoData.content_snapshot_labels        = validLabels;
                infoData.content_snapshot_virtual_label = vcLabel;
            }
        }

    // ── Plain (non-virtual) path ──────────────────────────────────────────────
    } else {
        const dataFiles = node.snapshotDataFiles ?? [];
        if (dataFiles.length > 0 && hasSnapshots) {
            const snapshots = [];
            for (const [, file] of dataFiles) {
                const basename = file.split(/[/\\]/).pop();
                const content  = _snapshotFiles[basename];
                if (content != null) snapshots.push(content);
            }
            if (snapshots.length > 0) infoData.content_snapshots = snapshots;
        }
    }

    return infoData;
}

// ── Handler: note ─────────────────────────────────────────────────────────────
// Payload: { action: 'add', nodeId (null: a note of the program) } | { action: 'set', noteId, text?, tint? } | { action: 'remove', noteId } | { action: 'list' }
//          | { action: 'saveTrace' } | { action: 'saveMarkdown' } | { action: 'restore', changes }
// Result:  add: { node, edge | null } to add to the shown graph; set, remove: { found }; list: { notes, fileDiffers }, the latter if saving the
//          file is of use; saveTrace, saveMarkdown: { fileName, content }. add, and set or remove of an existing note, also give
//          { kept: { mark, uid, note, inFile } }: the page keeps it (session_store.js) and sends it with 'restore' when the trace is reloaded.

// every node that a note can be on, one for each iteration
const _EVERY_NODE = {
    mode: 'dependence-dag', show_regions: true, collapse_iteration: false, fusion_analysis: true, container_allocations: true,
    container_deallocations: true, container_snapshots: true, container_transfers: true, kernel_compiles: true, internal_data: true, prng_forwards: true, synchronizations: true,
    show_scalars: true,
};

function _handleNote({ action, nodeId, noteId, text, tint, changes }) {
    if (action === 'list') return { notes: _notes.list(), fileDiffers: _fileNotes.size > 0 || _notes.list().length > 0 };
    if (action === 'saveTrace' || action === 'saveMarkdown') {
        const base = _traceFilename.replace(/(\.notes)?\.[^.]*$/, '') + '.notes';
        if (action === 'saveTrace') return { fileName: base + '.json', content: withNotes(_traceJsonRaw, _notes.saved()) };
        const { graph } = buildDisplayGraph(_eventData, { ..._fusionOptions, ..._EVERY_NODE, instances: _instances });
        return { fileName: base + '.md', content: notesMarkdown(graph, _notes.list(), _traceFilename) };
    }
    if (action === 'restore') {   // before the first graph of the trace
        _notes.merge(changes);
        return {};
    }
    if (!_graph) throw new Error('No graph built yet — send a "graph" message first');
    const change = (uid, note) => ({ mark: _traceMark, uid, note, inFile: _fileNotes.has(uid) });
    if (action === 'add') {
        const node = _notes.add(_graph, nodeId), note = _notes.entry(node.noteId);
        return { ..._graph.noteElements(node), kept: change(note.uid, note) };
    }
    if (action !== 'set' && action !== 'remove') throw new Error('Unknown note action: ' + JSON.stringify(action));
    const uid = _notes.entry(noteId)?.uid;
    const found = action === 'set' ? _notes.set(_graph, noteId, { text, tint }) : _notes.remove(_graph, noteId);
    return found ? { found, kept: change(uid, _notes.entry(noteId)) } : { found };
}

// ── Message dispatch ──────────────────────────────────────────────────────────

self.onmessage = async function onMessage(evt) {
    // the page's reply to a fetch of the worker (see _fetchByPage)
    if (evt.data.type === 'fetched') {
        const resolve = _fetchesOfPage.get(evt.data.fetchId);
        _fetchesOfPage.delete(evt.data.fetchId);
        if (resolve) resolve(evt.data);
        return;
    }
    const { id, type, ...payload } = evt.data;
    try {
        let result;
        switch (type) {
            case 'init_vscode_extension':
                _fetchByPage();
                setLibRootUrl(evt.data.skepuLib);
                setLibDNNUrl(evt.data.skepuDNN);
                break;
            case 'load':          result = await _handleLoad(payload);        break;
            case 'loadExample':   result = await _handleLoadExample(payload); break;
            case 'loadSnapshots': result = _handleLoadSnapshots(payload);     break;
            case 'graph':         result = _handleGraph(payload);             break;
            case 'getData':       result = _handleGetData(payload);           break;
            case 'note':      result = _handleNote(payload);          break;
            default: throw new Error('Unknown message type: ' + JSON.stringify(type));
        }
        self.postMessage({ id, type: 'result', ...result });
    } catch (err) {
        self.postMessage({ id, type: 'error', error: err.message ?? String(err) });
    }
};