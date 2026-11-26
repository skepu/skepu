// transport.js — Worker RPC transport for the visualizer backend.
//
// Must be initialised once via initWorkerBackend() before fetchGraph or
// fetchGetData are called.  worker-loader.js does this on page load.
//
// ── Usage ────────────────────────────────────────────────────────────────────
//
//   import { initWorkerBackend, fetchGraph, fetchGetData, workerCall }
//       from './transport.js';
//
//   // Call once, before any render:
//   initWorkerBackend(new Worker('./backend/visualizer.js', { type: 'module' }));
//
//   // Graph data:
//   const data = await fetchGraph({ container_allocations: true, … });
//
//   // Node info:
//   const info = await fetchGetData(nodeId);
//
//   // Any other worker message:
//   const result = await workerCall('load', { traceJson, cppFiles });

'use strict';

// ── Internal RPC state ────────────────────────────────────────────────────────

let _worker  = null;          // set by initWorkerBackend()
let _pending = new Map();     // id → { resolve, reject }
let _seq     = 0;


let _workerReady;
let _workerReadyResolve;

_workerReady = new Promise(function(resolve) {
    _workerReadyResolve = resolve;
});

async function _call(type, payload) {
    const worker = await _workerReady;
    //if (!_worker) throw new Error('transport: worker not initialised — call initWorkerBackend() first');
    return new Promise(function(resolve, reject) {
        var id = String(++_seq);
        _pending.set(id, { resolve: resolve, reject: reject });
        _worker.postMessage(Object.assign({ id: id, type: type }, payload));
    });
}

// ── Public API ────────────────────────────────────────────────────────────────

/**
 * Initialise the transport with a spawned Web Worker instance.
 * Must be called before any other function in this module.
 * @param {Worker} worker
 */
export function initWorkerBackend(worker) {
    worker.addEventListener('message', function(evt) {
        var data    = evt.data;
        var handler = _pending.get(data.id);
        if (!handler) return;
        _pending.delete(data.id);
        if (data.type === 'error') handler.reject(new Error(data.error));
        else {
            // the id belongs to the message, not to the result: the info pane shows every key of a node's data
            const { id: _id, ...result } = data;
            handler.resolve(result);
        }
    });
    _worker = worker;
    _workerReadyResolve(worker);
}

/**
 * Fetch graph data from the worker.
 *
 * @param {object}      params  Graph parameters (same keys as the old Flask
 *                              query-string: container_allocations, show_regions, …).
 * @param {AbortSignal} [_signal]  Accepted but unused — the render-sequence guard
 *                                 in GraphView already discards stale results.
 * @returns {Promise<object>}
 */
export function fetchGraph(params, _signal) {
    return _call('graph', params);
}

/**
 * Fetch node info data from the worker.
 * @param {string} nodeId  UUID of the graph node.
 * @returns {Promise<object>}
 */
export function fetchGetData(nodeId) {
    return _call('getData', { nodeId: nodeId });
}

/**
 * Add, change, remove, list or export the notes.
 * @param {object} payload  see _handleNote (backend/visualizer.js)
 * @returns {Promise<object>}
 */
export function fetchNote(payload) {
    return _call('note', payload);
}

/**
 * Send an arbitrary message to the worker and await the response.
 * @param {string} type     Message type ('load', 'loadExample', 'loadSnapshots', …).
 * @param {object} [payload]
 * @returns {Promise<object>}
 */
export async function workerCall(type, payload) {
    return _call(type, payload || {});
}
