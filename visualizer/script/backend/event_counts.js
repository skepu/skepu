// event_counts.js — how many events of each kind a trace has. Pure.
'use strict';
import { streamIds } from './trace.js';
import { isInitialization, isInternalData } from '../initialization.js';

/**
 * Events of a trace by `type`, and these derived kinds: `prng` (forwards and the allocations and deallocations of streams, not counted under their type),
 * `updates` (what the Updates item shows: every output of a call, scalar results too, and each copy), `initialization` and `internal` (what the Trace menu
 * can leave out, as initialization.js selects them; an internal event also counts under its type). Counts are of events: the graph has fewer nodes where it aggregates.
 */
export function eventCounts(events) {
    const counts = { updates: 0 }, streams = streamIds(events);
    for (const e of events) {
        // the PRNG nodes: the forwards and the allocations of the streams, which are not counted as allocations
        const kind = e.type === 'prng_forward' || ((e.type === 'allocation' || e.type === 'deallocation') && streams.has(e.object_id)) ? 'prng' : e.type;
        counts[kind] = (counts[kind] ?? 0) + 1;
        if (isInitialization(e)) counts.initialization = (counts.initialization ?? 0) + 1;
        if (isInternalData(e)) counts.internal = (counts.internal ?? 0) + 1;
        if (e.type === 'copy') counts.updates++;
        else if (e.type === 'external' || e.type === 'skeleton_call') counts.updates += e.outputs?.length ?? 0;
    }
    return counts;
}
