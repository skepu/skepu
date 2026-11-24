// memory.js — the host memory held over time, from the allocation and deallocation events of the containers; what the timeline plots.
'use strict';

// TEMPORARY(mock-allocation-sizes): makes up sizes for traces made before the tracer wrote `elements`, `element_size` and `element_type` on allocation events. Elements: from the
// transfers and copies that name the container, else the extents of the calls that use it; 4 bytes each; 0 if no event names it. The events get `mocked: true`. Remove when the
// shipped traces are made again (grep TEMPORARY(mock-allocation-sizes)).
export function mockAllocationSizes(events) {
    const known = new Map();
    for (const e of events)
        if ((e.type === 'transfer' || e.type === 'copy') && Number.isFinite(e.elements) && e.object_id != null && !known.has(e.object_id)) known.set(e.object_id, e.elements);
    for (const e of events) {
        if (e.type !== 'skeleton_call' || !Array.isArray(e.elements)) continue;
        const size = e.elements.reduce((p, n) => p * n, 1);
        for (const id of [...(e.outputs ?? []), ...(e.elwise_inputs ?? [])]) if (!known.has(id)) known.set(id, size);
    }
    for (const e of events) {
        if ((e.type !== 'allocation' && e.type !== 'deallocation') || e.elements !== undefined) continue;
        e.elements = known.get(e.object_id) ?? 0;
        e.element_size = 4;
        e.element_type = 'float';
        e.mocked = true;
    }
}

/**
 * The profile: `points` [[time, bytes held after it, 1 (allocation) or -1 (deallocation), bytes of the container, its label]] in event order; `peak` { bytes, time };
 * `containers` [{ id, label, type, region, bytes, t0, t1 }] (t1 null: never freed). Null without allocation events. `mocked`: some sizes are made up; `sized`: some container has one.
 */
export function memoryProfile(events) {
    const live = new Map(), points = [], containers = [];
    let level = 0, peak = { bytes: 0, time: null }, any = false, mocked = false, sized = false;
    for (const e of events) {
        if ((e.type !== 'allocation' && e.type !== 'deallocation') || !Number.isFinite(e.time)) continue;
        any = true;
        if (e.mocked) mocked = true;
        const bytes = (e.elements || 0) * (e.element_size || 0);
        let changed = bytes;   // what the level changed by: for a deallocation, what the container was given
        if (e.type === 'allocation') {
            if (live.has(e.object_id)) level -= live.get(e.object_id).bytes;   // the same id again: it replaces
            live.set(e.object_id, { bytes, label: e.label, type: e.element_type ?? null, region: e.region ?? null, t0: e.time });
            level += bytes;
            if (bytes > 0) sized = true;
        } else {
            const held = live.get(e.object_id);
            if (!held) continue;
            level -= held.bytes;
            changed = held.bytes;
            live.delete(e.object_id);
            containers.push({ id: e.object_id, label: held.label, type: held.type, region: held.region, bytes: held.bytes, t0: held.t0, t1: e.time });
        }
        points.push([e.time, level, e.type === 'allocation' ? 1 : -1, changed, e.label]);
        if (level > peak.bytes) peak = { bytes: level, time: e.time };
    }
    if (!any) return null;
    for (const [id, held] of live) containers.push({ id, label: held.label, type: held.type, region: held.region, bytes: held.bytes, t0: held.t0, t1: null });
    return { points, peak, containers, mocked, sized };
}
