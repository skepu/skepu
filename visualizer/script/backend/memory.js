// memory.js — memory held over time on the host and devices, and coherency of containers with device copies.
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
 * Host profile: `points` [[time, bytes held, 1 (allocation) or -1, container bytes, label]]; `peak` { bytes, time }; `containers`
 * [{ id, label, type, region, bytes, t0, t1 }] (t1 null: never freed). Null without allocation events. `mocked`: some sizes are made up;
 * `sized`: some are known.
 */
export function memoryProfile(events) {
    return profileOf(events, 'allocation', 'deallocation', e => e.object_id);
}

/** The profile of the events of the types `allocated` and `freed`; `idOf` names what is allocated, `partOf` adds to what a container has. */
function profileOf(events, allocated, freed, idOf, partOf = () => ({})) {
    const live = new Map(), points = [], containers = [];
    let level = 0, peak = { bytes: 0, time: null }, any = false, mocked = false, sized = false;
    for (const e of events) {
        if ((e.type !== allocated && e.type !== freed) || !Number.isFinite(e.time)) continue;
        any = true;
        if (e.mocked) mocked = true;
        const bytes = (e.elements || 0) * (e.element_size || 0);
        let changed = bytes;   // what the level changed by: for a deallocation, what the container was given
        const id = idOf(e);
        if (e.type === allocated) {
            if (live.has(id)) level -= live.get(id).bytes;   // the same id again: it replaces
            live.set(id, { bytes, label: e.label, type: e.element_type ?? null, region: e.region ?? null, t0: e.time, part: partOf(e) });
            level += bytes;
            if (bytes > 0) sized = true;
        } else {
            const held = live.get(id);
            if (!held) continue;
            level -= held.bytes;
            changed = held.bytes;
            live.delete(id);
            containers.push({ id, label: held.label, type: held.type, region: held.region, bytes: held.bytes, t0: held.t0, t1: e.time, ...held.part });
        }
        points.push([e.time, level, e.type === allocated ? 1 : -1, changed, e.label]);
        if (level > peak.bytes) peak = { bytes: level, time: e.time };
    }
    if (!any) return null;
    for (const [id, held] of live) containers.push({ id, label: held.label, type: held.type, region: held.region, bytes: held.bytes, t0: held.t0, t1: null, ...held.part });
    return { points, peak, containers, mocked, sized };
}

/** The id of a device in the timeline: 'OpenCL:0'. */
const deviceKey = e => `${e.backend}:${e.device_index}`;

/**
 * [{ key, backend, index, name, capacity, memory }] by backend and index. `memory`: a profile of buffers (`id`: buffer number), each with
 * `states` [[time, coherency state]] from 'invalid' and, for a container's, `object`, the held range [`offset`, `offset` + `count`) and
 * `whole` element count. `name` and `capacity` (bytes) are from the header section `devices`, else null.
 */
export function deviceMemory(events, header = null) {
    const devices = new Map(), states = new Map(), sizes = new Map();
    for (const e of events) {
        if (e.type === 'allocation') sizes.set(e.object_id, e.elements ?? 0);
        if (e.type === 'device_allocation') {
            const key = deviceKey(e);
            if (!devices.has(key)) devices.set(key, []);
            devices.get(key).push(e);
            if (!states.has(e.buffer)) states.set(e.buffer, []);
        } else if (e.type === 'device_deallocation') devices.get(deviceKey(e))?.push(e);
        else if (e.type === 'device_state') states.get(e.buffer)?.push([e.time, e.state]);
    }
    return [...devices].map(([key, own]) => {
        const { backend, device_index: index } = own[0];
        const known = (header?.devices ?? []).find(d => d.backend === backend && d.index === index);
        const memory = profileOf(own, 'device_allocation', 'device_deallocation', e => e.buffer,
            e => e.object_id == null ? {} : { object: e.object_id, offset: e.offset ?? 0, count: e.elements ?? 0, whole: sizes.get(e.object_id) ?? null });
        for (const c of memory.containers) c.states = states.get(c.id) ?? [];
        return { key, backend, index, name: known?.name ?? null, capacity: known?.memory ?? null, memory };
    }).sort((a, b) => a.backend.localeCompare(b.backend) || a.index - b.index);
}

/** Whether a label is that of a temporary of SkePU, which is not a container of the program. */
export const isTemporary = label => /^\[?Internal\b/.test(label ?? '');

const HOST_BACKENDS = new Set(['CPU', 'OpenMP', 'Hybrid', 'Metal']);

/** The containers that the host writes in an event. A random access argument that a call writes is not known. */
function writtenByHost(e) {
    if (e.type === 'copy') return [e.object_id];
    if (e.type === 'external' || (e.type === 'skeleton_call' && HOST_BACKENDS.has(e.backend ?? 'CPU'))) return e.outputs ?? [];
    return [];
}

/**
 * Container copies on the host and in device buffers: { id, label, seen (allocated at some point), allocated, size, written (by the host since
 * a device had the data), buffers: Map of number to { key, state, offset, elements } }.
 */
class Copies {
    /** `events`: those that will be applied. */
    constructor(events) {
        this._containers = new Map();
        this._devices = events.some(e => e.type === 'device_allocation');   // without them the host's copy is the only one
    }

    get(id) {
        let c = this._containers.get(id);
        if (!c) this._containers.set(id, c = { id, label: null, seen: false, allocated: false, size: 0, written: false, buffers: new Map() });
        return c;
    }

    /** Applies an event; returns the containers whose copies it may have changed. */
    apply(e) {
        const written = writtenByHost(e);
        if (written.length) {   // the object id of a call is that of its instance
            const list = written.map(id => this.get(id));
            if (this._devices) for (const c of list) c.written = true;
            return list;
        }
        if (e.object_id == null || !/^(allocation|deallocation|transfer|device_allocation|device_deallocation|device_state)$/.test(e.type)) return [];
        const c = this.get(e.object_id);
        if (e.type === 'allocation') Object.assign(c, { label: e.label, seen: true, allocated: true, size: e.elements ?? 0, written: false });
        else if (e.type === 'deallocation') c.allocated = false;
        else if (e.type === 'transfer') { if (e.direction === 'host-to-device') c.written = false; }
        else {
            c.label = e.label;
            if (e.type === 'device_allocation') c.buffers.set(e.buffer, { key: deviceKey(e), state: 'invalid', offset: e.offset ?? 0, elements: e.elements ?? 0 });
            else if (e.type === 'device_deallocation') c.buffers.delete(e.buffer);
            else if (c.buffers.has(e.buffer)) {
                c.buffers.get(e.buffer).state = e.state;
                if (e.state === 'modified') c.written = false;
            }
        }
        return [c];
    }

    /** The state of the host's copy: 'invalid' while a device buffer is modified, 'modified' while only the host has what it wrote, else 'valid'. */
    host(c) {
        return [...c.buffers.values()].some(b => b.state === 'modified') ? 'invalid' : c.written ? 'modified' : 'valid';
    }
}

/** Whether the trace says what the copies are: not one with transfers but without device buffers. */
const knowsCopies = events => events.some(e => e.type === 'device_allocation') || !events.some(e => e.type === 'transfer');

/** The state of the host's copy of each container over time: { id: [[time, state]] }; null for a trace that does not say. */
export function hostStates(events) {
    if (!knowsCopies(events)) return null;
    const copies = new Copies(events), out = {};
    for (const e of events)
        for (const c of copies.apply(e)) {
            if (!c.allocated) continue;
            const list = (out[c.id] ??= []), state = copies.host(c);
            if (e.type === 'allocation' || list[list.length - 1]?.[1] !== state) list.push([e.time ?? e.end, state]);
        }
    return out;
}

const RANK = { invalid: 0, valid: 1, modified: 2 };

/** Adds the state from `t` on to the segments [{ t0, t1, state }] of a lane; null: the lane has nothing from then on. */
function enter(segments, t, state) {
    const last = segments[segments.length - 1];
    const open = last && last.t1 === null;
    if (open && last.state === state) return;
    if (open) {
        last.t1 = t;
        if (last.t1 === last.t0) segments.pop();
    }
    if (state === null) return;
    const before = segments[segments.length - 1];
    if (before && before.t1 === t && before.state === state) before.t1 = null;
    else segments.push({ t0: t, t1: null, state });
}

/**
 * Coherency over time of program containers with device buffers, by first buffer: [{ id, label, host: segments, devices:
 * [{ key, segments }] }], segments [{ t0, t1, state }] (t1 null: to the end). A device shows its strongest buffer state (modified, valid,
 * invalid); the host as Copies.host.
 */
export function coherency(events) {
    const copies = new Copies(events), lanes = new Map(), order = [];
    const lanesOf = c => {
        let l = lanes.get(c.id);
        if (!l) lanes.set(c.id, l = { host: [], devices: new Map() });
        return l;
    };
    for (const e of events) {
        const ofDevice = e.type.startsWith('device_');
        if (ofDevice && isTemporary(e.label)) continue;
        for (const c of copies.apply(e)) {
            const l = lanesOf(c), t = e.time ?? e.end;
            if (ofDevice) {
                if (!l.devices.has(deviceKey(e))) l.devices.set(deviceKey(e), []);
                if (!order.includes(c)) order.push(c);
            }
            if (c.seen) enter(l.host, t, c.allocated ? copies.host(c) : null);
            for (const [key, segments] of l.devices) {
                const on = [...c.buffers.values()].filter(b => b.key === key);
                enter(segments, t, on.length ? on.reduce((s, b) => RANK[b.state] > RANK[s] ? b.state : s, 'invalid') : null);
            }
        }
    }
    return order.map(c => ({ id: c.id, label: c.label, host: lanes.get(c.id).host,
                             devices: [...lanes.get(c.id).devices].map(([key, segments]) => ({ key, segments })).sort((a, b) => a.key.localeCompare(b.key)) }));
}

/** [first, past the last] ranges as disjoint ones in order. */
function merged(ranges) {
    const out = [];
    for (const [a, b] of [...ranges].sort((x, y) => x[0] - y[0])) {
        const last = out[out.length - 1];
        if (last && a <= last[1]) last[1] = Math.max(last[1], b);
        else if (b > a) out.push([a, b]);
    }
    return out;
}

const elementsText = ranges => 'elements ' + ranges.map(([a, b]) => `${a}\u2013${b - 1}`).join(', ');

const STATES = ['modified', 'valid', 'invalid'];

/** What a memory has of a container of `size` elements: its `buffers` [{ state, offset, elements }] of a device. */
function deviceCopy(buffers, size) {
    if (!buffers.length) return 'not allocated';
    const part = list => merged(list.map(b => [b.offset, b.offset + b.elements]));
    const states = STATES.map(state => [state, buffers.filter(b => b.state === state)]).filter(([, list]) => list.length);
    if (states.length > 1) return 'allocated, ' + states.map(([state, list]) => `${state} in ${elementsText(part(list))}`).join(', ') + ` of ${size}`;
    const held = part(buffers), whole = held.length === 1 && held[0][0] === 0 && held[0][1] >= size;
    return `allocated, ${states[0][0]}` + (whole ? '' : `, ${elementsText(held)} of ${size}`);
}

/**
 * Container copies after trace events: for each [event index, object id] of `at`, [[memory, text]] (host, then devices with buffers), or null
 * without an allocation event. Includes the state changes after a transfer. Null if the trace does not tell the copies.
 */
export function copyStates(events, at) {
    if (!knowsCopies(events)) return null;
    const devices = new Map();
    for (const e of events) if (e.type === 'device_allocation') devices.set(deviceKey(e), e);
    const names = [...devices.values()].sort((a, b) => a.backend.localeCompare(b.backend) || a.device_index - b.device_index)
        .map(e => [deviceKey(e), `${e.backend === 'OpenCL' ? 'CL' : e.backend} ${e.device_index}`]);

    const after = at.map(([index, id], n) => {
        let end = index;
        if (events[index]?.type === 'transfer') while (events[end + 1]?.type === 'device_state' && events[end + 1].object_id === id) end++;
        return { end, id, n };
    }).sort((a, b) => a.end - b.end);

    const copies = new Copies(events), out = at.map(() => null);
    let next = 0;
    for (let i = 0; i < events.length && next < after.length; i++) {
        copies.apply(events[i]);
        for (; next < after.length && after[next].end === i; next++) {
            const { id, n } = after[next], c = copies.get(id);
            if (!c.seen) continue;
            const buffers = [...c.buffers.values()];
            out[n] = [['Host', c.allocated ? `allocated, ${copies.host(c)}` : 'not allocated'],
                      ...names.map(([key, name]) => [name, deviceCopy(buffers.filter(b => b.key === key), c.size)])];
        }
    }
    return out;
}
