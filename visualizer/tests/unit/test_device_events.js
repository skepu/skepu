// test_device_events.js — the memory of the devices, the coherency of the containers on them and the forwarding of random streams: the data, the
// timeline's rows and plots, and the forward nodes of the graph.
import { describe, it, expect } from 'vitest';
import { builder, trace } from '../event_builders.js';
import { buildDisplayGraph } from '../../script/backend/pipeline.js';
import { evictEvents, isInternalData } from '../../script/initialization.js';
import { deviceMemory, memoryProfile, coherency, copyStates, hostStates } from '../../script/backend/memory.js';
import { memoryRows } from '../../script/InfoView.js';
import { memoryReadings, stateAt, spacesTree } from '../../script/timeline/memory.js';
import { buildTimeline, tooltip } from '../../script/timeline/model.js';
import { drawPlot, drawLabels, makeView } from '../../script/timeline/draw.js';
import { palette } from '../../script/timeline/style.js';
import { timelineShown } from '../../script/build_state.js';

const device = { backend: 'OpenCL', device_index: 0 };
const host = (time, id, label, type = 'allocation') => ({ type, object_id: id, label, time, elements: 100, element_size: 4, element_type: 'float' });
const buffer = (time, n, id, label, { type = 'device_allocation', offset = 0, elements = 100 } = {}) =>
    ({ type, buffer: n, object_id: id, label, time, ...device, offset, elements, element_size: 4, element_type: 'float' });
const state = (time, n, id, label, s) => ({ type: 'device_state', buffer: n, object_id: id, label, time, ...device, state: s });

// v is copied to the device, written there in two halves, read back, and released
const events = [
    host(0, 1, 'v'),
    buffer(10, 1, 1, 'v', { elements: 50 }), state(12, 1, 1, 'v', 'valid'),
    buffer(14, 2, 1, 'v', { offset: 50, elements: 50 }),
    state(20, 1, 1, 'v', 'modified'), state(30, 2, 1, 'v', 'modified'),
    state(40, 1, 1, 'v', 'valid'), state(50, 2, 1, 'v', 'valid'),
    buffer(60, 1, 1, 'v', { type: 'device_deallocation', elements: 50 }), buffer(60, 2, 1, 'v', { type: 'device_deallocation', offset: 50, elements: 50 }),
    // temporaries: a buffer without a container, and the substreams of a stream
    { ...buffer(61, 3, undefined, 'Internal (device buffer)'), object_id: undefined }, buffer(62, 4, 9, '[Internal PRNG]'),
    host(70, 1, 'v', 'deallocation'),
];
const header = { devices: [{ backend: 'OpenCL', index: 0, name: 'GPU', memory: 1000 }] };

describe('the memory of the devices', () => {
    const [gpu] = deviceMemory(events, header);

    it('has a profile of the buffers of each device, with what the header says of it', () => {
        expect(gpu).toMatchObject({ key: 'OpenCL:0', name: 'GPU', capacity: 1000 });
        expect(gpu.memory.peak.bytes).toBe(800);
        expect(gpu.memory.containers.find(c => c.id === 1)).toMatchObject({ label: 'v', bytes: 200, t0: 10, t1: 60 });
        expect(deviceMemory(events)[0]).toMatchObject({ name: null, capacity: null });
        expect(deviceMemory([host(0, 1, 'v')])).toEqual([]);
    });

    it('reads the state of each buffer and the share of the capacity at a time', () => {
        const first = gpu.memory.containers.find(c => c.id === 1);
        expect([11, 12, 25, 45].map(t => stateAt(first, t))).toEqual(['invalid', 'valid', 'modified', 'valid']);
        const plots = [{ key: 'host', name: 'Host', capacity: null, memory: memoryProfile(events) }, { ...gpu, name: 'CL 0' }];
        expect(memoryReadings(plots, gpu.key, 25, 0, us => us + ' us').split('\n'))
            .toEqual(['+25 us', 'Host: 400 B held', 'CL 0: 400 B held of 1000 B (40%)', '  200 B  v (float), modified', '  200 B  v (float), invalid']);
    });
});

describe('the coherency of the containers', () => {
    const [v, ...others] = coherency(events);
    const spans = segments => segments.map(s => [s.t0, s.t1, s.state]);

    it('is of the containers of the program', () => {
        expect(v.label).toBe('v');
        expect(others).toEqual([]);
    });

    it('has the host invalid while a buffer is modified', () => {
        expect(spans(v.host)).toEqual([[0, 20, 'valid'], [20, 50, 'invalid'], [50, 70, 'valid']]);
    });

    it('has for a device the state of the buffer that says most', () => {
        expect(spans(v.devices[0].segments)).toEqual([[10, 12, 'invalid'], [12, 20, 'valid'], [20, 40, 'modified'], [40, 50, 'modified'], [50, 60, 'valid']]
            .reduce((out, [a, b, s]) => { const last = out[out.length - 1]; if (last && last[2] === s) last[1] = b; else out.push([a, b, s]); return out; }, []));
    });
});

describe('the host copy that the host has written', () => {
    const external = (time, outputs) => ({ type: 'external', label: '[external]', outputs, end: time });
    const call = (time, backend, outputs) => ({ type: 'skeleton_call', object_id: 50, label: 'work', backend, outputs, end: time });
    const upload = time => ({ type: 'transfer', object_id: 1, label: 'v', direction: 'host-to-device', time });
    const written = [host(0, 1, 'v'), external(5, [1]), buffer(8, 1, 1, 'v'), upload(10), state(11, 1, 1, 'v', 'valid'),
        call(20, 'OpenMP', [1]), state(30, 1, 1, 'v', 'modified'), call(31, 'OpenCL', [1]), state(40, 1, 1, 'v', 'valid'),
        { type: 'copy', object_id: 1, source: 2, label: 'v', end: 50 }];

    it('is modified until a device gets the data or writes its own', () => {
        expect(hostStates(written)[1]).toEqual([[0, 'valid'], [5, 'modified'], [10, 'valid'], [20, 'modified'], [30, 'invalid'], [40, 'valid'], [50, 'modified']]);
        expect(copyStates(written, [[1, 1], [3, 1]]).map(s => s[0][1])).toEqual(['allocated, modified', 'allocated, valid']);
        expect(coherency(written)[0].host.map(s => s.state)).toEqual(['valid', 'modified', 'valid', 'modified', 'invalid', 'valid', 'modified']);
    });

    it('is valid in a trace without device buffers, and unknown where there are transfers but no buffers', () => {
        expect(hostStates([host(0, 1, 'v'), external(5, [1])])[1]).toEqual([[0, 'valid']]);
        expect(hostStates([host(0, 1, 'v'), upload(5)])).toBeNull();
    });
});

describe('the memories at a time, as the tree of one treemap', () => {
    const list = [host(0, 1, 'v'), { ...host(1, 2, 'w'), elements: 400 }, host(2, 3, '[Internal PRNG]'),
        buffer(3, 1, 2, 'w', { elements: 400 }), buffer(4, 2, 1, 'v', { offset: 50, elements: 50 }), buffer(5, 3, 1, 'v', { elements: 50 }),
        state(6, 3, 1, 'v', 'modified')];
    const states = hostStates(list), memory = memoryProfile(list);
    for (const c of memory.containers) c.states = states[c.id];
    const spaces = [{ key: 'host', name: 'Host', memory }, ...deviceMemory(list).map(d => ({ ...d, name: 'CL 0' }))];
    const [onHost, onDevice] = spacesTree(spaces, 10, 0).root.children;

    it('has the containers in the same order in every memory, that of their allocation, and the temporaries last', () => {
        expect([onHost.label, onDevice.label]).toEqual(['Host', 'CL 0']);
        expect(onHost.children.map(i => i.label)).toEqual(['v', 'w', '[Internal PRNG]']);
        expect(onDevice.children.map(i => [i.label, i.data.offset])).toEqual([['v', 0], ['v', 50], ['w', 0]]);
    });

    it('has the state of each copy, the elements of a part, and the container that it is of', () => {
        expect(onHost.children.map(i => [i.data.state, i.data.temporary])).toEqual([['invalid', false], ['valid', false], ['valid', true]]);
        expect(onDevice.children.map(i => [i.data.object, i.data.state, i.data.range])).toEqual([[1, 'modified', [0, 50]], [1, 'invalid', [50, 100]], [2, 'invalid', null]]);
        expect(spacesTree(spaces, -1, 0)).toBeNull();
    });
});

describe('the copies of a container after an event', () => {
    const index = time => events.findIndex(e => e.time === time);
    const after = (...times) => copyStates(events, times.map(t => [index(t), 1]));

    it('are the host and each device, allocated or not', () => {
        expect(after(0, 70)).toEqual([[['Host', 'allocated, valid'], ['CL 0', 'not allocated']], [['Host', 'not allocated'], ['CL 0', 'not allocated']]]);
    });

    it('say what part a device holds, and when the host is invalid', () => {
        expect(after(12, 20)).toEqual([[['Host', 'allocated, valid'], ['CL 0', 'allocated, valid, elements 0\u201349 of 100']],
            [['Host', 'allocated, invalid'], ['CL 0', 'allocated, modified in elements 0\u201349, invalid in elements 50\u201399 of 100']]]);
        expect(after(30)[0]).toEqual([['Host', 'allocated, invalid'], ['CL 0', 'allocated, modified']]);
    });

    it('of a transfer include the change of state that follows it', () => {
        const list = [host(0, 1, 'v'), buffer(1, 1, 1, 'v'), { type: 'transfer', object_id: 1, label: 'v', time: 2 }, state(3, 1, 1, 'v', 'valid')];
        expect(copyStates(list, [[2, 1]])[0][1]).toEqual(['CL 0', 'allocated, valid']);
    });

    it('are unknown without an allocation, and for a trace whose transfers have no buffers', () => {
        expect(copyStates(events, [[0, 99]])).toEqual([null]);
        expect(copyStates([host(0, 1, 'v'), { type: 'transfer', object_id: 1, time: 1 }], [[0, 1]])).toBeNull();
    });

    it('are rows of the info panel, for an iteration or for all', () => {
        const states = after(0, 30);
        expect(memoryRows([states[0]])).toContain('after this event');
        expect(memoryRows(states, 1)).toContain('after iteration 2');
        const all = memoryRows(states);
        expect(all).toContain('after each of 2 iterations');
        expect(all.match(/differs between iterations/g)).toHaveLength(2);
    });
});

describe('the timeline of a trace with devices', () => {
    const call = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'OpenCL', start: 0, end: 70, intervals: [[0, 70]], total_order: 100 } };
    const forward = { data: { id: 'f', type: 'forward', label: 'forward: noise', start: 1, end: 2, intervals: [[1, 2]], substreams: 4, steps: 100, total_order: 50 } };
    const options = { view: 'both', memory: null, devices: deviceMemory(events, header), coherency: { containers: coherency(events), names: { 'OpenCL:0': 'OpenCL 0' } } };
    const model = buildTimeline([call, forward], options);

    it('has the forwardings in the CPU row, which is made for them', () => {
        expect(model.rows.filter(r => r.label === 'CPU')).toHaveLength(1);
        const forwarding = model.items.find(it => it.style === 'forward');
        expect(model.rows[forwarding.row]).toMatchObject({ kind: 'backend', label: 'CPU' });
        expect(tooltip(forwarding, model)).toContain('4 substreams, 100 numbers');
        const host = { data: { id: 'h', type: 'external', label: 'external', start: 3, end: 4, intervals: [[3, 4]], total_order: 200 } };
        const shared = buildTimeline([call, forward, host], options);
        expect(new Set(shared.items.filter(it => ['f', 'h'].includes(it.id)).map(it => it.row)).size).toBe(1);
        expect(shared.rows.filter(r => r.label === 'CPU')).toHaveLength(1);
    });

    it('has one memory plot with a series for the host and each device', () => {
        expect(model.plots.map(p => [p.key, p.name])).toEqual([['host', 'Host'], ['OpenCL:0', 'CL 0']]);
        expect(model.rows.filter(r => r.kind === 'memory')).toHaveLength(1);
        expect(new Set(model.plots.map(p => p.axis)).size).toBe(1);
        const both = buildTimeline([call], { ...options, memory: memoryProfile(events) });
        const view = makeView(both, 800), pal = palette(false);
        const svg = drawPlot(both, view, { x0: 0, x1: 800 }, pal, null);
        expect([...svg.matchAll(/data-series="([^"]*)"/g)].map(m => m[1])).toEqual(['host', 'OpenCL:0']);
        expect(svg).toContain(`stroke="${pal.memorySeries[1]}"`);
        expect(svg).toContain('CL 0 allocated v');
        expect(svg).not.toContain('url(#tl-mem');
        expect([...drawLabels(both, pal).matchAll(/data-series-pick="([^"]*)"/g)].map(m => m[1])).toEqual(['host', 'OpenCL:0']);
    });

    it('dashes a series with the levels of an earlier one', () => {
        const twins = [...events, ...events.filter(e => e.type.startsWith('device_')).map(e => ({ ...e, device_index: 1, buffer: e.buffer + 10 }))].sort((a, b) => a.time - b.time);
        const two = buildTimeline([call], { view: 'memory', devices: deviceMemory(twins) });
        const svg = drawPlot(two, makeView(two, 800), { x0: 0, x1: 800 }, palette(false), null);
        expect(svg.match(/data-series="[^"]*" stroke-dasharray/g)).toHaveLength(1);
    });

    it('has a row for each memory that a container was in, in a group that folds', () => {
        expect(model.rows.filter(r => r.kind === 'strip').map(r => r.label)).toEqual(['v', '']);
        expect(tooltip(model.items.find(it => it.style === 'coherency'), model)).toContain('host: valid');
        const folded = buildTimeline([call], { ...options, coherency: { ...options.coherency, open: false } });
        expect(folded.items.some(it => it.style === 'coherency')).toBe(false);
        expect(folded.rows.find(r => r.kind === 'coherency').toggle).toBe('closed');
    });

    it('is built up by the playback with the states that have begun', () => {
        const reached = { iteration: id => id === 'f', stepped: () => false };
        const shown = timelineShown(model.items, reached);
        const states = model.items.filter(it => it.style === 'coherency');
        expect(states.filter(it => shown.has(it.idx)).map(it => it.t0)).toEqual(states.filter(it => it.t0 < 2).map(it => it.t0));
    });
});

describe('the temporaries of SkePU', () => {
    const b = builder();
    const move = (time, id, label) => ({ type: 'transfer', object_id: id, label, direction: 'host-to-device', backend: 'OpenCL', start: time, end: time + 1, time: time + 1 });
    const list = trace([b.alloc(1, 'internal_weights'), b.alloc(2, '[Internal PRNG]'), move(5, 9, 'Internal (overlap-wrap)'), move(7, 1, 'internal_weights')]);
    const nodes = (events, options) => buildDisplayGraph(events, { container_allocations: true, container_transfers: true, ...options }).graph.getAllNodes()
        .filter(n => n.type === 'allocation' || n.type === 'transfer').map(n => n.label);

    it('are known by their labels: not a container that only has the word in its name', () => {
        expect(list.filter(isInternalData).map(e => e.label)).toEqual(['[Internal PRNG]', 'Internal (overlap-wrap)']);
        expect(isInternalData({ type: 'kernel_compile', label: 'Internal (transpose)' })).toBe(false);
        expect(deviceMemory(evictEvents(events, isInternalData))[0].memory.containers.map(c => c.label)).toEqual(['v', 'v']);
    });

    it('have nodes only when they are included', () => {
        expect(nodes(list)).toEqual(['internal_weights', 'internal_weights']);
        expect(nodes(list, { internal_data: true })).toEqual(['internal_weights', '[Internal PRNG]', 'Internal (overlap-wrap)', 'internal_weights']);
        expect(nodes(evictEvents(list, isInternalData), { internal_data: true })).toEqual(['internal_weights', 'internal_weights']);
    });
});

describe('a transfer that the device timed', () => {
    const move = (time, extra) => ({ type: 'transfer', object_id: 1, label: 'v', direction: 'device-to-host', backend: 'OpenCL', start: time, end: time + 10, time: time + 10, ...extra });
    const list = trace([builder().alloc(1, 'v'), move(10, { copy_start: 16, copy_end: 18 }), move(30)]);
    const { graph } = buildDisplayGraph(list, { container_transfers: true });
    const nodes = graph.getAllNodes().filter(n => n.type === 'transfer');
    // a timeline has a call, a marker or a region
    const work = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'OpenCL', start: 0, end: 50, intervals: [[0, 50]] } };
    const model = buildTimeline([work, ...nodes.map(n => ({ data: n.toTimeline() }))]);
    const [timed, untimed] = model.items.filter(it => it.style === 'transfer');

    it('is a light bar over the host call with the copy solid in it', () => {
        expect(timed.spans).toEqual([{ t0: 10, t1: 20, light: true }, { t0: 16, t1: 18, light: false }]);
        expect(untimed.spans).toEqual([{ t0: 30, t1: 40, light: false }]);
        expect(tooltip(timed, model)).toContain('copy 2.0');
        expect(tooltip(untimed, model)).not.toContain('copy');
    });

    it('has the time of its copy in the info panel', () => {
        expect(nodes.map(n => n.infoData()['Copy time'])).toEqual([2, undefined]);
    });

    it('keeps the copy of each iteration when the iterations are merged', () => {
        const merged = buildDisplayGraph(trace([builder().alloc(1, 'v'), move(10, { copy_start: 16, copy_end: 18 }), move(30, { copy_start: 31, copy_end: 32 })]),
            { container_transfers: true, collapse_iteration: true }).graph.getAllNodes().find(n => n.type === 'transfer');
        expect(merged.toTimeline().copies).toEqual([[16, 18], [31, 32]]);
    });
});

describe('the elements of a transfer', () => {
    const move = (time, elements) => ({ type: 'transfer', object_id: 1, label: 'v', direction: 'device-to-host', backend: 'OpenCL', elements, start: time, end: time + 10, time: time + 10 });
    const rows = (counts, options = {}) => buildDisplayGraph(trace([builder().alloc(1, 'v'), ...counts.map((n, i) => move(10 + 20 * i, n))]), { container_transfers: true, ...options })
        .graph.getAllNodes().filter(n => n.type === 'transfer').map(n => { const info = n.infoData(); return [info['Elements'], info['Total elements']]; });

    it('are in the info panel', () => {
        expect(rows([100, 1])).toEqual([[100, undefined], [1, undefined]]);
        expect(rows([undefined])).toEqual([[undefined, undefined]]);
    });

    it('add up over merged iterations', () => {
        expect(rows([100, 100, 100], { collapse_iteration: true })).toEqual([[100, 300]]);
        expect(rows([100, 1], { collapse_iteration: true })).toEqual([['1–100', 101]]);
    });
});

describe('the forwarding of a random stream', () => {
    const b = builder();
    const advance = () => ({ type: 'prng_forward', object_id: 1, label: 'noise', instance: 7, substreams: 4, steps: 100, start: 1, end: 2, time: 2 });
    const list = trace([b.alloc(1, 'noise'), b.alloc(2, 'x'), b.alloc(3, 'y'),
        advance(), b.call('draw', { outs: [2], prng: 1 }), advance(), b.call('again', { outs: [3], prng: 1 })]);
    const edges = options => [...buildDisplayGraph(list, { container_allocations: true, ...options }).graph._dependenceEdges]
        .filter(e => e.toCytoscape().type === 'prng-dep').map(e => e.source.label + ' > ' + e.target.label);

    it('is not in the graph unless asked for: a call depends on the one before it', () => {
        expect(edges({})).toEqual(['noise > draw', 'draw > again']);
    });

    it('is a node between the stream and its call; the calls depend on each other only through the forwarding', () => {
        expect(edges({ prng_forwards: true })).toEqual(['noise > forward: noise', 'forward: noise > draw', 'forward: noise > forward: noise', 'forward: noise > again']);
    });
});
