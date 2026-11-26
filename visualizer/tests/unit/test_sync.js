// test_sync.js — synchronization events: the nodes of the graph, which the data that the host waited for passes through, and the stars of the timeline.
import { describe, it, expect } from 'vitest';
import { builder, trace } from '../event_builders.js';
import { buildDisplayGraph } from '../../script/backend/pipeline.js';
import { evictEvents, isInternalData } from '../../script/initialization.js';
import { buildTimeline, tooltip } from '../../script/timeline/model.js';
import { MARKERS } from '../../script/timeline/style.js';

const sync = (time, cause, ids, extra) => ({ type: 'synchronization', backend: 'OpenCL', device_index: 0, cause, ...(ids ? { object_ids: ids } : {}), time, ...extra });
const move = (time, id, label, direction) => ({ type: 'transfer', object_id: id, label, direction, backend: 'OpenCL', start: time, end: time + 1, time: time + 1 });

const graphOf = (list, options) => buildDisplayGraph(trace(list), { synchronizations: true, data_as_edges: true, ...options }).graph;
const edges = graph => [...graph._dependenceEdges].map(e => `${e.source.label} > ${e.target.label}`).sort();
const syncs = graph => graph.getAllNodes().filter(n => n.type === 'sync');

describe('the wait for the result of a call', () => {
    const b = builder();
    const list = () => [b.alloc(1, 'x'), b.call('sum', { ins: [1], outs: [2] }), sync(5, 'result', [2]), b.call('use', { scalars: [2], outs: [3] })];

    it('is between the call and what uses the result', () => {
        expect(edges(graphOf(list()))).toEqual(expect.arrayContaining(['sum > sync', 'sync > use']));
        expect(edges(graphOf(list()))).not.toContain('sum > use');
    });

    it('is not in the graph unless asked for', () => {
        const graph = graphOf(list(), { synchronizations: false });
        expect(syncs(graph)).toHaveLength(0);
        expect(edges(graph)).toContain('sum > use');
    });

    it('says why and on which device the host waited', () => {
        const [node] = syncs(graphOf(list()));
        expect(node.infoData()).toMatchObject({ Cause: 'Result of a call', Device: 'OpenCL 0' });
    });
});

describe('the wait for a copy', () => {
    it('follows the transfer of a download, and precedes what reads the data on the host', () => {
        const b = builder();
        const list = [b.alloc(1, 'v'), b.call('work', { outs: [1], backend: 'OpenCL' }), move(5, 1, 'v', 'device-to-host'), sync(7, 'download', [1]), b.external('read', { ins: [1] })];
        expect(edges(graphOf(list, { container_transfers: true }))).toEqual(expect.arrayContaining(['work > v', 'v > sync', 'sync > read']));
        expect(edges(graphOf(list))).toEqual(expect.arrayContaining(['work > sync', 'sync > read']));
    });

    it('precedes the transfer of an upload, after the host that wrote the data', () => {
        const b = builder();
        const list = [b.alloc(1, 'v'), { ...b.external('write'), outputs: [1] }, sync(5, 'upload', [1]), move(5, 1, 'v', 'host-to-device'), b.call('work', { ins: [1], outs: [2], backend: 'OpenCL' })];
        expect(edges(graphOf(list, { container_transfers: true }))).toEqual(expect.arrayContaining(['write > sync', 'sync > v', 'v > work']));
        expect(edges(graphOf(list))).toEqual(expect.arrayContaining(['write > sync', 'sync > work']));
    });

    it('has no edges without data', () => {
        const b = builder();
        const graph = graphOf([b.alloc(1, 'v'), b.call('work', { outs: [1] }), sync(5, 'finish'), b.call('more', { ins: [1], outs: [2] })]);
        const [node] = syncs(graph);
        expect(node.getIncomingEdges()).toHaveLength(0);
        expect(node.getOutgoingEdges()).toHaveLength(0);
        expect(edges(graph)).toContain('work > more');
    });
});

describe('a wait within a skeleton', () => {
    const b = builder();
    const list = [b.alloc(1, 'v'), sync(2, 'finish', null, { internal: true }), b.call('work', { outs: [1] })];

    it('is internal data', () => {
        expect(syncs(graphOf(evictEvents(list, isInternalData), { internal_data: false }))).toHaveLength(0);
        expect(syncs(graphOf(list, { internal_data: false }))).toHaveLength(0);
        expect(syncs(graphOf(list, { internal_data: true }))).toHaveLength(1);
    });
});

describe('the timeline', () => {
    const b = builder();
    const list = [b.alloc(1, 'v'), b.call('sum', { ins: [1], outs: [2] }), sync(5, 'result', [2]), b.call('sum', { ins: [1], outs: [3] }), sync(9, 'result', [3])];
    const work = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'OpenCL', start: 0, end: 10, intervals: [[0, 10]] } };

    it('has a gray star in the event row for each', () => {
        const model = buildTimeline([work, ...syncs(graphOf(list)).map(n => ({ data: n.toTimeline() }))]);
        const stars = model.items.filter(it => it.style === 'sync');
        expect(stars.map(it => it.t0)).toEqual([5, 9]);
        expect(model.rows[stars[0].row].kind).toBe('events');
        expect(MARKERS.sync).toMatchObject({ shape: 'star' });
        expect(tooltip(stars[0], model)).toContain('OpenCL 0: Result of a call');
    });

    it('keeps the time of each iteration when the iterations are merged', () => {
        const [node, ...rest] = syncs(graphOf(list, { collapse_iteration: true }));
        expect(rest).toHaveLength(0);
        expect(node.toTimeline().timestamps).toEqual([5, 9]);
    });
});

describe('a transfer with the time of its copy', () => {
    const b = builder();
    const copy = (time, extra) => ({ ...move(time, 1, 'v', 'device-to-host'), end: time + 100, copy_start: time + 90, copy_end: time + 94, ...extra });
    const list = [b.alloc(1, 'v'), copy(0), copy(200, { copy_start: undefined, copy_end: undefined })];
    const transfers = options => graphOf(list, { container_transfers: true, ...options }).getAllNodes().filter(n => n.type === 'transfer');

    it('lasts as long as the copy, and says what the call of the host took', () => {
        const [timed, untimed] = transfers({ transfer_copy_times: true });
        expect(timed.toTimeline()).toMatchObject({ start: 90, end: 94, duration: 4, intervals: [[90, 94]] });
        expect(timed.toTimeline().copies).toBeUndefined();
        expect(timed.infoData()).toMatchObject({ 'Host call': 100 });
        expect(untimed.toTimeline()).toMatchObject({ start: 200, end: 300 });
        expect(untimed.infoData()['Host call']).toBeUndefined();
    });

    it('is the call of the host without the setting', () => {
        expect(transfers({})[0].toTimeline()).toMatchObject({ start: 0, end: 100, copies: [[90, 94]] });
    });

    it('keeps the times of each iteration when merged', () => {
        const merged = graphOf([b.alloc(1, 'v'), copy(0), copy(200)], { container_transfers: true, transfer_copy_times: true, collapse_iteration: true }).getAllNodes().find(n => n.type === 'transfer');
        expect(merged.toTimeline()).toMatchObject({ durations: [4, 4], intervals: [[90, 94], [290, 294]] });
        expect(merged.hostDurations).toEqual([100, 100]);
    });
});
