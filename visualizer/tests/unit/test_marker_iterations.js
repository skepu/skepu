// test_marker_iterations.js — a node that stands for several iterations (Aggregate) has a marker on the timeline for each of them: allocations, deallocations and snapshots.
import { describe, it, expect, beforeAll } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildTimeline, tooltip } from '../../script/timeline/model.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../..');

describe('the markers of aggregated nodes in the timeline', () => {
    const marker = (extra = {}) => ({ data: { id: 'm', type: 'snapshot', label: 'S', nesting_level: 0, ...extra } });
    const call = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'CPU', start: 0, end: 100, intervals: [[0, 100]], elements: [1] } };

    it('has one for each iteration, at its time', () => {
        const m = buildTimeline([call, marker({ timestamp: 10, timestamps: [10, 40, 70], iteration_count: 3 })]);
        const items = m.items.filter(i => i.shape === 'marker');
        expect(items.map(i => [i.iter, i.t0])).toEqual([[0, 10], [1, 40], [2, 70]]);
        expect(tooltip(items[1], m)).toContain('[2/3]');
        expect(tooltip(items[1], m)).toContain('@+40');
    });

    it('has one for a node of one iteration, also without the list of the times', () => {
        const m = buildTimeline([call, marker({ timestamp: 10 })]);
        expect(m.items.filter(i => i.shape === 'marker').map(i => i.t0)).toEqual([10]);
        expect(tooltip(m.items.find(i => i.shape === 'marker'), m)).not.toContain('[');
    });

    it('stretches the time of the trace to its last iteration', () => {
        expect(buildTimeline([call, marker({ timestamp: 10, timestamps: [10, 500] })]).range.maxT).toBe(500);
    });
});

describe('the snapshots in the timeline', () => {
    const call = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'CPU', start: 0, end: 100, intervals: [[0, 100]], elements: [1] } };
    const snap = (extra = {}) => ({ data: { id: 's', type: 'snapshot', label: 'A', nesting_level: 0, ...extra } });

    it('are bars in a row of their own, for each iteration, when they have a start and an end', () => {
        const m = buildTimeline([call, snap({ timestamp: 10, start: 10, end: 20, intervals: [[10, 20], [50, 70]], iteration_count: 2 })]);
        expect(m.rows.map(r => r.kind)).toContain('snapshots');
        const bars = m.items.filter(i => i.style === 'snapshot');
        expect(bars.map(i => [i.shape, i.iter, i.t0, i.t1])).toEqual([['bar', 0, 10, 20], ['bar', 1, 50, 70]]);
        expect(m.items.some(i => i.shape === 'marker')).toBe(false);
        expect(tooltip(bars[1], m)).toContain('[2/2]');
        expect(tooltip(bars[1], m)).toContain('snapshot');
    });

    it('have the colour that colorOf gives, or the colour of their kind', () => {
        const node = snap({ timestamp: 10, start: 10, end: 20 });
        const color = bars => bars.items.filter(i => i.style === 'snapshot').map(i => i.fill);
        expect(color(buildTimeline([call, node], { colorOf: d => d.type === 'snapshot' ? 'rgb(1,2,3)' : null }))).toEqual(['rgb(1,2,3)']);
        expect(color(buildTimeline([call, node], { colorOf: () => null }))).toEqual(['#ffd43b']);
    });

    it('are markers, in the row of the events, when they have no start and end', () => {
        const m = buildTimeline([call, snap({ timestamp: 10 })]);
        expect(m.rows.map(r => r.kind)).not.toContain('snapshots');
        expect(m.items.filter(i => i.shape === 'marker').map(i => i.style)).toEqual(['snapshot']);
    });

    it('make a timeline of their own', () => {
        expect(buildTimeline([snap({ timestamp: 10, start: 10, end: 20 })]).range.minT).toBe(10);
    });
});

describe('the nodes of the backend', () => {
    const replies = {};
    let seq = 0;
    const call = async (type, payload = {}) => {
        const id = String(++seq);
        await globalThis.self.onmessage({ data: { id, type, ...payload } });
        return replies[id];
    };
    beforeAll(async () => {
        globalThis.self = { postMessage: m => { replies[m.id] = m; }, location: { href: 'file://' + join(ROOT, 'script/backend/visualizer.js') }, addEventListener() {} };
        await import(join(ROOT, 'script/backend/visualizer.js'));
        const text = readFileSync(join(ROOT, 'examples/cellular_automaton/trace_cellular_automaton_openmp.json'), 'utf-8');
        await call('load', { traceJson: text, traceFilename: 'trace.json', cppFiles: {}, snapshotFiles: {} });
    });

    it('have the time of each iteration of a snapshot, and of an allocation', async () => {
        const options = { show_regions: true, container_snapshots: true, container_allocations: true, container_deallocations: true };
        const plain = await call('graph', options);
        const merged = await call('graph', { ...options, collapse_iteration: true });
        const count = (g, type) => g.timeline_nodes.filter(n => n.data.type === type).reduce((s, n) => s + (n.data.timestamps ?? [n.data.timestamp]).length, 0);
        for (const type of ['snapshot', 'allocation', 'deallocation']) {
            expect(count(plain, type)).toBeGreaterThan(0);
            expect(count(merged, type)).toBe(count(plain, type));
        }
        const aggregated = merged.timeline_nodes.filter(n => n.data.type === 'snapshot' && n.data.iteration_count > 1);
        expect(aggregated.length).toBeGreaterThan(0);
        for (const n of aggregated) {
            expect(n.data.timestamps.length).toBe(n.data.iteration_count);
            expect(n.data.intervals.length).toBe(n.data.iteration_count);
            expect(n.data.durations.length).toBe(n.data.iteration_count);
            expect(n.data.duration).toBe(n.data.durations[0]);
        }
    });
});

describe('the collectives in the timeline', () => {
    const call = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'CPU', start: 0, end: 100, intervals: [[0, 100]], elements: [1] } };
    const comm = { data: { id: 'k', type: 'communication', label: 'Allreduce', start: 10, end: 20, intervals: [[10, 20]], operation: 'allreduce' } };

    it('have the colour that colorOf gives, or the colour of the chart', () => {
        const fills = options => buildTimeline([call, comm], options).items.filter(i => i.style === 'comm').map(i => i.fill);
        expect(fills({ colorOf: d => d.type === 'communication' ? 'rgb(9,9,9)' : null })).toEqual(['rgb(9,9,9)']);
        expect(fills({})).toEqual([null]);
    });
});

