// test_timeline_memory.js — the memory plot of the timeline: the readings, the axis, the series over the time of the trace, and the model of the view.
import { describe, it, expect } from 'vitest';
import { formatBytes, memoryAt, memorySeries, memoryMax, memoryAxis, liveAt, memoryReading, snapshotTree } from '../../script/timeline/memory.js';
import { buildTimeline, stackRows, fitRowHeight } from '../../script/timeline/model.js';
import { drawPlot, drawLabels, makeView } from '../../script/timeline/draw.js';
import { palette } from '../../script/timeline/style.js';

const memory = {
    points: [[10, 400, 1, 400, 'a'], [20, 600, 1, 200, 'b'], [30, 200, -1, 400, 'a'], [40, 0, -1, 200, 'b']], peak: { bytes: 600, time: 20 }, mocked: false, sized: true,
    containers: [{ id: 1, label: 'a', type: 'float', bytes: 400, t0: 10, t1: 30 }, { id: 2, label: 'b', type: 'float', bytes: 200, t0: 20, t1: null }],
};
const call = { data: { id: 'c', type: 'skeleton_call', label: 'work', backend: 'CPU', start: 15, end: 35, intervals: [[15, 35]], elements: [1] } };

describe('the readings of the memory', () => {
    it('formats bytes in powers of 1024, without trailing zeros', () => {
        expect([0, 512, 1024, 1536, 10 * 1024 * 1024, 123 * 1024 * 1024, 3 * 1024 ** 3].map(formatBytes)).toEqual(['0 B', '512 B', '1 KiB', '1.5 KiB', '10 MiB', '123 MiB', '3 GiB']);
    });

    it('is what the last event left, and nothing before the first', () => {
        expect([5, 10, 15, 20, 25, 35, 40, 99].map(t => memoryAt(memory, t))).toEqual([0, 400, 400, 600, 600, 200, 0, 0]);
        expect(memoryAt(null, 5)).toBe(0);
    });

    it('has the steps of the range, from its start to its end, and the highest level in it', () => {
        const series = memorySeries(memory, { minT: 15, maxT: 35 });
        expect(series).toEqual([[15, 400], [20, 600], [30, 200], [35, 200]]);
        expect(memoryMax(series)).toBe(600);
        expect(memorySeries(null, { minT: 0, maxT: 1 })).toEqual([]);
    });

    it('has an axis that reaches over the highest level, in round numbers', () => {
        const axis = memoryAxis(22 * 1024 * 1024);
        expect(axis.ticks.map(t => t.label)).toEqual(['0 B', '10 MiB', '20 MiB']);
        expect(axis.top).toBeCloseTo(22 * 1.1 * 1024 * 1024, 0);                        // 10% over the highest level, not up to the next round number
        expect(memoryAxis(22 * 1024 * 1024, 2).ticks.map(t => t.label)).toEqual(['0 B', '20 MiB']);
        expect(memoryAxis(31 * 1024 * 1024, 2).top).toBeLessThan(40 * 1024 * 1024);
        expect(memoryAxis(0).ticks).toHaveLength(1);
        expect(memoryAxis(700).top).toBeGreaterThanOrEqual(700);
    });

    it('lists the containers that hold the memory at a time, the biggest first', () => {
        expect(liveAt(memory, 25).containers.map(c => c.label)).toEqual(['a', 'b']);
        expect(liveAt(memory, 35).containers.map(c => c.label)).toEqual(['b']);
        expect(liveAt(memory, 5).containers).toEqual([]);
        expect(liveAt(memory, 25, 1)).toMatchObject({ more: 1 });
    });

    it('is a reading with the time, the bytes and the containers, and says when the sizes are estimates', () => {
        const text = memoryReading(memory, 25, 15, us => us + ' us');
        expect(text.split('\n')).toEqual(['+10 us', '600 B held', '  400 B  a (float)', '  200 B  b (float)']);
        expect(memoryReading({ ...memory, mocked: true }, 25, 15, us => us)).toContain('(estimated)');
    });
});

describe('the memory view of the timeline', () => {
    const model = buildTimeline([call], { view: 'memory', memory });

    it('has one row for the plot, over the time of the trace', () => {
        expect(model.view).toBe('memory');
        expect(model.rows.map(r => r.kind)).toEqual(['memory']);
        expect([model.range.minT, model.range.maxT]).toEqual([15, 35]);
        expect(model.items).toEqual([]);
        expect(model.series[0][0]).toBe(15);
        expect(buildTimeline([call], {}).view).toBeUndefined();     // the Gantt chart is as before
    });

    it('fills the pane up to a height of its own, and has a height of its own when there is little room', () => {
        expect(fitRowHeight(model, 400)).toBeGreaterThan(80);
        stackRows(model, 22);
        expect(model.rows[0].h).toBeGreaterThanOrEqual(80);
    });

    it('is drawn as the steps of the level, filled, with the grid, in the window, and its axis in the labels', () => {
        const view = makeView(model, 600), pal = palette(false);
        const svg = drawPlot(model, view, { x0: 0, x1: 600 }, pal, null);
        expect(svg.match(/<path/g)).toHaveLength(2);
        expect(svg).toContain('stroke="url(#tl-mem-line)"');                        // red, from transparent with the pressure
        expect(svg).toContain(`stop-color="${pal.memoryHigh}" stop-opacity="0"`);
        expect(svg).not.toContain('peak');                                          // no peak mark
        expect(svg.match(/<line /g).length).toBe(model.axis.ticks.length);
        const labels = drawLabels(model, pal);
        expect(labels).toContain('Memory');
        for (const tick of model.axis.ticks) expect(labels).toContain(tick.label);
        expect(drawLabels(buildTimeline([call], { view: 'memory', memory: { ...memory, mocked: true } }), pal)).toContain('(est.)');
    });

    it('marks a container as the block of its bytes over the time that it lived, and where it begins and ends', () => {
        const view = makeView(model, 600), pal = palette(false), win = { x0: 0, x1: 600 };
        const plain = drawPlot(model, view, win, pal, null);
        const marked = drawPlot(model, view, win, pal, null, { t0: 20, t1: 30, bytes: 300 });
        expect(marked.match(/<rect/g)).toHaveLength(1);
        expect(marked.match(/stroke-dasharray/g)).toHaveLength(2);
        expect(plain).not.toContain('<rect');
        // one that is never freed lasts to the end of the trace; one before the trace starts is cut at its start; one outside it is not marked
        expect(drawPlot(model, view, win, pal, null, { t0: 20, t1: null, bytes: 300 }).match(/stroke-dasharray/g)).toHaveLength(1);
        expect(drawPlot(model, view, win, pal, null, { t0: 0, t1: 25, bytes: 300 })).toContain('<rect');
        expect(drawPlot(model, view, win, pal, null, { t0: 100, t1: 200, bytes: 300 })).not.toContain('<rect');
    });

    it('marks the allocations and the deallocations on the curve, each with a tooltip that names the container', () => {
        const view = makeView(model, 600), pal = palette(false);
        const svg = drawPlot(model, view, { x0: 0, x1: 600 }, pal, null);
        const marks = [...svg.matchAll(/<polygon[^>]*data-tip="([^"]*)"/g)].map(m => m[1]);
        expect(marks).toEqual(['+5.0µs: allocated b (200 B)', '+15.0µs: freed a (400 B)']);   // the trace starts at 15: the first allocation and the last deallocation are outside
        expect(svg).toContain(pal.memoryAlloc);
        expect(svg).toContain(pal.memoryFree);
    });

    it('leaves out a mark that is within 3 px of the one before it of its kind, and the events without bytes', () => {
        const crowded = { ...memory, points: [[16, 10, 1, 10, 'x'], [16.0001, 20, 1, 10, 'y'], [17, 20, 1, 0, 'z'], [30, 10, -1, 10, 'w']] };
        const m = buildTimeline([call], { view: 'memory', memory: crowded }), view = makeView(m, 600);
        const tips = [...drawPlot(m, view, { x0: 0, x1: 600 }, palette(false), null).matchAll(/data-tip="([^"]*)"/g)].map(t => t[1]);
        expect(tips).toHaveLength(2);
    });

    it('can be a short row below the Gantt chart, which grows with the pane, with one axis for both', () => {
        const both = buildTimeline([call], { view: 'both', memory });
        expect(both.view).toBe('both');
        expect(both.rows.map(r => r.kind)).toEqual(['backend', 'memory']);
        expect(both.memoryRow).toBe(both.rows[1]);
        expect(both.rowsHeight).toBe(both.rows[0].y + both.rows[0].h + both.memoryRow.h);
        stackRows(both, 0);
        expect([both.rows[0].h, both.memoryRow.h]).toEqual([22, 56]);
        stackRows(both, 40);
        expect([both.rows[0].h, both.memoryRow.h]).toEqual([40, 120]);
        expect(both.memoryRow.y).toBe(40);
        const labelYs = [...drawLabels(both, palette(false)).matchAll(/<text x="66" y="([\d.]+)"/g)].map(m => +m[1]);
        expect(labelYs.length).toBeGreaterThan(0);
        labelYs.slice(1).forEach((y, i) => expect(Math.abs(labelYs[i] - y)).toBeGreaterThanOrEqual(12));      // no two labels of the axis overlap
        stackRows(both, fitRowHeight(both, 400));                                      // the plot grows faster than a row of calls
        expect([both.rows[0].h, both.memoryRow.h]).toEqual([100, 300]);
        stackRows(both, 40);
        const svg = drawPlot(both, makeView(both, 600), { x0: 0, x1: 600 }, palette(false), null);
        expect(svg).toContain('<rect');                                                // the bars of the chart
        expect(svg).toContain('<path');                                                // and the plot
        expect(drawLabels(both, palette(false))).toContain('Memory');
        expect(buildTimeline([call], { view: 'both', memory: { ...memory, mocked: true } }).memory.mocked).toBe(true);
    });

    it('paints with a plain colour when no memory is ever held', () => {
        const flat = buildTimeline([call], { view: 'memory', memory: { ...memory, points: [[20, 0, 1, 0, 'z']], containers: [] } });
        const svg = drawPlot(flat, makeView(flat, 600), { x0: 0, x1: 600 }, palette(false), null);
        expect(svg).not.toContain('url(#tl-mem-line)');
        expect(svg).toContain(palette(false).memoryLine);
    });

    it('has no plot for a trace without allocations', () => {
        const none = buildTimeline([call], { view: 'memory', memory: null });
        expect(none.series).toEqual([]);
        expect(drawPlot(none, makeView(none, 600), { x0: 0, x1: 600 }, palette(true), null)).toBe('');
    });
});

describe('the containers at a picked time, as the tree of a treemap', () => {
    const profile = {
        mocked: false, sized: true, peak: { bytes: 700, time: 25 }, points: [],
        containers: [
            { id: 1, label: 'a', type: 'float', region: 'train', bytes: 400, t0: 10, t1: 30 },
            { id: 2, label: 'b', type: 'double', region: 'train', bytes: 200, t0: 20, t1: null },
            { id: 3, label: 'c', type: 'int', region: null, bytes: 100, t0: 22, t1: 28 },
            { id: 4, label: 'z', type: 'int', region: 'train', bytes: 0, t0: 10, t1: null },
        ],
    };

    it('has a group for each region of the allocation and a leaf for each live container, by size', () => {
        const tree = snapshotTree(profile, 25, 10);
        expect(tree.root).toMatchObject({ kind: 'root', label: 'Memory', value: 700 });
        expect(tree.root.children.map(g => [g.kind, g.label, g.value])).toEqual([['group', 'train', 600], ['group', '(no region)', 100]]);
        expect(tree.root.children[0].children.map(i => [i.id, i.label, i.value])).toEqual([['container:1', 'a', 400], ['container:2', 'b', 200]]);
        expect(tree.root.children[0].children[0].data).toMatchObject({ type: 'container', elementType: 'float', t0: 10, t1: 30, at: 25, start: 10 });
    });

    it('leaves out what is freed, what is not allocated yet, and what has no size', () => {
        const ids = time => snapshotTree(profile, time, 10).root.children.flatMap(g => g.children.map(i => i.data.id)).sort();
        expect(ids(35)).toEqual([2]);
        expect(ids(15)).toEqual([1]);
        expect(snapshotTree(profile, 5, 0)).toBeNull();
        expect(snapshotTree(null, 5, 0)).toBeNull();
    });

    it('has the age of a container as a share of the time since the start, 0 for one just allocated', () => {
        const items = snapshotTree(profile, 30, 10).root.children.flatMap(g => g.children);
        expect(items.find(i => i.data.id === 2).data.age).toBeCloseTo(0.5, 6);      // allocated at 20: 10 of 20
        expect(snapshotTree(profile, 10, 10).root.children[0].children[0].data.age).toBe(0);
    });

    it('is a tree that the treemap can dive into, with the groups and the leaves as ids', () => {
        const ids = [];
        const walk = n => { ids.push(n.id); (n.children || []).forEach(walk); };
        walk(snapshotTree(profile, 25, 10).root);
        expect(new Set(ids).size).toBe(ids.length);
    });
});

