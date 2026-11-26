import { describe, it, expect } from 'vitest';
import { buildTimeTree, secondaryText, viewToShow, groupOf, GROUPINGS, shownIds, timeSpanOf, pathTo, diveTarget, regionTarget } from '../../script/treemap_model.js';
import { aggregateValue, totalTime, regionTime } from '../../script/aggregate.js';

const item = (id, start, end, parent, extra = {}) => ({ data: { id, label: id, type: 'skeleton_call', start, end, duration: end - start, ...(parent ? { parent } : {}), ...extra } });
const region = (id, start, end, parent) => ({ data: { id, label: id, type: 'region', region_start: start, region_end: end, ...(parent ? { parent } : {}) } });
const leaves = n => n.children ? n.children.flatMap(leaves) : [n];
const sum = n => leaves(n).reduce((s, l) => s + l.value, 0);

describe('buildTimeTree', () => {
    it('is null without timed nodes', () => {
        expect(buildTimeTree([])).toBeNull();
        expect(buildTimeTree([{ data: { id: 'a', type: 'region' } }])).toBeNull();
    });

    it('covers the span of the trace with the leaves, the untraced time as other', () => {
        const t = buildTimeTree([item('a', 10, 20), item('b', 30, 40), region('r', 50, 100), item('c', 60, 70, 'r')]);
        expect([t.start, t.end]).toEqual([10, 100]);
        expect(sum(t.root)).toBe(90);
        expect(t.root.children.map(c => c.kind)).toEqual(['item', 'item', 'region', 'other']);
        expect(t.root.children.at(-1).value).toBe(90 - 10 - 10 - 50);
        const r = t.root.children[2];
        expect(sum(r)).toBe(50);
        expect(r.children.map(c => [c.kind, c.value])).toEqual([['item', 10], ['other', 40]]);
    });

    it('nests regions, and puts an item whose region is unknown at the top', () => {
        const t = buildTimeTree([region('r1', 0, 100), region('r2', 10, 60, 'r1'), item('a', 20, 30, 'r2'), item('b', 70, 80, 'gone')]);
        const r1 = t.root.children.find(c => c.id === 'r1'), r2 = r1.children.find(c => c.id === 'r2');
        expect(r2.children.find(c => c.kind === 'item').id).toBe('a');
        expect(t.root.children.some(c => c.id === 'b')).toBe(true);
        expect(sum(t.root)).toBe(100);
    });

    it('leaves out items without duration', () => {
        const t = buildTimeTree([item('a', 5, 5), item('b', 0, 10)]);
        expect(leaves(t.root).map(l => l.id)).toEqual(['b']);
    });
});

describe('time without the untraced part', () => {
    it('has the calls only, and the regions as large as their calls', () => {
        const t = buildTimeTree([item('a', 10, 20), region('r', 50, 100), item('c', 60, 70, 'r')], { untraced: false });
        expect(leaves(t.root).map(l => l.id)).toEqual(['a', 'c']);
        expect(t.root.value).toBe(20);
        expect(t.root.children.find(c => c.id === 'r').value).toBe(10);
    });
});

describe('another measure than time', () => {
    const nodes = [region('r', 0, 100), item('a', 0, 10, 'r', { elements: [4] }), item('b', 20, 30, 'r', { elements: [9] }), item('c', 40, 50, 'r', { elements: [0] }), item('d', 60, 70)];

    it('sizes the leaves by it, without untraced parts, and leaves out those without a value', () => {
        const t = buildTimeTree(nodes, { measure: d => (d.elements ?? [1]).reduce((p, n) => p * n, 1) });
        const r = t.root.children.find(c => c.id === 'r');
        expect(r.children.map(c => [c.id, c.value])).toEqual([['a', 4], ['b', 9]]);
        expect(r.value).toBe(13);
        expect(leaves(t.root).some(l => l.kind === 'other')).toBe(false);
        expect(t.root.value).toBe(14);
    });
});

describe('diving', () => {
    const t = buildTimeTree([region('r1', 0, 100), region('r2', 10, 60, 'r1'), item('a', 20, 30, 'r2'), item('b', 70, 80, 'r1')]).root;

    it('finds the path to a node', () => {
        expect(pathTo(t, 'a').map(n => n.id)).toEqual(['root', 'r1', 'r2', 'a']);
        expect(pathTo(t, 'zz')).toBeNull();
    });

    it('goes one region down toward the selection, and no further than the innermost region', () => {
        expect(diveTarget(t, 'root', 'a').id).toBe('r1');
        expect(diveTarget(t, 'r1', 'a').id).toBe('r2');
        expect(diveTarget(t, 'r2', 'a')).toBeNull();
        expect(diveTarget(t, 'root', 'r2').id).toBe('r1');
        expect(diveTarget(t, 'r1', 'r2').id).toBe('r2');
        expect(diveTarget(t, 'r2', 'b')).toBeNull();
    });
});

describe('aggregated nodes', () => {
    // 3 iterations of a loop: the region ran 0-40, 100-140 and 200-240; the call in it 10-20, 110-125, 210-215
    const loop = region('r', 0, 240);
    loop.data.region_intervals = [[0, 40], [100, 140], [200, 240]];
    const call = item('a', 10, 20, 'r', { durations: [10, 15, 5], intervals: [[10, 20], [110, 125], [210, 215]], iteration_count: 3, elements: [4, 5] });

    it('has the time over its iterations', () => {
        expect(totalTime(call.data)).toBe(30);
        expect(regionTime(loop.data)).toBe(120);
        expect(totalTime({ start: 5, end: 9, duration: 4 })).toBe(4);
    });

    it('sizes a region by the intervals that it ran, the untraced time being what its calls leave of them', () => {
        const t = buildTimeTree([loop, call]);
        const r = t.root.children.find(c => c.id === 'r');
        expect([r.value, r.children.map(c => [c.kind, c.value])]).toEqual([120, [['item', 30], ['other', 90]]]);
    });

    it('adds up what adds up and averages what does not', () => {
        expect(aggregateValue('elements', call.data, 20)).toBe(60);
        expect(aggregateValue('ctr-cycles', call.data, 100)).toBe(300);
        expect(aggregateValue('ctr-ipc', call.data, 1.5)).toBe(1.5);
        expect(aggregateValue('iterations', call.data, 3)).toBe(3);
        expect(aggregateValue('duration-per-element', call.data, 99)).toBe(30 / (3 * 20));
        expect(aggregateValue('elements', { elements: [4, 5] }, 20)).toBe(20);
        expect(aggregateValue('ctr-cycles', { }, null)).toBeNull();
    });
});

describe('the second label of a leaf', () => {
    const call = { type: 'skeleton_call', label: 'update', pattern: 'MapOverlap 2D', backend: 'OpenMP', file: '/src/heat/heat_diffusion.cpp', line: 104, iteration_count: 22 };

    it('says the value of the area, with the iterations of an aggregated node', () => {
        expect(secondaryText('value', call, '63.5 ms')).toBe('63.5 ms \u00d722');
        expect(secondaryText('value', { ...call, iteration_count: 1 }, '3 ms')).toBe('3 ms');
    });

    it('says the pattern and the backend of a call, the kind of the others', () => {
        expect(secondaryText('kind', call, '')).toBe('MapOverlap 2D \u00b7 OpenMP');
        expect(secondaryText('kind', { type: 'transfer', direction: 'host-to-device' }, '')).toBe('Transfer \u00b7 host-to-device');
        expect(secondaryText('kind', { type: 'external', label: 'OpenCL initialization' }, '')).toBe('Initialization');
        expect(secondaryText('kind', { type: 'compile' }, '')).toBe('compile');
    });

    it('says the file and line, if it has them', () => {
        expect(secondaryText('place', call, '')).toBe('heat_diffusion.cpp:104');
        expect(secondaryText('place', { ...call, line: -1 }, '')).toBe('');
        expect(secondaryText('place', { type: 'external' }, '')).toBe('');
    });

    it('says nothing when it is off', () => {
        expect(secondaryText('none', call, 'x')).toBe('');
    });
});

describe('showing a circle of the packing', () => {
    const size = { w: 400, h: 300 }, still = { x: 0, y: 0, k: 1 }, out = { x: 0, y: 0, k: 0.1 }, wide = { range: [0.01, 5000] };   // out: zoomed out too far to show a leaf

    it('does nothing for one that is in view and large enough to see', () => {
        expect(viewToShow({ x: 200, y: 150, r: 20 }, size, still)).toBeNull();
    });

    it('takes a part of the plot as the view: in it, and centred in it', () => {
        const part = { x: 100, y: 50, w: 400, h: 300 };
        expect(viewToShow({ x: 300, y: 200, r: 20 }, part, still)).toBeNull();            // in the part
        expect(viewToShow({ x: 30, y: 200, r: 20 }, part, still)).not.toBeNull();         // in the plot, but left of the part
        const to = viewToShow({ x: 1000, y: 50, r: 20, parent: { r: 60 } }, part, out, wide);
        expect(1000 * to.k + to.x).toBeCloseTo(300, 6);                                  // the middle of the part
        expect(50 * to.k + to.y).toBeCloseTo(200, 6);
    });

    it('shows a leaf with the region around it, the leaf not too large', () => {
        const leaf = { x: 1000, y: 50, r: 20, parent: { r: 60 } };
        const to = viewToShow(leaf, size, out, wide);
        expect(to.k).toBeCloseTo(300 / 5 / 40, 6);                                       // the region would take 0.9 of the view: more than 1/5 for the leaf
        expect(1000 * to.k + to.x).toBeCloseTo(200, 6);
        expect(50 * to.k + to.y).toBeCloseTo(150, 6);
        const roomy = viewToShow({ x: 1000, y: 50, r: 20, parent: { r: 100 } }, size, out, wide);
        expect(roomy.k).toBeCloseTo(0.9 * 300 / 200, 6);                                 // the region fits the view, and the leaf is large enough and not too large
    });

    it('shows a leaf that is tiny at a size that can be seen, even if that cuts the region off', () => {
        const to = viewToShow({ x: 10, y: 10, r: 0.14, parent: { r: 3 } }, size, out, wide);
        expect(to.k).toBeCloseTo(28 / 0.28, 6);
        expect(3 * to.k * 2).toBeGreaterThan(size.h);
    });

    it('keeps a zoom that the user has chosen, if the leaf is shown well by it, and only moves', () => {
        const leaf = { x: 1000, y: 50, r: 5, parent: { r: 50 } };
        const to = viewToShow(leaf, size, { x: 0, y: 0, k: 6 }, wide);                    // 60 pixels across: between 28 and 1/5 of the view
        expect(to.k).toBe(6);
        expect(1000 * 6 + to.x).toBeCloseTo(200, 6);
    });

    it('zooms in on one that is in view but too small to see, and fits a region to the view', () => {
        expect(viewToShow({ x: 200, y: 150, r: 2, parent: { r: 100 } }, size, still)).not.toBeNull();
        expect(viewToShow({ x: 100, y: 100, r: 400, region: true }, size, still, wide).k).toBeCloseTo(0.9 * 300 / 800, 6);
    });

    it('moves for a circle that sticks out of the view, and keeps the zoom within its range', () => {
        expect(viewToShow({ x: 395, y: 150, r: 20 }, size, still)).not.toBeNull();
        expect(viewToShow({ x: 0, y: 0, r: 0.01 }, size, still, { range: [0.5, 200] }).k).toBe(200);
    });
});

describe('grouping the items by something else than their regions', () => {
    const call = (id, start, end, parent, extra = {}) => item(id, start, end, parent, { pattern: 'Map 1D', backend: 'CPU', file: '/src/a.cpp', ...extra });
    const nodes = [region('r', 0, 100), call('a', 0, 10, 'r'), call('b', 20, 50, 'r', { pattern: 'Reduce 1D-Full', backend: 'OpenMP', file: '/src/b.cpp' }),
                   call('c', 60, 70, null, { backend: 'OpenMP' }), { data: { id: 't', type: 'transfer', label: 'T', start: 80, end: 85, duration: 5, direction: 'host-to-device' } }];

    it('puts the items in a group for each name, by size, and leaves the regions out', () => {
        const t = buildTimeTree(nodes, { group: groupOf('pattern') });
        expect(t.root.children.filter(c => c.kind === 'group').map(g => [g.label, g.value, g.children.map(i => i.id)])).toEqual([
            ['Reduce', 30, ['b']], ['Map', 20, ['a', 'c']], ['Transfer', 5, ['t']]]);
        expect(t.root.children.some(c => c.kind === 'region')).toBe(false);
        expect(t.root.children.map(c => c.id)).toContain('group:Reduce');
    });

    it('has the untraced time of the trace at the top, and the groups add up to what the items are', () => {
        const t = buildTimeTree(nodes, { group: groupOf('backend') });
        const kids = t.root.children;
        expect(kids.filter(c => c.kind === 'group').map(g => [g.label, g.value])).toEqual([['OpenMP', 40], ['CPU', 10], ['Transfer', 5]]);
        expect(kids.at(-1).kind).toBe('other');
        expect(t.root.children.reduce((sum, c) => sum + c.value, 0)).toBe(t.end - t.start);
        expect(buildTimeTree(nodes, { group: groupOf('backend'), untraced: false }).root.children.some(c => c.kind === 'other')).toBe(false);
    });

    it('groups by the file of the source, and what has none together', () => {
        const t = buildTimeTree(nodes, { group: groupOf('file') });
        expect(t.root.children.filter(c => c.kind === 'group').map(g => g.label).sort()).toEqual(['(no source)', 'a.cpp', 'b.cpp']);
    });

    it('is no grouping for the regions, and can be dived into', () => {
        expect(GROUPINGS[0]).toBe('region');
        expect(groupOf('region')).toBeNull();
        const t = buildTimeTree(nodes, { group: groupOf('pattern') });
        expect(diveTarget(t.root, 'root', 'a').id).toBe('group:Map');
        expect(diveTarget(t.root, 'group:Map', 'a')).toBeNull();
    });

    it('sizes by the measure, and by 1 for each item when it is the same for all', () => {
        const t = buildTimeTree(nodes, { group: groupOf('pattern'), measure: () => 1 });
        expect(t.root.children.map(c => [c.label, c.value])).toEqual([['Map', 2], ['Reduce', 1], ['Transfer', 1]]);
    });
});

describe('the nodes that a tree shows', () => {
    const nodes = [region('r', 0, 100), item('a', 0, 10, 'r'), item('b', 20, 50, 'r', { elements: [0] }), item('z', 60, 60), { data: { id: 'al', type: 'allocation', label: 'A', timestamp: 5 } }];

    it('are its items and regions, not the untraced time, the groups, or nodes without time', () => {
        const ids = shownIds(buildTimeTree(nodes).root);
        expect([...ids].sort()).toEqual(['a', 'b', 'r']);                         // z has no duration, the allocation no start and end
        expect([...shownIds(buildTimeTree(nodes, { group: groupOf('pattern') }).root)].sort()).toEqual(['a', 'b']);           // the regions are not shown
    });

    it('leave out the items that the measure gives nothing', () => {
        expect([...shownIds(buildTimeTree(nodes, { measure: d => (d.elements ?? [1]).reduce((p, x) => p * x, 1) }).root)].sort()).toEqual(['a', 'r', 'z']);   // b has 0 elements; z has no time but 1 element
    });
});

describe('the time span of what the treemap shows', () => {
    const nodes = [region('r', 100, 400), region('s', 150, 250, 'r'), item('a', 160, 170, 's'), item('b', 300, 350, 'r', { intervals: [[300, 320], [330, 350]] }), item('c', 500, 520)];
    const model = buildTimeTree(nodes);
    const find = id => pathTo(model.root, id).at(-1);

    it('is the span of the trace for the program, and the intervals of a region', () => {
        expect(timeSpanOf(model.root, model)).toEqual([100, 520]);
        expect(timeSpanOf(find('r'), model)).toEqual([100, 400]);
        expect(timeSpanOf(find('s'), model)).toEqual([150, 250]);
    });

    it('is that of the intervals of an item, which can be several', () => {
        expect(timeSpanOf(find('b'), model)).toEqual([300, 350]);
        expect(timeSpanOf(find('c'), model)).toEqual([500, 520]);
    });

    it('is that of the items under a group, and none for a node that has none', () => {
        const grouped = buildTimeTree(nodes, { group: groupOf('pattern') });
        const group = grouped.root.children.find(c => c.kind === 'group');
        expect(timeSpanOf(group, grouped)).toEqual([160, 520]);
        expect(timeSpanOf({ kind: 'group', children: [] }, grouped)).toBeNull();
        expect(timeSpanOf({ kind: 'root' }, { start: NaN, end: NaN })).toBeNull();
    });
});

describe('the span of the trace, which aggregation does not change', () => {
    // a call in a loop: three iterations, which aggregation makes one node with the start and end of the first, and the intervals of all
    const iterations = [[10, 20], [110, 120], [210, 220]];
    const plain = iterations.map(([a, b], i) => item('c' + i, a, b));
    const merged = [{ data: { id: 'c', type: 'skeleton_call', label: 'c', start: 10, end: 20, duration: 10, durations: [10, 10, 10], intervals: iterations, iteration_count: 3 } }];

    it('is from the first start to the last end of all the iterations', () => {
        const a = buildTimeTree(plain), b = buildTimeTree(merged);
        expect([a.start, a.end]).toEqual([10, 220]);
        expect([b.start, b.end]).toEqual([10, 220]);
        expect(a.root.value).toBe(210);
        expect(b.root.value).toBe(210);                            // the same area in total: the untraced time is what the calls leave of the span
        expect(timeSpanOf(b.root, b)).toEqual([10, 220]);
    });

    it('counts the iterations of a region that was merged', () => {
        const loop = region('r', 10, 20);
        loop.data.region_intervals = iterations;
        const t = buildTimeTree([loop, item('x', 12, 14, 'r')]);
        expect([t.start, t.end]).toEqual([10, 220]);
    });
});

describe('rooting the treemap at a highlighted region', () => {
    const t = buildTimeTree([region('r1', 0, 100), region('r2', 10, 60, 'r1'), region('r3', 65, 95, 'r1'), item('a', 20, 30, 'r2'), item('b', 70, 80, 'r3')]).root;

    it('is the region itself for a region', () => {
        expect(regionTarget(t, ['r2']).id).toBe('r2');
        expect(regionTarget(t, ['r1']).id).toBe('r1');
    });
    it('is the deepest region that holds all the nodes of an aggregate', () => {
        expect(regionTarget(t, ['r2', 'r3']).id).toBe('r1');
        expect(regionTarget(t, ['r1', 'r3']).id).toBe('r1');
        expect(regionTarget(t, ['r1', 'zz']).id).toBe('r1');   // a node that the tree does not have is left out
    });
    it('is the program when the regions have only that in common', () => {
        const flat = buildTimeTree([region('x', 0, 40), region('y', 50, 90)]).root;
        expect(regionTarget(flat, ['x', 'y']).kind).toBe('root');
    });
    it('is nothing for a call, or for what the tree does not have', () => {
        expect(regionTarget(t, ['a'])).toBeNull();
        expect(regionTarget(t, ['zz'])).toBeNull();
        expect(regionTarget(t, [])).toBeNull();
    });
});

describe('the contents of a collapsed region', () => {
    const hidden = d => ({ data: { ...d.data, hidden: true } });
    // r1 is expanded; r2 in it is collapsed, so what is in r2 is marked hidden
    const t = buildTimeTree([region('r1', 0, 100), region('r2', 10, 60, 'r1'), hidden(item('a', 20, 30, 'r2')), item('b', 70, 80, 'r1')]).root;
    const find = id => pathTo(t, id).at(-1);

    it('keeps its mark, which the view fades', () => {
        expect(find('a').data.hidden).toBe(true);
        expect(find('b').data.hidden).toBeUndefined();
    });
    it('includes its untraced time, and no other', () => {
        expect(find('r2:other').hidden).toBe(true);
        expect(find('r1:other').hidden).toBeUndefined();
        expect(find('r2').data.hidden).toBeUndefined();   // the collapsed region itself shows
    });
});


describe('a time that counts each instant once', () => {
    const typed = (type, id, start, end, parent) => ({ data: { id, label: id, type, start, end, duration: end - start, ...(parent ? { parent } : {}) } });
    const shares = t => Object.fromEntries(leaves(t.root).map(l => [l.id, l.value]));

    it('adds up to the span of the trace', () => {
        const t = buildTimeTree([item('a', 0, 10), item('b', 5, 15), typed('external', 'x', 2, 30)]);
        expect([t.root.value, sum(t.root)]).toEqual([30, 30]);
    });

    it('gives an instant to the most specific item that runs, equal ones in equal parts', () => {
        // an external access that waits while a build, a call and a copy run
        const t = buildTimeTree([typed('external', 'x', 0, 100), typed('compile', 'k', 10, 30), item('a', 20, 50), typed('transfer', 'c', 40, 45)]);
        expect(shares(t)).toEqual({ x: 60, k: 10, a: 25, c: 5 });
        expect(shares(buildTimeTree([item('a', 0, 10), item('b', 0, 10)]))).toEqual({ a: 5, b: 5 });
    });

    it('leaves out an item that others cover, and has no untraced time where something runs', () => {
        const t = buildTimeTree([typed('external', 'x', 2, 8), item('a', 0, 10)]);
        expect(shares(t)).toEqual({ a: 10 });
    });

    it('puts the untraced time in the innermost region that runs then', () => {
        const inner = region('i', 10, 40, 'o');
        inner.data.region_depth = 1;
        const t = buildTimeTree([region('o', 0, 60), inner, item('a', 20, 30, 'i'), item('b', 70, 80)]);
        const o = t.root.children.find(c => c.id === 'o'), i = o.children.find(c => c.id === 'i');
        expect(i.children.map(c => [c.id, c.value])).toEqual([['a', 10], ['i:other', 20]]);
        expect([o.value, o.children.find(c => c.kind === 'other').value, t.root.value]).toEqual([60, 30, 80]);
        expect(sum(t.root)).toBe(80);
    });

    it('counts a call that runs after its region in the region, once', () => {
        const t = buildTimeTree([region('r', 0, 10), item('a', 5, 30, 'r'), region('s', 10, 20)]);
        expect(t.root.value).toBe(30);
        expect(t.root.children.find(c => c.id === 'r').value).toBe(30);
        expect(t.root.children.find(c => c.id === 's').value).toBe(0);
    });

    it('is the same in groups, and without the untraced part', () => {
        const nodes = [item('a', 0, 10), typed('external', 'x', 5, 20), item('b', 30, 40)];
        const grouped = buildTimeTree(nodes, { group: d => d.type });
        expect([grouped.root.value, sum(grouped.root)]).toEqual([40, 40]);
        const traced = buildTimeTree(nodes, { untraced: false });
        expect([traced.root.value, sum(traced.root)]).toEqual([30, 30]);
    });
});
