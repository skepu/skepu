// test_notes.js — the user's comments on nodes: through the worker, in the graphs made after they were added, and where they are placed.
import { describe, it, expect, beforeAll, beforeEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { freeSpot, freeSpotInside, windowSpot, GAP } from '../../script/note_place.js';
import { notePreview } from '../../script/graph_style.js';
import { parseTrace, withNotes } from '../../script/backend/trace.js';
import { buildTimeline } from '../../script/timeline/model.js';
import { makeView, drawPlot, NOTE_MIN_W } from '../../script/timeline/draw.js';
import { palette } from '../../script/timeline/style.js';
import { notesByNode } from '../../script/graph_style.js';
import { TraceDataProvider } from '../../script/TraceDataProvider.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../..');
const trace = readFileSync(join(ROOT, 'examples/horner/trace_horner_openmp.json'), 'utf-8');

const replies = {};
let seq = 0;
async function call(type, payload = {}) {
    const id = String(++seq);
    await globalThis.self.onmessage({ data: { id, type, ...payload } });
    const reply = replies[id];
    if (reply.type === 'error') throw new Error(reply.error);
    return reply;
}

const options = { show_regions: true, expand_all_regions: true };
const dag = (more = {}) => call('graph', { mode: 'dependence-dag', ...options, ...more });
const tree = (more = {}) => call('graph', { mode: 'program-tree', ...options, ...more });
const load = (traceJson = trace, traceFilename = 't.json') => call('load', { traceJson, traceFilename, cppFiles: {}, snapshotFiles: {} });
const add = node => call('note', { action: 'add', nodeId: node.id });

const find = (graph, wanted) => graph.nodes.map(n => n.data).find(d => Object.entries(wanted).every(([k, v]) => d[k] === v));
const notes = graph => graph.nodes.map(n => n.data).filter(d => d.type === 'note');
/** The labels of the nodes that the notes hang from. */
const noted = graph => graph.edges.map(e => e.data).filter(e => e.type === 'note-edge')
    .map(e => find(graph, { id: e.source }).label);

beforeAll(async () => {
    globalThis.self = {
        postMessage: m => { replies[m.id] = m; },
        location: { href: 'file://' + join(ROOT, 'script/backend/visualizer.js') },
        addEventListener() {},
    };
    await import(join(ROOT, 'script/backend/visualizer.js?notes'));
});

describe('a note', () => {
    beforeEach(() => load());

    it('is a child of the node, in its region', async () => {
        const of = (await dag()).nodes.map(n => n.data).find(d => d.type === 'skeleton_call' && d.parent);
        const { node, edge } = await add(of);
        expect(node.data).toMatchObject({ type: 'note', text: '', parent: of.parent, total_order: of.total_order });
        expect(edge.data).toMatchObject({ type: 'note-edge', source: of.id, target: node.data.id });
        const after = await dag();
        expect(notes(after)).toHaveLength(1);
        expect(noted(after)).toEqual([of.label]);
        expect(find(after, { type: 'note' }).parent).toBe(find(after, { label: of.label, total_order: of.total_order }).parent);
    });

    it('leaves the dependences and the analysis as they were', async () => {
        const before = await dag();
        await add(find(before, { label: 'gen_even' }));
        const after = await dag();
        const others = g => g.nodes.filter(n => n.data.type !== 'note')
            .map(({ data: d }) => [d.label, d.dag_depth, d.is_critical_path, d.fan_in, d.fan_out]);
        expect(others(after)).toEqual(others(before));
        expect(after.edges.filter(e => e.data.type !== 'note-edge')).toHaveLength(before.edges.length);
        expect(after.timeline_nodes).toHaveLength(before.timeline_nodes.length);
        expect(after.badge_nodes).toHaveLength(before.badge_nodes.length);
    });

    it('keeps the text and the tint that are set, each on its own', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        expect(node.data.tint).toBe('neutral');
        const set = changes => call('note', { action: 'set', noteId: node.data.note_id, ...changes });
        expect((await set({ text: 'slow' })).found).toBe(true);
        await set({ tint: 'blue' });
        expect((await dag()).edges.find(e => e.data.type === 'note-edge').data.tint).toBe('blue');
        expect(find(await dag(), { type: 'note' })).toMatchObject({ text: 'slow', tint: 'blue' });
        await set({ text: 'fast' });
        expect(find(await dag(), { type: 'note' })).toMatchObject({ text: 'fast', tint: 'blue' });
    });

    it('branches off the chain of the program tree', async () => {
        const before = await tree();
        // a node that the chain goes on from
        const of = before.nodes.map(n => n.data).find(d => d.type !== 'tree-region' && before.edges.some(e => e.data.source === d.id));
        const next = before.edges.filter(e => e.data.source === of.id).map(e => find(before, { id: e.data.target }).label);
        const added = await add(of);
        expect(added.node.data.parent).toBeUndefined();
        const after = await tree();
        const from = find(after, { label: of.label, total_order: of.total_order });
        const children = after.edges.filter(e => e.data.source === from.id).map(e => e.data.type);
        expect(children.sort()).toEqual(['note-edge', ...next.map(() => 'tree-edge')]);
        const note = find(after, { type: 'note' });
        expect(after.edges.filter(e => e.data.source === note.id)).toEqual([]);
        expect(after.edges.filter(e => e.data.target === note.id)).toHaveLength(1);
    });

    it('stays with its node in both modes, and with merged iterations', async () => {
        await add(find(await tree(), { label: 'gen_even' }));
        for (const graph of [await dag(), await tree(), await dag({ collapse_iteration: true }), await dag({ container_transfers: true, show_scalars: true })])
            expect(noted(graph)).toEqual(['gen_even']);
    });

    it('on a region is in it, with no edge, and is hidden with it', async () => {
        const region = (await dag()).nodes.map(n => n.data).find(d => d.type === 'region');
        const { node, edge } = await add(region);
        expect(node.data).toMatchObject({ parent: region.id, of: region.label });
        expect(edge).toBeNull();
        const graph = await dag();
        expect(find(graph, { type: 'note' }).parent).toBe(find(graph, { type: 'region', label: region.label }).id);
        expect(noted(graph)).toEqual([]);
        expect(notes(await dag({ expand_all_regions: false, expanded_regions: '' }))).toHaveLength(0);
    });

    it('on a region branches off it in the program tree', async () => {
        await add((await dag()).nodes.map(n => n.data).find(d => d.type === 'region'));
        const graph = await tree();
        expect(noted(graph)).toEqual([find(graph, { type: 'tree-region', label: find(graph, { type: 'note' }).of }).label]);
    });

    it('in a region is hidden with it', async () => {
        const graph = await dag();
        const inside = graph.nodes.map(n => n.data).find(d => d.type === 'skeleton_call' && d.parent);
        await add(inside);
        expect(notes(await dag({ expand_all_regions: false, expanded_regions: '' }))).toHaveLength(0);
    });

    it('of the program is a node of its own in the dependence graph', async () => {
        await dag();
        const { node, edge } = await add({ id: null });
        expect(node.data).toMatchObject({ of: 'Program' });
        expect(node.data.parent).toBeUndefined();
        expect(edge).toBeNull();
        const graph = await dag({ expand_all_regions: false, expanded_regions: '' });
        expect(notes(graph)).toHaveLength(1);
        expect(noted(graph)).toEqual([]);
        const asTree = await tree();
        expect(noted(asTree)).toEqual([find(asTree, { persistent_region_id: 'region_global' }).label]);
    });

    it('made on the root of the program tree is one of the program', async () => {
        await add(find(await tree(), { persistent_region_id: 'region_global' }));
        expect(find(await dag(), { type: 'note' })).toMatchObject({ of: 'Program' });
    });

    it('can be removed', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        expect((await call('note', { action: 'remove', noteId: node.data.note_id })).found).toBe(true);
        expect(notes(await dag())).toHaveLength(0);
    });

    it('is listed with the label of its node', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        await call('note', { action: 'set', noteId: node.data.note_id, text: 'slow', tint: 'red' });
        expect((await call('note', { action: 'list' })).notes).toMatchObject([{ id: node.data.note_id, of: 'gen_even', text: 'slow', tint: 'red' }]);
    });

    it('is in the trace that is saved, and in the graphs of that file', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        await call('note', { action: 'set', noteId: node.data.note_id, text: 'slow', tint: 'red' });
        const { fileName, content } = await call('note', { action: 'saveTrace' });
        expect(fileName).toBe('t.notes.json');
        expect(parseTrace(content).events).toEqual(parseTrace(trace).events);
        await load(content, fileName);
        const graph = await dag();
        expect(notes(graph)).toMatchObject([{ text: 'slow', tint: 'red' }]);
        expect(noted(graph)).toEqual(['gen_even']);
        // saved again: the same file, with the notes once
        expect(await call('note', { action: 'saveTrace' })).toMatchObject({ fileName, content });
    });

    it('that is removed is not in the trace that is saved', async () => {
        await add(find(await dag(), { label: 'gen_even' }));
        const saved = (await call('note', { action: 'saveTrace' })).content;
        await load(saved);
        await call('note', { action: 'remove', noteId: notes(await dag())[0].note_id });
        expect((await call('note', { action: 'list' })).fileDiffers).toBe(true);
        const { content } = await call('note', { action: 'saveTrace' });
        expect(JSON.parse(content)).not.toHaveProperty('notes');
    });

    it('gives its changes, which are made again when the trace of the same text is loaded', async () => {
        const { traceMark } = await load();
        expect(traceMark).toMatch(/^[0-9a-f]{64}$/);
        const added = await add(find(await dag(), { label: 'gen_even' }));
        expect(added.kept).toMatchObject({ mark: traceMark, inFile: false, note: { text: '' } });
        const { kept } = await call('note', { action: 'set', noteId: added.node.data.note_id, text: 'slow' });
        expect(kept.uid).toBe(added.kept.uid);
        expect((await load()).traceMark).toBe(traceMark);
        await call('note', { action: 'restore', changes: { [kept.uid]: kept.note } });
        expect(notes(await dag())).toMatchObject([{ text: 'slow' }]);
        expect((await load(trace + ' ')).traceMark).not.toBe(traceMark);
    });

    it('of a file is changed and removed by the changes to it', async () => {
        for (const text of ['one', 'two']) {
            const { node } = await add(find(await dag(), { label: 'gen_even' }));
            await call('note', { action: 'set', noteId: node.data.note_id, text });
        }
        const file = (await call('note', { action: 'saveTrace' })).content;
        await load(file);
        const [one, two] = notes(await dag());
        const removed = (await call('note', { action: 'remove', noteId: one.note_id })).kept;
        const edited = (await call('note', { action: 'set', noteId: two.note_id, text: 'second' })).kept;
        expect([removed.inFile, removed.note, edited.inFile]).toEqual([true, null, true]);
        await load(file);
        await call('note', { action: 'restore', changes: { [removed.uid]: removed.note, [edited.uid]: edited.note } });
        expect(notes(await dag()).map(n => n.text)).toEqual(['second']);
    });

    it('names its node, whose info lists it', async () => {
        const of = find(await dag(), { label: 'gen_even' });
        const { node } = await add(of);
        expect(node.data.anchor_id).toBe(of.id);
        await call('note', { action: 'set', noteId: node.data.note_id, text: 'slow', tint: 'red' });
        expect((await call('getData', { nodeId: of.id })).notes).toEqual([{ id: node.data.note_id, text: 'slow', tint: 'red' }]);
        const graph = await dag();
        expect(find(graph, { type: 'note' }).anchor_id).toBe(find(graph, { label: 'gen_even' }).id);
    });

    it('of a region is listed by it, and one of the program names no node', async () => {
        const region = (await dag()).nodes.map(n => n.data).find(d => d.type === 'region');
        await add(region);
        expect((await call('getData', { nodeId: region.id })).notes).toHaveLength(1);
        await tree();
        expect((await add({ id: null })).node.data.anchor_id).toBeNull();
    });

    it('is in the data of the graph also when its node is hidden', async () => {
        const inside = (await dag()).nodes.map(n => n.data).find(d => d.type === 'skeleton_call' && d.parent);
        const { node } = await add(inside);
        const collapsed = await dag({ expand_all_regions: false, expanded_regions: '' });
        expect(collapsed.notes).toMatchObject([{ id: node.data.note_id, of: inside.label, text: '', tint: 'neutral' }]);
    });

    it('is gone with its trace', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        await load();
        expect(notes(await dag())).toHaveLength(0);
        expect((await call('note', { action: 'set', noteId: node.data.note_id, text: 'x' })).found).toBe(false);
    });

    it('cannot have a note of its own', async () => {
        const { node } = await add(find(await dag(), { label: 'gen_even' }));
        await expect(add(node.data)).rejects.toThrow('No node for a note');
    });
});

describe('the place of a new note', () => {
    const anchor = { x1: 0, y1: 0, x2: 40, y2: 40 }, size = { w: 80, h: 40 };
    const box = c => ({ x1: c.x - size.w / 2, y1: c.y - size.h / 2, x2: c.x + size.w / 2, y2: c.y + size.h / 2 });
    const apart = (a, b) => a.x2 <= b.x1 || b.x2 <= a.x1 || a.y2 <= b.y1 || b.y2 <= a.y1;

    it('is beside the node, further along the ranks', () => {
        expect(freeSpot(anchor, size, [anchor], true)).toEqual({ x: 40 + GAP + 40, y: 20 + 40 + GAP / 2 });
        const sideways = freeSpot(anchor, size, [anchor], false);
        expect(sideways.x).toBeGreaterThan(20);
        expect(sideways.y).toBe(40 + GAP + 20);
    });

    it('in a region is inside it where there is room, else beside it', () => {
        const region = { x1: 0, y1: 0, x2: 300, y2: 100 };
        const inside = box(freeSpotInside(region, size, [{ x1: 200, y1: 0, x2: 300, y2: 100 }], true));
        expect(inside.x2).toBeLessThanOrEqual(200);
        expect([inside.x1 >= 0, inside.y1 >= 0, inside.y2 <= 100]).toEqual([true, true, true]);
        const full = box(freeSpotInside(region, size, [region], true));
        expect(apart(full, region)).toBe(true);
    });

    it('covers no node', () => {
        const taken = [anchor];
        for (let i = 0; i < 40; i++) {   // more than the places beside the node
            const next = box(freeSpot(anchor, size, taken, true));
            expect(taken.every(t => apart(next, t))).toBe(true);
            taken.push(next);
        }
    });
});

describe('the text on the node of a note', () => {
    it('is the start of the first line, in words that fit the node', () => {
        expect(notePreview('')).toBe('Note');
        expect(notePreview('\n  two\t words \r\nand more')).toBe('two words');
        expect(notePreview('This stencil call is slow in the first iterations')).toBe('This stencil call…');
        expect(notePreview('averyverylongidentifier')).toBe('averyvery longiden…');
    });
});

describe('the notes in a trace file', () => {
    const events = [{ type: 'allocation', label: 'A', object_id: 1, time: 0, line: 1 }];

    it('make an object of a trace that is an array', () => {
        const text = withNotes(JSON.stringify(events), [{ text: 'x' }]);
        expect(JSON.parse(text)).toEqual({ data: events, notes: [{ text: 'x' }] });
    });

    it('replace those of the file, and leave the rest as written', () => {
        const text = withNotes('{ "notes": [1], "data": [ {"a":1.50} ], "header": {"notes": 2} }', [{ text: 'x' }]);
        expect(text).toContain('[ {"a":1.50} ]');
        expect(JSON.parse(text)).toEqual({ data: [{ a: 1.5 }], header: { notes: 2 }, notes: [{ text: 'x' }] });
    });

    it('are loaded without what is not a note', async () => {
        const anchor = { type: 'allocation', label: 'A', traceIndex: 0 };
        await load(JSON.stringify({ data: events, notes: [null, 3, { text: 'no anchor' }, { anchor, text: 'ok', tint: 'plaid' }] }));
        expect((await call('note', { action: 'list' })).notes).toMatchObject([{ of: 'A', text: 'ok', tint: 'neutral' }]);
    });
});

describe('the notes as Markdown', () => {
    const call_ = (label, region, start, line) => ({ type: 'skeleton_call', label, region, start, end: start + 1, file: 'p.cpp', line, backend: 'CPU',
        pattern: 'Map', object_id: 9, elements: [4], elwise_inputs: [], proxy_inputs: [], scalar_inputs: [], outputs: [] });
    const events = [
        { type: 'region', label: 'outer', region_depth: 1, time: 0 },
        { type: 'region', label: 'inner_loop', region: 'outer', region_depth: 2, time: 1 },
        call_('step', 'inner_loop', 2, 10),
        call_('step', 'inner_loop', 4, 10),
        call_('after', 'outer', 6, 20),
        call_('free', undefined, 8, 30),
    ];

    it('are in sections as the regions nest, in the order of the trace', async () => {
        await load(JSON.stringify(events), 'p.json');
        const graph = await dag();
        const nodes = graph.nodes.map(n => n.data);
        const say = async (node, text, tint) => {
            const added = await add(node);
            await call('note', { action: 'set', noteId: added.node.data.note_id, text, tint });
        };
        // added out of order
        await say(nodes.find(d => d.label === 'after'), 'third', 'neutral');
        await say(nodes.filter(d => d.label === 'step')[1], 'second\n\nmore', 'blue');
        await say(nodes.find(d => d.label === 'inner_loop'), 'first', 'neutral');
        await say(nodes.find(d => d.label === 'free'), 'top', 'neutral');
        const { fileName, content } = await call('note', { action: 'saveMarkdown' });
        expect(fileName).toBe('p.notes.md');
        expect(content).toBe([
            '# Notes: `p.json`\n',
            '- **free** · `p.cpp:30`\n\n  top\n',
            '## outer\n',
            '- **after** · `p.cpp:20`\n\n  third\n',
            '### inner_loop\n',
            '- **This region**\n\n  first\n',
            '- 🔵 **step** #2 · `p.cpp:10`\n\n  second\n\n  more\n',
        ].join('\n'));
    });
});

describe('the place of the window of a note', () => {
    const page = { width: 1000, height: 600 }, size = { w: 180, h: 130 };
    const node = { left: 400, top: 200, right: 440, bottom: 230 };
    const spot = (at, avoid) => windowSpot(at, size, page, avoid);
    const clearOf = (p, b) => p.x + size.w <= b.left || b.right <= p.x || p.y + size.h <= b.top || b.bottom <= p.y;

    it('is right of the node, or left of it at the edge of the page', () => {
        expect(spot(node)).toEqual({ x: 452, y: 200 });
        expect(spot({ left: 900, top: 200, right: 940, bottom: 230 })).toEqual({ x: 708, y: 200 });
    });

    it('is clear of what it must not cover', () => {
        const panel = { left: 450, top: 150, right: 800, bottom: 450 };
        expect(clearOf(spot(node, [panel]), panel)).toBe(true);
        const wide = { left: 0, top: 150, right: 1000, bottom: 600 };
        expect(clearOf(spot(node, [wide]), wide)).toBe(true);
    });

    it('is as near as it can be when no place beside the node is clear', () => {
        const bar = { left: 300, top: 500, right: 300, bottom: 500 };
        const timeline = { left: 0, top: 460, right: 700, bottom: 600 }, panel = { left: 400, top: 100, right: 700, bottom: 360 };
        const p = spot(bar, [panel, timeline]);
        expect([clearOf(p, panel), clearOf(p, timeline)]).toEqual([true, true]);
        expect(p.y).toBe(460 - 12 - size.h);   // just above the timeline, not above the panel
    });

    it('is on the page when nothing is clear', () => {
        expect(spot(node, [{ left: 0, top: 0, right: 1000, bottom: 600 }])).toEqual({ x: 452, y: 200 });
    });
});

describe('the note icons of the timeline', () => {
    const call_ = (id, start, end) => ({ data: { id, label: id, type: 'skeleton_call', start, end, backend: 'CPU' } });
    const model = buildTimeline([call_('wide', 0, 500), call_('thin', 600, 601), call_('end', 999, 1000)]);
    const view = makeView(model, 1000), win = { x0: 0, x1: 1000 };
    const notes = list => ({ byNode: notesByNode(list), dark: false });
    const icons = list => [...drawPlot(model, view, win, palette(false), null, null, null, notes(list)).matchAll(/data-note="([^"]+)"[^>]*translate\(([\d.]+),/g)].map(m => [m[1], +m[2]]);

    it('line up from the left of the bar', () => {
        const found = icons([{ id: 'a', anchor_id: 'wide', text: 'x', tint: 'red' }, { id: 'b', anchor_id: 'wide', text: '', tint: 'blue' }]);
        expect(found.map(f => f[0])).toEqual(['a', 'b']);
        expect(found[0][1]).toBeCloseTo(view.x(0) + 1, 1);
        expect(found[1][1] - found[0][1]).toBeCloseTo(11, 1);
    });

    it('are left out of a bar that is too narrow, and beyond those that fit', () => {
        expect(view.x(601) - view.x(600)).toBeLessThan(NOTE_MIN_W);
        expect(icons([{ id: 'a', anchor_id: 'thin', text: '', tint: 'red' }])).toEqual([]);
        const many = Array.from({ length: 80 }, (_, i) => ({ id: 'n' + i, anchor_id: 'wide', text: '', tint: 'red' }));
        const found = icons(many);
        expect(found.length).toBeLessThan(80);
        expect(found.at(-1)[1] + 9).toBeLessThanOrEqual(view.x(500));
    });
});

describe('the notes of the views', () => {
    it('follow the changes, and say so', () => {
        const provider = new TraceDataProvider({ fetchGraph: async () => ({ nodes: [], edges: [] }) });
        let told = 0;
        provider.on('notes', () => told++);
        provider.noteAdded({ id: 'a', anchor_id: 'n', text: '', tint: 'neutral' });
        provider.noteChanged('a', { tint: 'red' });
        expect(provider.notes).toMatchObject([{ id: 'a', tint: 'red' }]);
        provider.noteChanged('a', null);
        expect(provider.notes).toEqual([]);
        expect(told).toBe(3);
    });
});
