// treemap_model.js — the region nesting of the timeline items as a tree of times, for the Treemap and Circle Packing views. No DOM, no d3.
'use strict';
import { callCategory } from './categories.js';

// which of the items that run at the same time has it: the most specific work first, then what it can be a part of
const rankOf = d => d.type === 'communication' || d.type === 'transfer' ? 0
    : d.type === 'skeleton_call' ? 1 : d.type === 'compile' ? 2 : d.type === 'external' ? 4 : 3;

const intervalsOf = d => d.type === 'region'
    ? (d.region_intervals && d.region_intervals.length ? d.region_intervals : [[d.region_start, d.region_end]])
    : (d.intervals && d.intervals.length ? d.intervals : [[d.start, d.end]]);

/**
 * Shares `start` to `end` among nodes, each instant counted once: to the running items of the first rank, in equal parts, else as untraced time of
 * the innermost running region (null: the program).
 * @returns {{ items: Map<object, number>, untraced: Map<string|null, number> }}  by the data of an item, and by the id of a region
 */
export function shareTime(nodes, start, end) {
    const changes = [];
    for (const d of nodes)
        for (const [a, b] of intervalsOf(d))
            if (b > a) changes.push([a, 1, d], [b, -1, d]);
    changes.sort((x, y) => x[0] - y[0]);
    const running = [0, 1, 2, 3, 4].map(() => new Map()), regions = new Map();   // data -> how many of its intervals run
    const items = new Map(), untraced = new Map();
    const add = (map, key, value) => map.set(key, (map.get(key) ?? 0) + value);
    const give = length => {
        const active = running.find(set => set.size);
        if (active) { for (const d of active.keys()) add(items, d, length / active.size); return; }
        let inner = null;
        for (const d of regions.keys())
            if (!inner || (d.region_depth ?? 0) >= (inner.region_depth ?? 0)) inner = d;
        add(untraced, inner ? inner.id : null, length);
    };
    let at = start;
    for (const [time, step, d] of changes) {
        if (time > at) { give(time - at); at = time; }
        const set = d.type === 'region' ? regions : running[rankOf(d)];
        const count = (set.get(d) ?? 0) + step;
        if (count > 0) set.set(d, count); else set.delete(d);
    }
    if (end > at) give(end - at);
    return { items, untraced };
}

/**
 * One node per region and per item with a value. A time is a share of the program's (shareTime): the leaves add up to the span of the trace, a region to
 * what its contents and its untraced time, an `other` leaf, got. With `options.measure` (or `untraced: false`) there is no untraced part; a leaf then has
 * the measure's value, a region the sum of its leaves, and a leaf without a positive value is left out.
 * @param {Array<{data: object}>} timelineNodes  from the backend; `parent` is the id of the enclosing region
 * @param {{ measure?: (data: object) => number, untraced?: boolean, group?: (data: object) => string }} [options]  `group`: a 'group' node for each name, by size, instead of the regions
 * @returns {{ root: object, start: number, end: number } | null}  null without timed nodes. A node is
 *   { kind: 'root'|'region'|'group'|'item'|'other', id, label, value, data?, children? }
 */
export function buildTimeTree(timelineNodes, options = {}) {
    const measure = options.measure, exact = !measure && options.untraced !== false;
    const nodes = timelineNodes.map(n => n.data);
    const isRegion = d => d.type === 'region';
    // an aggregated node's `start` and `end` are those of its first iteration: the first and last time are over all its intervals
    const extent = d => {
        const intervals = isRegion(d) ? d.region_intervals : d.intervals;
        if (!intervals || !intervals.length) return isRegion(d) ? [d.region_start, d.region_end] : [d.start, d.end];
        return [Math.min(...intervals.map(i => i[0])), Math.max(...intervals.map(i => i[1]))];
    };
    const timed = nodes.filter(d => { const [s, e] = extent(d); return s != null && e != null; });
    if (!timed.length) return null;

    const start = Math.min(...timed.map(d => extent(d)[0])), end = Math.max(...timed.map(d => extent(d)[1]));

    const shares = measure ? null : shareTime(timed, start, end);
    const valueOf = d => measure ? measure(d) : shares.items.get(d) ?? 0;
    const program = value => ({ kind: 'root', id: 'root', label: 'program', value, ...(shares ? { exclusive: true } : {}) });

    if (options.group) {
        const groups = new Map();
        for (const d of timed) {
            if (isRegion(d)) continue;
            const value = valueOf(d);
            if (!(value > 0)) continue;
            const name = options.group(d);
            if (!groups.has(name)) groups.set(name, []);
            groups.get(name).push({ kind: 'item', id: d.id, label: d.label, value, data: d });
        }
        const kids = [...groups].map(([name, items]) => ({ kind: 'group', id: 'group:' + name, label: name, value: items.reduce((t, i) => t + i.value, 0), children: items }))
            .sort((a, b) => b.value - a.value);
        const sum = kids.reduce((t, k) => t + k.value, 0);
        const rest = exact ? [...shares.untraced.values()].reduce((t, v) => t + v, 0) : 0;
        if (rest > 0) kids.push({ kind: 'other', id: 'root:other', label: 'untraced', value: rest });
        return { root: { ...program(sum + rest), children: kids }, start, end };
    }

    const ids = new Set(nodes.filter(isRegion).map(d => d.id));
    const children = new Map();
    for (const d of timed) {
        const key = ids.has(d.parent) ? d.parent : null;
        if (!children.has(key)) children.set(key, []);
        children.get(key).push(d);
    }

    const build = (kind, d) => {
        const kids = [];
        for (const c of children.get(d ? d.id : null) ?? []) {
            if (isRegion(c)) {
                kids.push(build('region', c));
            } else {
                const value = valueOf(c);
                if (value > 0) kids.push({ kind: 'item', id: c.id, label: c.label, value, data: c });
            }
        }
        const sum = kids.reduce((s, k) => s + k.value, 0);
        const rest = exact ? shares.untraced.get(d ? d.id : null) ?? 0 : 0;
        // a region that is collapsed in the graph has its contents marked hidden (backend/graph.js): its untraced time is of them
        const folded = kids.some(k => k.data?.hidden);
        if (rest > 0) kids.push({ kind: 'other', id: (d ? d.id : 'root') + ':other', label: 'untraced', value: rest, ...(folded ? { hidden: true } : {}) });
        if (!d) return { ...program(sum + rest), children: kids };
        return { kind, id: d.id, label: d.label, value: sum + rest, data: d, children: kids };
    };

    return { root: build('root', null), start, end };
}

/** The values of the `graph-mode` setting that draw the time tree instead of the graph. */
export const HIERARCHY_MODES = ['treemap', 'circle-packing'];
export const isHierarchyMode = mode => HIERARCHY_MODES.includes(mode);
/** Modes without a Cytoscape graph: the two above, and 'none' (the timeline alone). */
export const isDagless = mode => mode === 'none' || isHierarchyMode(mode);

/** The nodes from the root to the node `id`, or null if it is not in the tree. */
export function pathTo(root, id) {
    if (root.id === id) return [root];
    for (const c of root.children ?? []) {
        const p = pathTo(c, id);
        if (p) return [root, ...p];
    }
    return null;
}

/**
 * The region that one dive step from `focus` goes to, toward `selected`: the next region on the way, or the selected region itself. Null if none (the selection is not
 * below the focus, or the next node is not a region).
 */
export function diveTarget(root, focus, selected) {
    const path = pathTo(root, selected);
    const at = path ? path.findIndex(n => n.id === focus) : -1;
    const next = at >= 0 ? path[at + 1] : null;
    return next && (next.kind === 'region' || next.kind === 'group') ? next : null;
}

/**
 * The region that highlighting `ids` re-roots the Treemap to, or null: for one region node, that region; for several (the iterations of an
 * aggregated region), the deepest region that holds them all, or the program. Null if none is a region of the tree.
 */
export function regionTarget(root, ids) {
    const paths = ids.map(id => pathTo(root, id)).filter(Boolean);
    if (!paths.some(p => p[p.length - 1].kind === 'region')) return null;
    if (paths.length === 1) return paths[0][paths[0].length - 1];
    const common = [];
    for (let i = 0; paths.every(p => p[i] && p[i].id === paths[0][i].id); i++) common.push(paths[0][i]);
    return common.reverse().find(n => n.kind === 'region' || n.kind === 'root') ?? null;
}

/** What the rows under a leaf's name can say, in order (the settings `label-value`, `label-kind`, `label-place`). */
export const SECONDARY_LABELS = ['value', 'kind', 'place'];

/**
 * The row of kind `mode` under the name of `d`: the area's value (`valueText`, with the iteration count if aggregated), the pattern and backend (or the node kind), or the file
 * and line. Empty if none.
 */
export function secondaryText(mode, d, valueText) {
    switch (mode) {
        case 'value': return valueText + (d.iteration_count > 1 ? ` \u00d7${d.iteration_count}` : '');
        case 'kind':
            if (d.type === 'skeleton_call') return [d.pattern, d.backend].filter(Boolean).join(' \u00b7 ');
            return [callCategory(d) || d.type, d.type === 'transfer' ? d.direction : null].filter(Boolean).join(' \u00b7 ');
        case 'place': return d.file && d.line != null && d.line !== -1 ? d.file.split('/').pop().split('\\').pop() + ':' + d.line : '';
        default: return '';
    }
}

/**
 * The pan and zoom that show a circle of the packing with its surroundings; null if it is in view and large enough. A region is fitted to the view. A leaf is shown with its region
 * (`circle.parent`) fitted, but at least `minSize` px across (which can cut the region off) and at most 1/`share` of the shorter side; a zoom in between is kept and only the pan
 * changes. `view` is { x, y, k }: screen = k * layout + (x, y).
 * @param {{ x: number, y: number, r: number, region?: boolean, parent?: { r: number } | null }} circle  in the layout
 * @param {{ w: number, h: number, x?: number, y?: number }} size  of the view; { x, y } is its corner if it is a part of the plot
 * @param {{ x: number, y: number, k: number }} view
 * @param {{ share?: number, minSize?: number, margin?: number, least?: number, range?: [number, number] }} [options]
 */
export function viewToShow(circle, size, view, { share = 5, minSize = 28, margin = 16, least = 8, range = [0.5, 200] } = {}) {
    const sx = circle.x * view.k + view.x, sy = circle.y * view.k + view.y, sr = circle.r * view.k;
    const x0 = size.x || 0, y0 = size.y || 0;
    const inView = sx - sr >= x0 + margin && sx + sr <= x0 + size.w - margin && sy - sr >= y0 + margin && sy + sr <= y0 + size.h - margin;
    if (inView && sr >= least) return null;
    const side = Math.min(size.w, size.h), clamp = k => Math.max(range[0], Math.min(range[1], k));
    let k;
    if (circle.region) k = clamp(0.9 * side / (2 * circle.r));
    else {
        const kMin = minSize / (2 * circle.r), kMax = side / share / (2 * circle.r);
        const around = circle.parent ? 0.9 * side / (2 * circle.parent.r) : kMax;
        k = view.k >= kMin && view.k <= kMax ? view.k : clamp(Math.min(Math.max(around, kMin), kMax));
    }
    return { k, x: x0 + size.w / 2 - k * circle.x, y: y0 + size.h / 2 - k * circle.y };
}

/** What the items can be grouped by (the setting `group-by`), region first. */
export const GROUPINGS = ['region', 'pattern', 'backend', 'file'];

/**
 * The group of an item for the grouping `mode`; null for region. By pattern: the category of Color by pattern. By backend: the backend of a call, else the node kind. By file:
 * the source file.
 */
export function groupOf(mode) {
    switch (mode) {
        case 'pattern': return d => callCategory(d) || d.type;
        case 'backend': return d => d.type === 'skeleton_call' ? (d.backend || 'CPU') : (callCategory(d) || d.type);
        case 'file': return d => d.file ? d.file.split('/').pop().split('\\').pop() : '(no source)';
        default: return null;
    }
}

/** The ids of the nodes that a tree shows (its items and regions): the source panes have badges for these. */
export function shownIds(root) {
    const ids = new Set();
    const walk = n => { if (n.kind === 'item' || n.kind === 'region') ids.add(n.id); (n.children || []).forEach(walk); };
    walk(root);
    return ids;
}

/**
 * The time span of a node, [start, end] in the trace file's time, or null. The program: the span of the trace. A region: its intervals. A group or any other node: the intervals of
 * the items under it.
 * @param {object} node
 * @param {{ start: number, end: number }} model  from buildTimeTree
 */
export function timeSpanOf(node, model) {
    if (node.kind === 'root') return Number.isFinite(model.start) && Number.isFinite(model.end) ? [model.start, model.end] : null;
    let lo = Infinity, hi = -Infinity;
    const see = (a, b) => { if (Number.isFinite(a) && Number.isFinite(b)) { lo = Math.min(lo, a); hi = Math.max(hi, b); } };
    const of = n => {
        const d = n.data;
        if (n.kind === 'region' && d) { (d.region_intervals && d.region_intervals.length ? d.region_intervals : [[d.region_start, d.region_end]]).forEach(([a, b]) => see(a, b)); return; }
        if (n.kind === 'item' && d) { (d.intervals && d.intervals.length ? d.intervals : [[d.start, d.end]]).forEach(([a, b]) => see(a, b)); return; }
        (n.children || []).forEach(of);
    };
    of(node);
    return lo <= hi ? [lo, hi] : null;
}

