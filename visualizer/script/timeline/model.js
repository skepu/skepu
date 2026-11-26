// timeline/model.js — what the timeline shows, as rows and items, apart from how it is drawn. Pure: no DOM.
//
// The timeline nodes of a trace (`timeline_nodes` of TraceDataProvider) become
//   rows:  { kind, label, y, h, shade, rank?, toggle?, lanes? }, top to bottom (the rows of layout.js)
//   items: { idx, row, style, shape, id, iter, rank, t0, t1, spans, fill, depth, label, hidden, src, lane? }
// A row that is high enough has `lanes` sub-rows for bars that overlap, and `lane` is that of a bar in it (stackRows).
// `spans` are the filled parts of a bar ({ t0, t1, light }; light: waiting and communication); t0 and t1 are their extent.
// `fill` is a colour from the data; the others follow from `style` and the palette (style.js).
// Items are sorted by time in every row, for `forEachItemIn`.
'use strict';

import { rankCount, layoutRows, rankSegments, segmentExtent, collectiveParts, commSegments } from './layout.js';
import { METRICS, CORE_COLORS, COHERENCY_COLORS, MARKERS } from './style.js';
import { memorySeries, memoryMax, memoryAxis } from './memory.js';
import { overlapDepth, assignLanes } from './lanes.js';
import { formatDuration as fmt } from './axis.js';

const timed = n => n.data.start != null && n.data.end != null;
const intervalsOf = d => d.intervals || [[d.start, d.end]];
const regionIntervalsOf = d => (d.region_intervals && d.region_intervals.length) ? d.region_intervals : [[d.region_start, d.region_end]];
const suffix = (iter, total) => total > 1 ? ' ' + (iter + 1) : '';

/** The times of a marker node: one for each iteration of an aggregated node. */
const timestampsOf = d => d.timestamps && d.timestamps.length ? d.timestamps : [d.timestamp];

/**
 * The model of the timeline nodes, or null if there is nothing timed to show.
 * options.colorOf(data): the fill of a call, transfer, snapshot or collective (null: its row's colour). options.commExpanded: a row for every rank in the collectives.
 * The forwardings of random streams, which the host does, are in the CPU row (of rank 0).
 * options.view: 'gantt' (default), 'memory' (the plot of options.memory, backend/memory.js, alone) or 'both' (the chart with the plot in a short row below it).
 * options.threads: { runs: [[thread, start, end, cpu]], info: { threads, cpus, sampling }, mode: 'by-thread' | 'by-core', open }: the runs of the threads
 * (SKEPU_TRACE_THREADS), as thin rows after the events: a row for each thread, or for each CPU.
 * options.devices: the memory of the devices (backend/memory.js, deviceMemory), a series for each in the plot of the host.
 * options.coherency: { containers (backend/memory.js, coherency), names: { device key: name }, open (null: open if there are few) }: after the threads,
 * thin rows for each container, for the host and each device that has had it.
 */
export function buildTimeline(nodes, { colorOf = () => null, commExpanded = false, threads = null, view = 'gantt', memory = null, devices = [], coherency = null } = {}) {
    const calls     = nodes.filter(n => timed(n) && (n.data.type === 'skeleton_call' || n.data.type === 'external'));
    const transfers = nodes.filter(n => n.data.type === 'transfer' && timed(n));
    const snapshots = nodes.filter(n => n.data.type === 'snapshot' && timed(n));   // without start and end it is a marker
    const builds    = nodes.filter(n => n.data.type === 'compile' && timed(n));
    const forwards  = nodes.filter(n => n.data.type === 'forward' && timed(n));
    const comms     = nodes.filter(n => n.data.type === 'communication' && timed(n));
    const markers   = nodes.filter(n => n.data.timestamp != null && ['allocation', 'deallocation', 'snapshot', 'sync'].includes(n.data.type) && !(n.data.type === 'snapshot' && timed(n)));
    const regions   = nodes.filter(n => n.data.type === 'region' && n.data.region_start != null && n.data.region_end != null);
    if (!calls.length && !markers.length && !regions.length && !snapshots.length) return null;

    // ── the time ──────────────────────────────────────────────────────────────
    let minT = Infinity, maxT = -Infinity;
    const see = (a, b = a) => { minT = Math.min(minT, a); maxT = Math.max(maxT, b); };
    for (const group of [calls, forwards, transfers, snapshots, builds, comms]) for (const n of group) for (const iv of intervalsOf(n.data)) see(iv[0], iv[1]);
    for (const n of markers) for (const t of timestampsOf(n.data)) see(t);
    for (const n of regions) for (const iv of regionIntervalsOf(n.data)) see(iv[0], iv[1]);
    // what the other ranks did can be outside the interval of rank 0
    const extent = segmentExtent(calls);
    if (extent) see(extent[0], extent[1]);
    for (const n of comms) for (const s of n.data.rank_summaries || []) if (s && s.interval) see(s.interval.start, s.interval.end);
    // the trace starts at its first event: thread runs before it (the sampler starts with the process) are not part of it
    if (threads && threads.runs && Number.isFinite(minT))
        threads = { ...threads, runs: threads.runs.filter(r => r[2] > minT).map(r => r[1] < minT ? [r[0], minT, r[2], r[3]] : r) };
    const showThreads = !!(threads && threads.runs && threads.runs.length && threads.mode !== 'off');
    if (showThreads) for (const r of threads.runs) see(r[1], r[2]);
    const range = { minT, maxT, span: Math.max(maxT - minT, 1) };
    if (view === 'memory') return memoryModel(range, memory, devices);

    // ── the rows ──────────────────────────────────────────────────────────────
    const ranks = rankCount(calls);   // 0: not an MPI program, the rows are those of one process
    const backends = [...new Set([...calls.map(n => n.data.backend || 'CPU'), ...(forwards.length ? ['CPU'] : [])])].sort();
    const { rowH, headerH, axisH } = METRICS;
    const rankComm = ranks > 0 && comms.length > 0 && commExpanded;
    const L = layoutRows({ ranks, backends, regionH: regions.length ? rowH : 0, rowH, headerH,
        transferH: transfers.length ? rowH : 0, snapshotH: snapshots.length ? rowH : 0, compileH: builds.length ? rowH : 0, commH: comms.length ? rowH : 0,
        eventH: markers.length ? rowH : 0, axisH, rankComm });

    const rows = [];
    const addRow = (kind, label, y, h, shade, extra) => rows.push({ kind, label, y, h, shade, ...extra }) - 1;
    const rowOf = { regions: -1, forwards: -1, transfers: -1, snapshots: -1, builds: -1, comm: -1, events: -1, backend: new Map(), rankComm: new Map() };
    if (regions.length) rowOf.regions = addRow('regions', 'Regions', 0, rowH, 'rowA');
    for (const g of L.groups) {
        if (g.headerH > 0) addRow('rank', 'Rank ' + g.rank, g.headerY, g.headerH, 'rowRank', { rank: g.rank });
        backends.forEach((b, i) => rowOf.backend.set(`${g.rank}/${b}`, addRow('backend', b, g.rowY[b], rowH, i % 2 ? 'rowOdd' : 'rowEven', { rank: g.rank })));
        if (g.commY != null) rowOf.rankComm.set(g.rank, addRow('rank-comm', 'MPI', g.commY, rowH, 'rowComm', { rank: g.rank }));
    }
    if (forwards.length)  rowOf.forwards  = rowOf.backend.get(`${ranks > 0 ? 0 : null}/CPU`);
    if (transfers.length) rowOf.transfers = addRow('transfers', 'Transfers', L.transferY, rowH, 'rowTransfer');
    if (snapshots.length) rowOf.snapshots = addRow('snapshots', 'Snapshots', L.snapshotY, rowH, 'rowSnapshot');
    if (builds.length)    rowOf.builds    = addRow('builds', 'Builds', L.compileY, rowH, 'rowBuild');
    if (comms.length)     rowOf.comm      = addRow('comm', 'Comm.', L.commY, rowH, 'rowComm', ranks > 0 ? { toggle: rankComm ? 'open' : 'closed' } : {});
    if (markers.length)   rowOf.events    = addRow('events', 'Events', L.eventY, rowH, 'rowEvent');
    const strips = showThreads ? threadStrips(threads, L.axisY, rows) : null;
    const states = coherency && coherency.containers.length ? coherencyStrips(coherency, strips ? strips.end : L.axisY, rows, range) : null;

    // ── the items ─────────────────────────────────────────────────────────────
    const items = [];
    const add = it => { it.idx = items.length; it.t0 = Math.min(...it.spans.map(s => s.t0)); it.t1 = Math.max(...it.spans.map(s => s.t1)); items.push(it); return it; };
    const bar = (row, style, d, iter, total, spans, extra) =>
        add({ row, style, shape: 'bar', id: d.id, iter, rank: null, spans, fill: null, depth: 0, hidden: !!d.hidden,
              label: d.label + suffix(iter, total), ...extra });
    const whole = (t0, t1) => [{ t0, t1, light: false }];

    for (const n of regions) {
        const d = n.data, depth = d.region_depth !== undefined ? d.region_depth : (d.nesting_level || 0);
        regionIntervalsOf(d).forEach((iv, i) => bar(rowOf.regions, 'region', d, i, 1, whole(iv[0], iv[1]), { depth, label: d.label, src: { d, iv } }));
    }

    for (const n of calls) {
        const d = n.data, backend = d.backend || 'CPU', fill = colorOf(d), ivs = intervalsOf(d);
        ivs.forEach((iv, i) => {
            const segs = ranks > 0 ? rankSegments((d.rank_datas || [])[i]) : [];
            const list = segs.length ? segs : [{ rank: 0, start: iv[0], end: iv[1], workStart: null, workEnd: null, plain: true }];
            for (const s of list) {
                const spans = s.plain ? whole(s.start, s.end) : [{ t0: s.start, t1: s.end, light: true }];
                if (!s.plain && s.workStart != null) spans.push({ t0: s.workStart, t1: s.workEnd, light: false });
                bar(rowOf.backend.get(`${ranks > 0 ? s.rank : null}/${backend}`), 'call', d, i, ivs.length, spans,
                    { fill, rank: ranks > 0 ? s.rank : null, lightText: ranks > 0 && !s.plain, src: { d, iv, seg: s, total: ivs.length } });
            }
        });
    }

    for (const [group, row, style] of [[forwards, rowOf.forwards, 'forward'], [transfers, rowOf.transfers, 'transfer'], [snapshots, rowOf.snapshots, 'snapshot'], [builds, rowOf.builds, d => d.ok === false ? 'build-failed' : 'build']])
        for (const n of group) {
            const d = n.data, ivs = intervalsOf(d);
            ivs.forEach((iv, i) => {
                // a transfer that the device timed: the light part is the host's call, the solid part the copy
                const copy = d.copies?.[i];
                const spans = copy ? [{ t0: iv[0], t1: iv[1], light: true }, { t0: Math.max(iv[0], copy[0]), t1: Math.min(iv[1], copy[1]), light: false }] : whole(iv[0], iv[1]);
                bar(row, typeof style === 'function' ? style(d) : style, d, i, ivs.length, spans,
                    { fill: style === 'transfer' ? colorOf(d) : style === 'snapshot' ? colorOf(d) || MARKERS.snapshot.fill : null, lightText: !!copy,
                      src: { d, iv, copy, total: ivs.length } });
            });
        }

    for (const n of comms) {
        const d = n.data, ivs = intervalsOf(d);
        ivs.forEach((iv, i) => {
            const summary = (d.rank_summaries || [])[i], parts = collectiveParts(summary);
            // a collective of an MPI program: the light part is the wait for the last rank to arrive, then the exchange
            const spans = parts ? [{ t0: parts.waitStart, t1: parts.waitEnd, light: true }, { t0: parts.exchangeStart, t1: parts.end, light: false }] : whole(iv[0], iv[1]);
            bar(rowOf.comm, 'comm', d, i, ivs.length, spans, { fill: colorOf(d), src: { d, iv, summary: parts ? summary : null, total: ivs.length } });
            if (rankComm)
                commSegments((d.rank_datas || [])[i], summary).forEach(s => {
                    const row = rowOf.rankComm.get(s.rank);
                    if (row == null) return;
                    const spans = s.exchangeStart > s.start ? [{ t0: s.start, t1: s.exchangeStart, light: true }, { t0: s.exchangeStart, t1: s.end, light: false }] : whole(s.start, s.end);
                    bar(row, 'comm', d, i, ivs.length, spans, { rank: s.rank, label: '', fill: colorOf(d), src: { d, iv, rankComm: s, total: ivs.length } });
                });
        });
    }

    for (const n of markers) {
        const d = n.data, times = timestampsOf(d);
        times.forEach((t, i) => add({ row: rowOf.events, style: d.type, shape: 'marker', id: d.id, iter: i, rank: null, spans: [{ t0: t, t1: t, light: false }],
              fill: null, depth: 0, hidden: !!d.hidden, label: d.label, src: { d, t, total: times.length } }));
    }

    for (const group of [strips, states]) if (group) for (const spec of group.items) add({ ...spec, idx: undefined });

    // ── indexes ───────────────────────────────────────────────────────────────
    const byRow = rows.map(() => []);
    const byNode = new Map();
    for (const it of items) {
        byRow[it.row].push(it);
        if (!byNode.has(it.id)) byNode.set(it.id, []);
        byNode.get(it.id).push(it);
    }
    // by start, nested regions after the ones they are in; reach[k]: the latest end of items 0..k
    const reach = byRow.map(list => {
        list.sort((a, b) => a.t0 - b.t0 || a.depth - b.depth);
        let m = -Infinity;
        return list.map(it => (m = Math.max(m, it.t1)));
    });

    rows.forEach((row, r) => { if (LANE_ROWS.has(row.kind)) row.needs = lanesNeeded(row, barsOf(byRow[r])); });

    let count = markers.length;
    for (const group of [calls, forwards, transfers, snapshots, builds, comms]) for (const n of group) count += intervalsOf(n.data).length;
    for (const n of regions) count += regionIntervalsOf(n.data).length;

    let rowsHeight = states ? states.end : strips ? strips.end : L.axisY;
    const model = { range, ranks, rows, rowsHeight, height: 0, naturalHeight: 0, items, byRow, reach, byNode, count, rankComm };
    if (view === 'both') {   // the memory plots, short, in rows below the rest; the axis is the one of the chart
        model.view = 'both';
        addPlots(model, memory, devices, rowsHeight, devices.length ? METRICS.memorySharedH : METRICS.memorySquishH, true);
        byRow.push([]); reach.push([]);
        rowsHeight += model.memoryRow.h;
    }
    model.rowsHeight = rowsHeight;
    model.height = model.naturalHeight = rowsHeight + axisH;
    return model;
}

/** The memory view's model: the row of the plot, which is what it draws. */
function memoryModel(range, memory, devices) {
    const model = { range, ranks: 0, rows: [], items: [], byRow: [], reach: [], byNode: new Map(),
                    count: [memory, ...devices.map(d => d.memory)].reduce((n, m) => n + (m ? m.points.length : 0), 0), rankComm: false, view: 'memory' };
    addPlots(model, memory, devices, 0, METRICS.memoryH, false);
    model.byRow.push([]); model.reach.push([]);
    model.rowsHeight = METRICS.memoryH;
    model.height = model.naturalHeight = model.rowsHeight + METRICS.axisH;
    return model;
}

/**
 * Adds the memory plot to the model, a row of the height `h` at `y`, with a series for the host and one for each device on one axis. `plots`: [{ key, name,
 * title, capacity, memory, memoryRow, series, axis }]; `memory`, `memoryRow`, `series` and `axis` of the model are those of the host.
 */
function addPlots(model, memory, devices, y, h, fixed) {
    const list = [{ key: 'host', name: devices.length ? 'Host' : 'Memory', title: 'Host memory', capacity: null, memory: memory ?? null },
                  ...devices.map(d => ({ key: d.key, name: `${d.backend === 'OpenCL' ? 'CL' : d.backend} ${d.index}`,
                                         title: `${d.backend} device ${d.index}${d.name ? ': ' + d.name : ''}`, capacity: d.capacity, memory: d.memory }))];
    const row = { kind: 'memory', label: 'Memory', y, h, shade: 'rowEven', ...(fixed ? { fixedH: h } : {}) };
    model.rows.push(row);
    model.plots = list.map(plot => ({ ...plot, memoryRow: row, series: memorySeries(plot.memory, model.range) }));
    refreshMemoryAxis(model);
    const [host] = model.plots;
    Object.assign(model, { memory: host.memory, memoryRow: row, series: host.series });
}

/** The axis of the memory plot for the height of its row: fewer steps in a short row. */
function refreshMemoryAxis(model) {
    const most = Math.max(0, ...model.plots.map(plot => memoryMax(plot.series)));
    model.axis = memoryAxis(most, model.plots[0].memoryRow.h < METRICS.memoryShortH ? 2 : 3);
    for (const plot of model.plots) plot.axis = model.axis;
}

// ── Coherency ─────────────────────────────────────────────────────────────────

/** The most containers for which the group is open until it is folded. */
const COHERENCY_OPEN = 8;

/**
 * Coherency rows, added to `rows` from `y`: a header that folds the group, then per container a thin row for the host and each device that has
 * had it. Returns { items: [spec without idx], end: y after the rows }.
 */
export function coherencyStrips({ containers, names = {}, open = null }, y, rows, range) {
    const shown = open ?? containers.length <= COHERENCY_OPEN;
    const addRow = (kind, label, h, shade, extra) => { rows.push({ kind, label, y, h, shade, ...extra }); y += h; return rows.length - 1; };
    addRow('coherency', 'Coherency', METRICS.headerH, 'rowRank', { toggle: shown ? 'open' : 'closed', toggleKind: 'coherency' });
    const items = [];
    if (!shown) return { items, end: y };
    containers.forEach((c, k) => {
        const lanes = [{ where: 'host', segments: c.host }, ...c.devices.map(d => ({ where: names[d.key] ?? d.key, segments: d.segments }))];
        lanes.forEach((lane, i) => {
            const row = addRow('strip', i === 0 ? c.label : '', METRICS.laneH, k % 2 ? 'rowOdd' : 'rowEven', i === 0 ? { labelSpan: lanes.length, labelMax: true } : {});
            for (const s of lane.segments) {
                const t0 = Math.max(s.t0, range.minT), t1 = Math.min(s.t1 ?? range.maxT, range.maxT);
                if (t1 < t0) continue;
                items.push({ row, style: 'coherency', shape: 'bar', id: `coherency:${c.id}`, iter: 0, rank: null, spans: [{ t0, t1, light: false }],
                             fill: COHERENCY_COLORS[s.state], depth: 0, hidden: false, label: '', src: { label: c.label, where: lane.where, state: s.state, t0, t1 } });
            }
        });
    });
    return { items, end: y };
}

// ── The threads ───────────────────────────────────────────────────────────────

/**
 * The rows and the items of the runs of the threads. Rows are added to `rows` from `y` on: a header (it opens and closes the group), then a thin row for each
 * thread (by-thread: the main thread first; a run is the colour of the kind of core that it ran on, and a tick is where the thread moved to another CPU) or
 * each CPU that was used (by-core: the performance cores first; a run is the colour of the thread). Returns { items: [spec without idx], end: y after the rows }.
 */
export function threadStrips(threads, y, rows) {
    const info = threads.info || {}, cpus = new Map((info.cpus || []).map(c => [c.cpu, c]));
    // The number of a core that a person can use: its place among the cores of its kind (the core ids of the system are what its hardware numbers them: 0, 4, 8 ... for
    // the performance cores and 32 ... 39 for the efficiency cores of one CPU), and how many there are. A hybrid CPU has two kinds; the others one.
    const ordinals = new Map();
    for (const kind of new Set((info.cpus || []).map(c => c.type || null))) {
        const ids = [...new Set((info.cpus || []).filter(c => (c.type || null) === kind).map(c => `${c.package ?? 0}:${c.core}`))]
            .sort((a, b) => { const [pa, ca] = a.split(':').map(Number), [pb, cb] = b.split(':').map(Number); return pa - pb || ca - cb; });
        for (const c of info.cpus.filter(c => (c.type || null) === kind)) {
            const siblings = info.cpus.filter(o => (o.type || null) === kind && (o.package ?? 0) === (c.package ?? 0) && o.core === c.core).map(o => o.cpu).sort((a, b) => a - b);
            ordinals.set(c.cpu, { nth: ids.indexOf(`${c.package ?? 0}:${c.core}`) + 1, of: ids.length, thread: siblings.indexOf(c.cpu) + 1, threads: siblings.length });
        }
    }
    const period = (info.sampling && info.sampling.period_us) || 200;
    // the rows by core need the CPU of the runs: a trace made on macOS does not have it (cpu is -1)
    const open = threads.open !== false, byCore = threads.mode === 'by-core' && threads.runs.some(r => r[3] >= 0);
    const kindOf = cpu => (cpus.get(cpu) || {}).type || null;
    const coreColor = cpu => CORE_COLORS[kindOf(cpu)] || CORE_COLORS.other;
    const addRow = (kind, label, h, shade, extra) => { rows.push({ kind, label, y, h, shade, ...extra }); y += h; return rows.length - 1; };
    const mode = byCore ? 'by-core' : 'by-thread';
    addRow('threads', byCore ? 'Cores' : 'Threads', METRICS.headerH, 'rowRank', { toggle: open ? 'open' : 'closed', toggleKind: 'threads', mode });
    const items = [];
    if (!open) return { items, end: y };

    const byThread = new Map();
    for (const r of threads.runs) { if (!byThread.has(r[0])) byThread.set(r[0], []); byThread.get(r[0]).push({ thread: r[0], t0: r[1], t1: r[2], cpu: r[3] }); }
    for (const list of byThread.values()) list.sort((a, b) => a.t0 - b.t0);
    const threadInfo = new Map((info.threads || []).map(t => [t.index, t]));
    const threadName = i => (threadInfo.get(i) || {}).main || i === 0 ? 'main' : 'thread ' + i;

    // the rows: a thread, or a CPU that a thread ran on (performance cores first)
    const rowOf = new Map(), order = [...byThread.keys()].sort((a, b) => a - b);
    // Rows are thinner than a line of text, so a label does not go with every row: a thread has one on every other row (the rest are told by the tooltip of a run),
    // and a core one that is centred on its threads (every other core, where a core has one thread and so one row).
    if (!byCore) order.forEach((t, k) => rowOf.set(t, addRow('strip', t === 0 ? 'main' : (k % 2 === 0 ? 'T' + t : ''), METRICS.stripH, k % 2 ? 'rowOdd' : 'rowEven', { thread: t })));
    else {
        // the CPUs that ran something, by kind of core, then core: the hardware threads of one core (they share its units) are next to each other and have one shade
        const coreKey = c => `${(cpus.get(c) || {}).package ?? 0}:${(cpus.get(c) || {}).core ?? c}`;
        const used = [...new Set(threads.runs.map(r => r[3]))].sort((a, b) => ({ P: 0, E: 2 }[kindOf(a)] ?? 1) - ({ P: 0, E: 2 }[kindOf(b)] ?? 1)
            || ((cpus.get(a) || {}).package ?? 0) - ((cpus.get(b) || {}).package ?? 0) || ((cpus.get(a) || {}).core ?? a) - ((cpus.get(b) || {}).core ?? b) || a - b);
        let shade = -1, last = null, group = null;
        const groups = [];
        used.forEach(c => {
            if (coreKey(c) !== last) { shade++; last = coreKey(c); group = { cpus: [], shade, kind: kindOf(c), nth: (ordinals.get(c) || {}).nth }; groups.push(group); }
            group.cpus.push(c);
        });
        let lone = 0;       // the cores of one row, counted: every other one is labelled
        groups.forEach(g => {
            const labelled = g.cpus.length > 1 || lone++ % 2 === 0;
            g.cpus.forEach((c, i) => rowOf.set(c, addRow('strip', i === 0 && labelled ? `${g.kind || 'core'}${g.nth ?? ''}` : '', METRICS.stripH, g.shade % 2 ? 'rowOdd' : 'rowEven',
                { cpu: c, ...(i === 0 ? { labelSpan: g.cpus.length } : {}) })));
        });
    }

    for (const [thread, list] of byThread) {
        list.forEach((run, k) => {
            const row = rowOf.get(byCore ? run.cpu : thread);
            const cpuInfo = cpus.get(run.cpu) ? { ...cpus.get(run.cpu), ...ordinals.get(run.cpu) } : null;
            items.push({ row, style: 'thread-run', shape: 'bar', id: `thread:${thread}`, iter: 0, rank: null, spans: [{ t0: run.t0, t1: run.t1, light: false }],
                         // the kind of core; by core the main thread has a colour of its own, and a hover follows one thread (draw.js, TimelineView.js)
                         fill: byCore && thread === 0 ? CORE_COLORS.main : coreColor(run.cpu), thread, depth: 0, hidden: false, label: '',
                         src: { run, name: threadName(thread), cpu: cpuInfo, kind: kindOf(run.cpu) } });
            const before = list[k - 1];
            if (before && before.cpu !== run.cpu) {
                const gap = run.t0 - before.t1, moved = gap <= 3 * period;    // went on without a pause: the system moved it
                // by thread: where it moved, in its row. By core: where it arrived (from a move, not from a wait)
                if (!byCore || moved)
                    items.push({ row, style: 'migration', shape: 'tick', id: `thread:${thread}`, iter: 0, rank: null, spans: [{ t0: run.t0, t1: run.t0, light: false }], fill: null, thread, depth: 0,
                                 hidden: false, label: '', moved, src: { thread, name: threadName(thread), from: before.cpu, to: run.cpu, gap, fromKind: kindOf(before.cpu), toKind: kindOf(run.cpu) } });
            }
        });
    }
    return { items, end: y };
}

const isHeader = row => row.kind === 'rank' || row.kind === 'threads' || row.kind === 'coherency';

/**
 * How a row grows with the pane: for the unit `u` it is weight * u high, but between min and max. Null: its height is fixed. The weight of a
 * row of calls and the like is the number of lanes that it needs; that of the regions has a limit.
 */
function growth(row) {
    const M = METRICS;
    if (isHeader(row) || row.kind === 'strip') return null;
    if (row.kind === 'memory') return { weight: M.memoryWeight, min: row.fixedH || M.memoryH, max: M.maxMemoryH };
    const needs = row.needs ?? 1;
    if (row.kind === 'regions') return { weight: Math.min(needs, M.maxRegionsWeight), min: M.rowH, max: Math.max(M.maxRegionsH, needs * M.maxRegionSubRowH) };
    if (row.kind === 'events') return { weight: 1, min: M.rowH, max: M.maxEventsH };
    return { weight: needs, min: M.rowH, max: Math.max(M.maxRowH, needs * M.maxSubRowH) };
}

function rowHeight(row, u) {
    const g = growth(row);
    if (g) return Math.min(g.max, Math.max(g.min, Math.floor(g.weight * u)));
    return isHeader(row) ? METRICS.headerH : row.h;
}

/**
 * Stacks the rows, as high as they are for the unit `u` (growth), and updates the heights of the model. Items name their row, so they need no
 * change.
 */
export function stackRows(model, u) {
    let y = 0;
    for (const row of model.rows) {
        row.y = y;
        row.h = rowHeight(row, u);
        y += row.h;
    }
    model.rowsHeight = y;
    model.height = y + METRICS.axisH;   // naturalHeight is that of the normal row height
    if (model.plots) refreshMemoryAxis(model);
    layLanes(model);
}

const LANE_ROWS = new Set(['regions', 'backend', 'rank-comm', 'transfers', 'snapshots', 'builds', 'comm']);
const barsOf = items => items.filter(item => item.shape === 'bar');
const repeatOf = item => item.src.d.repeat ?? item.src.d.label;

/** The regions of each nesting depth, the outermost first. */
const byDepth = bars => [...new Set(bars.map(b => b.depth))].sort((a, b) => a - b).map(depth => bars.filter(b => b.depth === depth));

/** The lanes in which no bar of the row is over another: the regions of one nesting depth have lanes of their own. */
const lanesNeeded = (row, bars) => row.kind === 'regions' ? Math.max(1, byDepth(bars).reduce((n, level) => n + overlapDepth(level), 0)) : overlapDepth(bars);

/**
 * The lanes of the regions, outer ones above inner ones. Every nesting depth has a lane, the deepest ones sharing the last if there are too
 * few; more lanes than that go to the depths with regions that overlap.
 */
function regionLanes(bars, count) {
    const levels = byDepth(bars), needs = levels.map(overlapDepth), share = levels.map(() => 1);
    for (let spare = count - levels.length; spare > 0; spare--) {
        let most = 0;
        needs.forEach((n, i) => { if (n / share[i] > needs[most] / share[most]) most = i; });
        share[most]++;
    }
    const lane = new Map();
    let first = 0;
    levels.forEach((level, i) => {
        assignLanes(level, share[i], repeatOf).forEach((l, k) => lane.set(level[k], Math.min(first + l, count - 1)));
        first += share[i];
    });
    return bars.map(b => lane.get(b));
}

/** Puts the bars of each row of calls and the like in as many lanes as fit in its height and as it needs. */
function layLanes(model) {
    model.rows.forEach((row, r) => {
        if (!LANE_ROWS.has(row.kind)) return;
        const lanes = Math.max(1, Math.min(row.needs, Math.floor((row.h - 2 * METRICS.barPad) / METRICS.subRowH)));
        if (lanes === (row.lanes ?? 1)) return;
        row.lanes = lanes;
        const bars = barsOf(model.byRow[r]);
        const lane = row.kind === 'regions' ? regionLanes(bars, lanes) : assignLanes(bars, lanes, repeatOf);
        bars.forEach((item, i) => { item.lane = lane[i]; });
    });
}

/** The largest unit (growth) with which the rows fit in `rowsPx` (without the axis); 0 if they do not fit at their least. */
export function fitRowHeight(model, rowsPx) {
    const height = u => model.rows.reduce((h, row) => h + rowHeight(row, u), 0);
    // from this unit on every row is at its largest
    let low = 0, high = Math.max(0, ...model.rows.map(row => { const g = growth(row); return g ? Math.ceil(g.max / g.weight) : 0; }));
    while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        if (height(mid) <= rowsPx) low = mid;
        else high = mid - 1;
    }
    return low;
}

/** Calls `fn(item)` for the items of a row that overlap [t0, t1], in the order they are drawn. */
export function forEachItemIn(model, row, t0, t1, fn) {
    const list = model.byRow[row], reach = model.reach[row];
    let lo = 0, hi = list.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (reach[mid] < t0) lo = mid + 1; else hi = mid; }
    for (let k = lo; k < list.length && list[k].t0 <= t1; k++) if (list[k].t1 >= t0) fn(list[k]);
}

/** The item of a node that is the `iter`-th interval of it, or else the first one it has. */
export function itemOfNode(model, id, iter = 0) {
    const list = model.byNode.get(id);
    return list ? (list.find(it => it.iter === iter) ?? list[0]) : null;
}

export function tooltip(item, model) {
    if (item.style === 'coherency') {
        const { label, where, state, t0, t1 } = item.src;
        return `${label}\n${where}: ${state}\n+${fmt(t0 - model.range.minT)} to +${fmt(t1 - model.range.minT)}`;
    }
    if (item.style === 'thread-run') {
        const { run, name, cpu, kind } = item.src;
        const which = cpu && cpu.nth ? ` ${cpu.nth} of ${cpu.of}${cpu.threads > 1 ? `, thread ${cpu.thread} of ${cpu.threads}` : ''}` : '';      // the place among the cores of its kind, not the id that the system gives the core
        return `${name}\nran ${fmt(run.t1 - run.t0)}${run.cpu < 0 ? '' : ` on CPU ${run.cpu}`}${kind ? ' (' + (kind === 'P' ? 'performance' : 'efficiency') + ' core' + which + ')' : (cpu ? ' (core' + which + ')' : '')}`;
    }
    if (item.style === 'migration') {
        const { name, from, to, gap, fromKind, toKind } = item.src, kinds = fromKind && toKind && fromKind !== toKind ? `, ${fromKind}-core to ${toKind}-core` : '';
        return `${name}\n${item.moved ? 'moved' : 'resumed'} from CPU ${from} to CPU ${to}${kinds}${item.moved ? '' : '\nafter not running for ' + fmt(gap)}`;
    }
    const { d, iv, seg, summary, rankComm, total } = item.src;
    const iterLabel = total > 1 ? ` [${item.iter + 1}/${total}]` : '';
    if (item.shape === 'marker') {
        const what = d.type === 'sync' ? `Synchronization${iterLabel}\n${d.device}: ${d.cause}` : `${d.label}${iterLabel}\n${d.type}`;
        return `${what}\n@+${fmt(item.t0 - model.range.minT)}`;
    }
    switch (item.style) {
        case 'region': return `${d.label}\nRegion [depth ${d.nesting_level || 0}]\n${fmt(iv[1] - iv[0])}`;
        case 'call': {
            let tip = d.label + (d.pattern ? ` [${d.pattern}]` : '') + iterLabel + '\n' + (d.backend || '');
            if (model.ranks > 0) {
                tip += `\nRank ${seg.rank}: ${fmt(seg.end - seg.start)}`;
                if (seg.workStart != null) tip += `, worked ${fmt(seg.workEnd - seg.workStart)}`;
                else if (!seg.plain) tip += ', no work';
                if (!seg.plain) tip += `\n${seg.localElements} elements`;
                if (seg.comm && seg.comm.collectives)
                    tip += `\ncommunication: ${seg.comm.collectives} collective${seg.comm.collectives > 1 ? 's' : ''}, ${seg.comm.bytes_sent + seg.comm.bytes_received} bytes, ${fmt(seg.comm.time_us)}`;
            } else tip += '\n' + fmt(iv[1] - iv[0]);
            return tip;
        }
        case 'forward': return `${d.label}${iterLabel}\n${d.substreams} substream${d.substreams === 1 ? '' : 's'}, ${d.steps} numbers\n${fmt(iv[1] - iv[0])}`;
        case 'transfer': return `${d.label}${iterLabel}\n${d.direction || 'transfer'}\n${fmt(iv[1] - iv[0])}${item.src.copy ? `, copy ${fmt(item.src.copy[1] - item.src.copy[0])}` : ''}`;
        case 'snapshot': return `${d.label}${iterLabel}\nsnapshot\n${fmt(iv[1] - iv[0])}`;
        case 'build': case 'build-failed':
            return `${d.label}${iterLabel}\n${d.device || 'OpenCL'}${d.ok === false ? '\nthe build failed' : ''}\n${fmt(iv[1] - iv[0])}`;
        case 'comm':
            if (rankComm)
                return `${d.label}\nRank ${rankComm.rank}: ${fmt(rankComm.end - rankComm.start)} in it\nwaited for the last to arrive: ${fmt(rankComm.exchangeStart - rankComm.start)}\nsent ${rankComm.bytesSent} bytes, received ${rankComm.bytesReceived}`;
            if (summary)
                return `${d.label}${iterLabel}\n${d.operation || 'communication'}\nall ranks: ${fmt(summary.interval.end - summary.interval.start)}\nwaiting for the last to arrive: ${fmt(summary.max_wait_us)} (rank ${summary.last_arrival_rank})\n${summary.bytes_sent} bytes moved`;
            return `${d.label}${iterLabel}\n${d.operation || 'communication'}\n${fmt(iv[1] - iv[0])}`;
        default: return `${d.label}\n${d.type}`;
    }
}
