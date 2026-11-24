// timeline/memory.js — the memory plot of the timeline: readings, axis and series of the profile (backend/memory.js) over the Gantt chart's time. Pure: no DOM.
'use strict';

const UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];

/** A number of bytes as '512 B', '3.4 MiB' or '1.2 GiB'. */
export function formatBytes(bytes) {
    let value = Math.abs(bytes), unit = 0;
    while (value >= 1024 && unit < UNITS.length - 1) { value /= 1024; unit++; }
    const text = unit === 0 ? String(Math.round(value)) : String(Number(value.toFixed(value >= 100 ? 0 : value >= 10 ? 1 : 2)));
    return (bytes < 0 ? '-' : '') + text + ' ' + UNITS[unit];
}

/** The bytes held at time `t` of the trace: what the last event up to it left; 0 before the first. */
export function memoryAt(memory, t) {
    const points = memory ? memory.points : [];
    let lo = 0, hi = points.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid][0] <= t) lo = mid + 1; else hi = mid; }
    return lo === 0 ? 0 : points[lo - 1][1];
}

/** The steps over [range.minT, range.maxT]: [[time, bytes]], from the start to the end, the level held between. */
export function memorySeries(memory, range) {
    if (!memory) return [];
    const series = [[range.minT, memoryAt(memory, range.minT)]];
    for (const [t, bytes] of memory.points) if (t > range.minT && t <= range.maxT) series.push([t, bytes]);
    series.push([range.maxT, memoryAt(memory, range.maxT)]);
    return series;
}

/** The highest level in the range, which the plot fits. */
export function memoryMax(series) {
    return series.reduce((m, [, bytes]) => Math.max(m, bytes), 0);
}

/** A round step of about `target` bytes: 1, 2 or 5 times a power of 2 (KiB, MiB, GiB). */
function niceBytes(target) {
    if (target <= 0) return 1;
    let unit = 1;
    while (unit * 1024 <= target) unit *= 1024;
    for (const m of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1024]) if (m * unit >= target) return m * unit;
    return 1024 * unit;
}

/** How far over the highest level the top of the axis is. */
const AXIS_MARGIN = 1.1;

/** The axis: the top (a little over the highest level, not a round number) and gridlines [{ bytes, label }] at round steps from 0, about `count` of them under the top. */
export function memoryAxis(maxBytes, count = 3) {
    if (!(maxBytes > 0)) return { top: 1, ticks: [{ bytes: 0, label: '0 B' }] };
    const top = maxBytes * AXIS_MARGIN, step = niceBytes(top / count), ticks = [];
    for (let bytes = 0; bytes <= top; bytes += step) ticks.push({ bytes, label: formatBytes(bytes) });
    return { top, ticks };
}

/** The containers holding memory at `t`, the biggest first. */
export function liveAt(memory, t, limit = 5) {
    if (!memory) return { containers: [], more: 0 };
    const live = memory.containers.filter(c => c.t0 <= t && (c.t1 === null || c.t1 > t) && c.bytes > 0).sort((a, b) => b.bytes - a.bytes);
    return { containers: live.slice(0, limit), more: Math.max(0, live.length - limit) };
}

/** The reading at `t` (µs): the level and the containers holding most of it. `start`, the first event's time, is what the readings count from. */
export function memoryReading(memory, t, start, fmt) {
    const total = memoryAt(memory, t), { containers, more } = liveAt(memory, t);
    const lines = [`+${fmt(t - start)}`, `${formatBytes(total)} held${memory.mocked ? ' (estimated)' : ''}`];
    for (const c of containers) lines.push(`  ${formatBytes(c.bytes)}  ${c.label}${c.type ? ' (' + c.type + ')' : ''}`);
    if (more) lines.push(`  and ${more} more`);
    return lines.join('\n');
}

/**
 * The containers holding memory at `t` as the tree of a treemap (TreemapView.js): the program at the root, a group for each allocation region, a leaf for each container by size.
 * `age` of a leaf: its life so far as a share of the time since `start`, the first event's time (0: just allocated). Null when no memory is held.
 */
export function snapshotTree(memory, t, start) {
    if (!memory) return null;
    const live = memory.containers.filter(c => c.t0 <= t && (c.t1 === null || c.t1 > t) && c.bytes > 0);
    if (!live.length) return null;
    const span = Math.max(t - start, 1), groups = new Map();
    for (const c of live) {
        const name = c.region || '(no region)';
        if (!groups.has(name)) groups.set(name, []);
        groups.get(name).push({ kind: 'item', id: 'container:' + c.id, label: c.label, value: c.bytes,
                                data: { ...c, type: 'container', elementType: c.type, age: Math.min(1, Math.max(0, (t - c.t0) / span)), at: t, start } });
    }
    const kids = [...groups].map(([name, items]) => {
        items.sort((a, b) => b.value - a.value);
        return { kind: 'group', id: 'group:' + name, label: name, value: items.reduce((s, i) => s + i.value, 0), children: items };
    }).sort((a, b) => b.value - a.value);
    const total = kids.reduce((s, k) => s + k.value, 0);
    return { root: { kind: 'root', id: 'root', label: 'Memory', value: total, children: kids }, start, end: t };
}

