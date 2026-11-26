// timeline/memory.js — the memory plot of the timeline: readings, axis and series of the profile (backend/memory.js) over the Gantt chart's time. Pure: no DOM.
'use strict';

import { isTemporary } from '../backend/memory.js';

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

/** ' of 16 GiB (2.5%)' for a memory of a known size, else nothing. */
export function ofCapacity(bytes, capacity) {
    if (!(capacity > 0)) return '';
    const share = bytes / capacity * 100;
    return ` of ${formatBytes(capacity)} (${share > 0 && share < 0.1 ? '<0.1' : Number(share.toFixed(1))}%)`;
}

/** The coherency state at `t` of a copy of a container (its `states`); null where it is not known. */
export function stateAt(copy, t) {
    if (!copy.states) return null;
    let state = 'invalid';
    for (const [time, next] of copy.states) { if (time > t) break; state = next; }
    return state;
}

/** A line for each of the containers holding most of the memory at `t`. */
function containerLines(memory, t) {
    const { containers, more } = liveAt(memory, t);
    const lines = containers.map(c => {
        const state = stateAt(c, t);
        return `  ${formatBytes(c.bytes)}  ${c.label}${c.type ? ' (' + c.type + ')' : ''}${state ? ', ' + state : ''}`;
    });
    return more ? [...lines, `  and ${more} more`] : lines;
}

const held = (memory, t, capacity) => `${formatBytes(memoryAt(memory, t))} held${ofCapacity(memoryAt(memory, t), capacity)}${memory.mocked ? ' (estimated)' : ''}`;

/** The reading at `t` (µs): the level and the containers holding most of it. `start`, the first event's time, is what the readings count from. */
export function memoryReading(memory, t, start, fmt) {
    return [`+${fmt(t - start)}`, held(memory, t, null), ...containerLines(memory, t)].join('\n');
}

/** The reading of several memories, `plots` [{ key, name, capacity, memory }]: the level of each, and the containers of the one with the key `focus`. */
export function memoryReadings(plots, focus, t, start, fmt) {
    const lines = plots.filter(p => p.memory).flatMap(({ key, name, capacity, memory }) =>
        key === focus ? [`${name}: ${held(memory, t, capacity)}`, ...containerLines(memory, t)] : [`${name}: ${held(memory, t, null)}`]);
    return [`+${fmt(t - start)}`, ...lines].join('\n');
}

/**
 * Treemap tree of the memory at `t` in `spaces` [{ key, name, memory }], host first: a group per memory in use, a leaf per allocation, sized in
 * bytes, ordered by first allocation with SkePU temporaries last. A leaf: `object` (the copied container, if any), `state`, and `range`
 * [first, past the last] for a part. Null when nothing is held.
 */
export function spacesTree(spaces, t, start) {
    const first = new Map();
    for (const c of spaces[0]?.memory?.containers ?? []) first.set(c.id, Math.min(c.t0, first.get(c.id) ?? Infinity));
    const groups = spaces.map(({ key, name, memory }, nth) => {
        const items = (memory?.containers ?? []).filter(c => c.t0 <= t && (c.t1 === null || c.t1 > t) && c.bytes > 0).map(c => {
            const object = nth ? c.object : c.id;
            const partial = c.whole != null && !(c.offset === 0 && c.count >= c.whole);
            return { kind: 'item', id: `${key}:${c.id}`, label: c.label, value: c.bytes,
                     data: { ...c, type: 'container', elementType: c.type, space: key, object, state: stateAt(c, t), temporary: isTemporary(c.label),
                             range: partial ? [c.offset, c.offset + c.count] : null, at: t, start } };
        });
        const order = ({ data: d }) => [d.temporary ? 1 : 0, first.get(d.object) ?? Infinity, d.object ?? Infinity, d.offset ?? 0, d.t0];
        items.sort((a, b) => { const x = order(a), y = order(b), i = x.findIndex((v, k) => v !== y[k]); return i < 0 ? 0 : x[i] - y[i]; });
        return { kind: 'group', id: 'space:' + key, label: name, value: items.reduce((s, i) => s + i.value, 0), children: items };
    }).filter(g => g.children.length);
    if (!groups.length) return null;
    return { root: { kind: 'root', id: 'root', label: 'Memory', value: groups.reduce((s, g) => s + g.value, 0), children: groups }, start, end: t };
}

