// timeline/draw.js — the model of the timeline (model.js) as SVG markup, for a window of the x axis. Pure: strings in, strings out.
//
// A window is drawn in its own coordinates (x = 0 at its left edge), so that the numbers stay small at any zoom; the content is far wider than the window.
'use strict';

import { forEachItemIn } from './model.js';
import { METRICS as M, LIGHT_OPACITY, MARKERS } from './style.js';
import { ticks, niceStep, formatDuration } from './axis.js';
import { formatBytes, memoryMax } from './memory.js';
import { parseColor, contrast } from '../source_highlight.js';
import { NOTE_ICON, noteColors } from '../graph_style.js';

export function esc(s) {
    return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

const num = v => +v.toFixed(2);

/**
 * How the time maps to x, for content of the width `contentW` (px). The bar area is what is left of it after the label column and the end padding.
 * x(t) is the x of the time `t` in the content; timeAt(x) is its inverse, in µs after the start of the trace.
 */
export function makeView(model, contentW) {
    const barW = Math.max(1, contentW - M.labelW - M.endPad);
    const pxPerUs = barW / model.range.span;
    return {
        contentW, barW, pxPerUs, minT: model.range.minT,
        endX: M.labelW + barW,
        x: t => M.labelW + (t - model.range.minT) * pxPerUs,
        timeAt: x => (x - M.labelW) / pxPerUs,
    };
}

/** The zoom (1: the trace fits the pane) at which `dt` µs of the trace fill the plot of a pane that is `viewportW` px wide. */
export function scaleToFit(model, viewportW, dt) {
    return ((viewportW - M.labelW) * model.range.span / dt + M.labelW + M.endPad) / viewportW;
}

/** The ticks in the window, and those just outside whose text reaches into it. */
function windowTicks(view, win) {
    const margin = M.tickPx / 2;
    return ticks(view.timeAt(win.x0 - margin), Math.min(view.timeAt(win.x1 + margin), view.timeAt(view.endX)), view.pxPerUs, M.tickPx);
}

/** The y of `bytes` in a memory plot (or the model, for the one of the host): 0 at the bottom of the row, the axis top near the top. */
export function memoryY(plot, bytes) {
    const row = plot.memoryRow, top = plot.axis.top;
    return row.y + row.h - 4 - (bytes / top) * (row.h - 12);
}

/** A name cut to the width of the label column. */
const fitLabel = name => name.length > 11 ? name.slice(0, 10) + '\u2026' : name;

function rowLabel(row, pal) {
    if (row.kind === 'memory') return '';   // drawLabels draws its name and axis
    const y = row.y + row.h / 2 + M.textDy;
    if (row.kind === 'rank') return `<text x="6" y="${y}" fill="${pal.label}" font-weight="bold">${esc(row.label)}</text>`;
    if (row.kind === 'strip')   // a thin row of a group: no label, or one that is as high as the rows that it stands for (a core of two threads has one)
        return row.label ? `<text x="${M.labelW - 6}" y="${row.y + (row.h * (row.labelSpan || 1)) / 2 + 3.5}" text-anchor="end" fill="${pal.label}" font-size="10"${row.labelMax ? ` data-tip="${esc(row.label)}"` : ''}>${esc(row.labelMax ? fitLabel(row.label) : row.label)}</text>` : '';
    const arrow = row.toggle ? (row.toggle === 'open' ? '▾ ' : '▸ ') : '';
    const kind = row.toggleKind || 'comm';
    const tip = kind === 'coherency'
        ? 'Green: valid. Orange: modified. Grey: invalid. Click: fold.'
        : kind === 'threads'
        ? (row.mode === 'by-core'
            ? 'Blue: performance core. Orange: efficiency core. Dark: main thread. Click: fold.'
            : 'Blue: performance core. Orange: efficiency core. Tick: CPU change. Click: fold.')
        : 'Ranks in collectives';
    const attrs = row.toggle ? ` data-${kind}-toggle="1" class="tl-toggle" data-tip="${esc(tip)}"` : '';
    // the longest name of a header starts at the left edge, so that its arrow shows
    const place = row.kind === 'coherency' ? 'x="2" text-anchor="start" font-size="11"' : `x="${M.labelW - 6}" text-anchor="end"`;
    return `<text ${place} y="${y}" fill="${pal.label}"${attrs}>${arrow}${esc(row.label)}</text>`;
}

/** The label column; opaque, so that it hides what scrolls under it. */
export function drawLabels(model, pal) {
    const out = [];
    // the backgrounds first, then the labels: a label that is as high as two rows (a core of two threads) reaches into the next row, which would paint over it
    for (const row of model.rows) out.push(`<rect x="0" y="${row.y}" width="${M.labelW}" height="${row.h}" fill="${pal[row.shade]}"/>`);
    for (const row of model.rows) out.push(rowLabel(row, pal));
    const plot = model.plots?.[0];
    if (plot) {
        const row = plot.memoryRow, shared = model.plots.length > 1;
        // the name runs up the left edge, clear of the axis labels
        const name = 'Memory' + (!shared && plot.memory?.mocked ? (row.h < M.memoryShortH ? '*' : ' (est.)') : ''), cx = 11, cy = row.y + row.h / 2;
        out.push(`<text x="${cx}" y="${cy}" transform="rotate(-90 ${cx} ${cy})" text-anchor="middle" fill="${pal.label}" font-weight="bold">${esc(name)}</text>`);
        let lastY = Infinity;
        for (const tick of plot.axis.ticks) {   // from the bottom up; a label too close to the one below is left out
            const y = memoryY(plot, tick.bytes);
            if (lastY - y < M.memoryLabelGap) continue;
            lastY = y;
            out.push(`<text x="${M.labelW - 6}" y="${num(y + 3.5)}" text-anchor="end" fill="${pal.tickText}" font-size="10">${esc(tick.label)}</text>`);
        }
    }
    out.push(`<line x1="${M.labelW - 0.5}" y1="0" x2="${M.labelW - 0.5}" y2="${model.rowsHeight}" stroke="${pal.separator}"/>`);
    if (plot && model.plots.length > 1) out.push(memoryKey(model, pal));
    return out.join('');
}

const KEY_CHAR_W = 6;   // of the 10 px names, about

/**
 * Legend of a shared memory plot, at its upper left with the labels, so that it stays visible. Hovering a name (`data-series-pick`) highlights
 * its line.
 */
function memoryKey(model, pal) {
    const row = model.memoryRow, y = row.y + 3, entries = [];
    let x = M.labelW + 8;
    model.plots.forEach((plot, i) => {
        if (!plot.memory) return;
        const name = plot.name + (plot.memory.mocked ? ' (est.)' : ''), w = 12 + name.length * KEY_CHAR_W;
        entries.push(`<g class="tl-key" data-series-pick="${esc(plot.key)}" data-tip="${esc(plot.title)}">`
            + `<rect x="${x - 3}" y="${y}" width="${w + 6}" height="14" fill="transparent"/><rect x="${x}" y="${y + 3}" width="8" height="8" rx="2" fill="${seriesColor(pal, i)}"/>`
            + `<text x="${x + 12}" y="${y + 10.5}" font-size="10" fill="${pal.label}">${esc(name)}</text></g>`);
        x += w + 10;
    });
    return `<rect x="${M.labelW + 2}" y="${y}" width="${x - M.labelW - 6}" height="14" rx="3" fill="${pal[row.shade]}" fill-opacity="0.85"/>` + entries.join('');
}

const seriesColor = (pal, i) => pal.memorySeries[i % pal.memorySeries.length];

function fillOf(item, pal) {
    switch (item.style) {
        case 'region': return pal.regionFill(item.depth);
        case 'forward': return pal.forwardFill;
        case 'build': return pal.buildFill;
        case 'build-failed': return pal.buildFailed;
        case 'comm': return item.fill || pal.comm;
        default: return item.fill || '#778';
    }
}
const strokeOf = (item, pal) => item.style === 'region' ? pal.regionStroke : item.style === 'build' || item.style === 'build-failed' ? 'rgba(0,0,0,0.25)' : 'rgba(0,0,0,0.2)';
const WHITE = { r: 255, g: 255, b: 255 }, BLACK = { r: 0, g: 0, b: 0 };

/** The label colour of an item; on a bar with a colour from the data (call, transfer), white or black, whichever has more contrast. */
export function labelColor(item, pal) {
    if (item.style === 'region') return pal.regionText;
    if (item.style.startsWith('build')) return pal.buildText;
    if (item.lightText) return pal.lightBarText;
    const fill = item.fill && parseColor(item.fill);
    return fill && contrast(fill, BLACK) > contrast(fill, WHITE) ? pal.barTextDark : pal.barText;
}

function starPoints(cx, cy, outer, inner) {
    const pts = [];
    for (let i = 0; i < 10; i++) {
        const a = i * Math.PI / 5 - Math.PI / 2, r = i % 2 === 0 ? outer : inner;
        pts.push(`${num(cx + Math.cos(a) * r)},${num(cy + Math.sin(a) * r)}`);
    }
    return pts.join(' ');
}
const diamondPoints = (cx, cy, r) => `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`;

/** The y and the height of a bar: its row, or its sub-row of it. */
export function barBox(item, row) {
    const pad = row.kind === 'strip' ? 1 : M.barPad, lanes = row.lanes ?? 1;
    if (lanes === 1) return { y: row.y + pad, h: row.h - 2 * pad };
    const step = (row.h - 2 * pad + M.subRowGap) / lanes;
    return { y: num(row.y + pad + item.lane * step), h: num(step - M.subRowGap) };
}

function drawItem(item, model, view, win, pal, selectedId, out) {
    const row = model.rows[item.row], opacity = item.hidden ? ' opacity="0.3"' : '';
    const selected = item.id === selectedId ? ' gantt-selected' : '';
    if (item.shape === 'tick') {   // a thread moved to another CPU: a line across its row (thinner and fainter if it had not been running)
        const x = num(view.x(item.t0) - win.x0);
        out.push(`<line class="gantt-bar" data-i="${item.idx}"${item.thread != null ? ` data-thread="${item.thread}"` : ''} x1="${x}" x2="${x}" y1="${row.y}" y2="${row.y + row.h}" stroke="${pal.tick}" stroke-width="${item.moved ? 2 : 1}" opacity="${item.moved ? 0.95 : 0.55}"></line>`);
        return;
    }
    if (item.shape === 'marker') {
        const cx = view.x(item.t0) - win.x0, cy = row.y + row.h / 2, m = MARKERS[item.style] ?? MARKERS.other;
        const pts = m.shape === 'star' ? starPoints(cx, cy, M.markerR, M.markerR * 0.42) : diamondPoints(num(cx), cy, M.markerR);
        out.push(`<polygon class="gantt-bar${selected}"${opacity} data-i="${item.idx}" points="${pts}" fill="${m.fill}" stroke="${m.stroke}" stroke-width="${m.strokeW}"></polygon>`);
        return;
    }
    const { y, h } = barBox(item, row), fill = fillOf(item, pal), stroke = strokeOf(item, pal);
    const stroke05 = row.kind === 'strip' ? '' : ` stroke="${stroke}" stroke-width="0.5"`;
    const clickable = item.style === 'comm' ? ' tl-click' : '';
    for (const s of item.spans) {
        const x1 = view.x(s.t0) - win.x0, w = Math.max(M.minBarW, view.x(s.t1) - view.x(s.t0));
        const light = s.light ? ` fill-opacity="${LIGHT_OPACITY}"` : '';
        out.push(`<rect class="gantt-bar${selected}${clickable}"${opacity} data-i="${item.idx}"${item.thread != null ? ` data-thread="${item.thread}"` : ''} x="${num(x1)}" y="${y}" width="${num(w)}" height="${h}" rx="${M.barRadius}" fill="${fill}"${light}${stroke05}></rect>`);
    }
    const x1 = view.x(item.t0) - win.x0, w = view.x(item.t1) - view.x(item.t0);
    if (w > M.minLabelW && item.label)
        out.push(`<svg data-li="${item.idx}" x="${num(x1 + 2)}" y="${y}" width="${num(w - 4)}" height="${h}" class="pointer-events-none"><text x="${M.labelPadX - 2}" y="${h / 2 + M.textDy}" fill="${labelColor(item, pal)}"${opacity}>${esc(item.label)}</text></svg>`);
}

/** A bar narrower than this has no note icons. */
export const NOTE_MIN_W = 14;
const NOTE_STEP = NOTE_ICON.w + 2;

/**
 * A bar's note icons along its top edge, as many as fit, after `after` (window x), past the icons of bars that start together. Returns where they
 * end, or `after`. An MPI node has them on its first rank's bar.
 */
function drawNotes(item, model, view, win, notes, after, out) {
    const list = notes.byNode.get(item.id);
    if (!list || item.shape !== 'bar' || item.thread != null || item.rank > 0) return after;
    const x1 = view.x(item.t0) - win.x0, x2 = view.x(item.t1) - win.x0, from = Math.max(x1 + 1, after);
    const fit = x2 - x1 < NOTE_MIN_W ? 0 : Math.min(list.length, Math.floor((x2 - from + 1) / NOTE_STEP));
    if (fit <= 0) return after;
    const row = model.rows[item.row], y = (row.lanes > 1 ? barBox(item, row).y : row.y + 1);
    out.push(`<g class="tl-notes" data-ni="${item.idx}" data-end="${num(from + fit * NOTE_STEP)}">` + list.slice(0, fit).map((note, i) => {
        const { fill, stroke } = noteColors(note.tint, notes.dark);
        return `<polygon class="tl-note" data-note="${esc(note.id)}" data-tip="${esc(note.text || 'Empty note')}" points="${NOTE_ICON.points}" transform="translate(${num(from + i * NOTE_STEP)},${y})" fill="${fill}" stroke="${stroke}"></polygon>`;
    }).join('') + '</g>');
    return from + fit * NOTE_STEP;
}

/**
 * The items of the window `win` ({ x0, x1 }, x of the content) as the inside of an svg of width x1 - x0. Not here, because they do not depend on the
 * scroll: the rows, the grid, the end of the trace (layers of the page). A bar thinner than a pixel that starts inside the previous one of its lane is left out.
 * The label of a bar is at its start (`data-li`); the view pins it to the left edge of the plot when the start is out of sight. `shown`: the `idx` of
 * the items to draw (null: all). `notes`: { byNode (graph_style.js: notesByNode), dark }, the icons on the bars, over all of them.
 */
export function drawPlot(model, view, win, pal, selectedId, mark = null, shown = null, notes = null) {
    if (model.view === 'memory') return drawPlots(model, view, win, pal, mark);
    const out = [], icons = [];
    const margin = M.markerR + 2, tLo = view.timeAt(win.x0 - margin), tHi = view.timeAt(win.x1 + margin);
    const loT = tLo + view.minT, hiT = tHi + view.minT;
    model.rows.forEach((row, r) => {
        const drawnTo = [], notedTo = [];   // by lane
        forEachItemIn(model, r, loT, hiT, item => {
            if (shown && !shown.has(item.idx)) return;
            const x1 = view.x(item.t0), x2 = view.x(item.t1), lane = row.lanes > 1 ? item.lane : 0;
            if (item.shape === 'bar' && x2 - x1 < 1 && x1 < (drawnTo[lane] ?? -Infinity)) return;
            drawnTo[lane] = Math.max(drawnTo[lane] ?? -Infinity, x1 + (item.shape === 'bar' ? M.minBarW : 0));
            drawItem(item, model, view, win, pal, selectedId, out);
            if (notes) notedTo[lane] = drawNotes(item, model, view, win, notes, notedTo[lane] ?? -Infinity, icons);
        });
    });
    return out.join('') + icons.join('') + (model.view === 'both' ? drawPlots(model, view, win, pal, mark) : '');
}

/** The memory plot in the window: gridlines, the level as filled steps, one series or several; `mark` ({ t0, t1, bytes, space }) is a container. */
function drawPlots(model, view, win, pal, mark) {
    const [first] = model.plots, shown = model.plots.filter(plot => plot.series.length && (model.plots.length === 1 || plot.memory));
    if (!shown.length) return '';
    const out = [], row = first.memoryRow, width = win.x1 - win.x0;
    for (const tick of first.axis.ticks) {
        const y = num(memoryY(first, tick.bytes) + 0.5);
        out.push(`<line x1="0" x2="${width}" y1="${y}" y2="${y}" stroke="${pal.grid}"/>`);
    }
    if (model.plots.length === 1) drawPressure(model, first, view, win, pal, out);
    else drawSeries(model, view, win, pal, out);
    const marked = mark && shown.find(plot => plot.key === (mark.space ?? 'host'));
    if (marked) drawMark(model, marked, view, win, pal, mark, row.y + row.h - 4, out);
    for (const plot of shown) drawMemoryEvents(model, plot, view, win, pal, out);
    return out.join('');
}

/** The steps of a series in the window: { line, closed }, the path of the level and that of the area under it. */
function stepPath(plot, view, win) {
    const series = plot.series, width = win.x1 - win.x0, base = num(plot.memoryRow.y + plot.memoryRow.h - 4), xOf = t => view.x(t) - win.x0;
    // the steps in the window and the one before it, which holds the level at the left edge
    let first = 0;
    while (first + 1 < series.length && xOf(series[first + 1][0]) < -2) first++;
    let last = first;
    while (last + 1 < series.length && xOf(series[last][0]) <= width + 2) last++;
    let line = `M${num(xOf(series[first][0]))},${num(memoryY(plot, series[first][1]))}`;
    for (let i = first + 1; i <= last; i++) line += ` H${num(xOf(series[i][0]))} V${num(memoryY(plot, series[i][1]))}`;
    return { line, closed: `${line} V${base} H${num(xOf(series[first][0]))} Z` };
}

/** The only series: pressure is the opacity of the red, none at nothing to full at the highest level of the trace. */
function drawPressure(model, plot, view, win, pal, out) {
    const { line, closed } = stepPath(plot, view, win), base = num(plot.memoryRow.y + plot.memoryRow.h - 4), high = memoryMax(plot.series);
    let fill = pal.memoryFill, stroke = pal.memoryLine;
    if (high > 0) {   // the gradient is in the plot's own coordinates
        const y2 = num(memoryY(plot, high)), stops = opacity => `<stop offset="0" stop-color="${pal.memoryHigh}" stop-opacity="${opacity[0]}"/><stop offset="1" stop-color="${pal.memoryHigh}" stop-opacity="${opacity[1]}"/>`;
        out.push(`<defs><linearGradient id="tl-mem-line" gradientUnits="userSpaceOnUse" x1="0" y1="${base}" x2="0" y2="${y2}">${stops([0, 1])}</linearGradient>`
               + `<linearGradient id="tl-mem-fill" gradientUnits="userSpaceOnUse" x1="0" y1="${base}" x2="0" y2="${y2}">${stops([0, 0.5])}</linearGradient></defs>`);
        fill = 'url(#tl-mem-fill)';
        stroke = 'url(#tl-mem-line)';
    }
    out.push(`<path d="${closed}" fill="${fill}" stroke="none"/>`);
    out.push(`<path d="${line}" fill="none" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>`);
}

/** A series in its own colour for each memory, all areas under all lines. One with the levels of an earlier one is dashed, so that both show. */
function drawSeries(model, view, win, pal, out) {
    const drawn = model.plots.map((plot, i) => ({ plot, color: seriesColor(pal, i) })).filter(d => d.plot.memory)
        .map(d => ({ ...d, ...stepPath(d.plot, view, win) }));
    for (const d of drawn) out.push(`<path d="${d.closed}" fill="${d.color}" fill-opacity="0.12" stroke="none"/>`);
    drawn.forEach((d, i) => {
        const dash = drawn.slice(0, i).some(other => other.line === d.line) ? ' stroke-dasharray="5 5"' : '';
        out.push(`<path d="${d.line}" fill="none" stroke="${d.color}" stroke-width="1.5" stroke-linejoin="round" data-series="${esc(d.plot.key)}"${dash}/>`);
    });
}

/** A container as the block of its bytes over its life. */
function drawMark(model, plot, view, win, pal, mark, base, out) {
    const row = plot.memoryRow, width = win.x1 - win.x0, xOf = t => view.x(t) - win.x0;
    const from = Math.max(mark.t0, model.range.minT), to = Math.min(mark.t1 === null ? model.range.maxT : mark.t1, model.range.maxT);
    if (to < from) return;
    const x1 = Math.max(-2, xOf(from)), x2 = Math.min(width + 2, xOf(to)), top = memoryY(plot, Math.min(mark.bytes, plot.axis.top));
    if (x2 < x1) return;
    out.push(`<rect x="${num(x1)}" y="${num(top)}" width="${num(Math.max(1.5, x2 - x1))}" height="${num(Math.max(1.5, base - top))}" fill="${pal.memoryMarkFill}" stroke="${pal.memoryMark}" stroke-width="1"/>`);
    // its start and end, over the plot's whole height
    for (const x of mark.t1 === null ? [xOf(from)] : [xOf(from), xOf(to)])   // a container never freed has no end
        if (x >= -2 && x <= width + 2) out.push(`<line x1="${num(x)}" x2="${num(x)}" y1="${row.y}" y2="${base}" stroke="${pal.memoryMark}" stroke-width="1" stroke-dasharray="3 3"/>`);
}

/**
 * Allocations (triangle up) and deallocations (down) with bytes, on the curve where they change the level. A mark within 3 px of the previous one of its kind is left out.
 * `data-tip` names the container.
 */
function drawMemoryEvents(model, plot, view, win, pal, out) {
    const points = plot.memory ? plot.memory.points : [], width = win.x1 - win.x0, last = { 1: -Infinity, '-1': -Infinity };
    for (const [t, level, kind, bytes, label] of points) {
        if (!(bytes > 0) || t < model.range.minT || t > model.range.maxT) continue;
        const x = view.x(t) - win.x0;
        if (x < -6 || x > width + 6 || x - last[kind] < 3) continue;
        last[kind] = x;
        const y = memoryY(plot, level), up = kind === 1, h = up ? -1 : 1;
        const pts = `${num(x)},${num(y + h * 4)} ${num(x - 3.5)},${num(y - h * 2.5)} ${num(x + 3.5)},${num(y - h * 2.5)}`;
        const where = model.plots.length > 1 ? `${plot.name} ` : '';
        const tip = `+${formatDuration(t - model.range.minT)}: ${where}${up ? 'allocated' : 'freed'} ${label} (${formatBytes(bytes)})`;
        out.push(`<polygon points="${pts}" fill="${up ? pal.memoryAlloc : pal.memoryFree}" stroke="${up ? pal.memoryFree : pal.memoryAlloc}" stroke-width="0.75" data-tip="${esc(tip)}"/>`);
    }
}

/** The tick times in the window; the marks are drawn by the page. */
export function drawAxis(model, view, win, pal) {
    const out = [];
    for (const t of windowTicks(view, win)) {
        const x = num(view.x(view.minT + t.t) - win.x0 + 0.5);   // t.t is after the start of the trace, x() takes the time of the data
        out.push(`<text x="${x}" y="${M.tickTextY}" text-anchor="${t.t === 0 ? 'start' : 'middle'}" fill="${pal.tickText}">${esc(t.label)}</text>`);
    }
    return out.join('');
}

/** The tick distance in px, which the grid and the marks repeat. */
export function tickStepPx(view) {
    return niceStep(M.tickPx / view.pxPerUs) * view.pxPerUs;
}
