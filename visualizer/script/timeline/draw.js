// timeline/draw.js — the model of the timeline (model.js) as SVG markup, for a window of the x axis. Pure: strings in, strings out.
//
// A window is drawn in its own coordinates (x = 0 at its left edge), so that the numbers stay small at any zoom; the content is far wider than the window.
'use strict';

import { forEachItemIn } from './model.js';
import { METRICS as M, LIGHT_OPACITY, MARKERS } from './style.js';
import { ticks, niceStep, formatDuration } from './axis.js';
import { formatBytes, memoryMax } from './memory.js';
import { parseColor, contrast } from '../source_highlight.js';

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

/** The y of `bytes` in the memory plot: 0 at the bottom of the row, the axis top near the top. */
export function memoryY(model, bytes) {
    const row = model.memoryRow, top = model.axis.top;
    return row.y + row.h - 4 - (bytes / top) * (row.h - 12);
}

function rowLabel(row, pal) {
    if (row.kind === 'memory') return '';   // drawLabels draws its name and axis
    const y = row.y + row.h / 2 + M.textDy;
    if (row.kind === 'rank') return `<text x="6" y="${y}" fill="${pal.label}" font-weight="bold">${esc(row.label)}</text>`;
    if (row.kind === 'strip')   // a thin row of the threads group: no label, or one that is as high as the rows that it stands for (a core of two threads has one)
        return row.label ? `<text x="${M.labelW - 6}" y="${row.y + (row.h * (row.labelSpan || 1)) / 2 + 3.5}" text-anchor="end" fill="${pal.label}" font-size="10">${esc(row.label)}</text>` : '';
    const arrow = row.toggle ? (row.toggle === 'open' ? '▾ ' : '▸ ') : '';
    const kind = row.toggleKind || 'comm';
    const tip = kind === 'threads'
        ? (row.mode === 'by-core'
            ? 'A row for each CPU that ran the program, the hardware threads of a core together. Blue: performance cores, orange: efficiency cores; the main thread is dark. Hover a run to follow its thread. Click to fold.'
            : 'A row for each thread, when it was running (a run is as good as the sampling period). Blue: on a performance core, orange: on an efficiency core. A tick: the thread moved to another CPU. Click to fold.')
        : 'Show what every rank did in the collectives';
    const attrs = row.toggle ? ` data-${kind}-toggle="1" class="tl-toggle" data-tip="${esc(tip)}"` : '';
    return `<text x="${M.labelW - 6}" y="${y}" text-anchor="end" fill="${pal.label}"${attrs}>${arrow}${esc(row.label)}</text>`;
}

/** The label column; opaque, so that it hides what scrolls under it. */
export function drawLabels(model, pal) {
    const out = [];
    // the backgrounds first, then the labels: a label that is as high as two rows (a core of two threads) reaches into the next row, which would paint over it
    for (const row of model.rows) out.push(`<rect x="0" y="${row.y}" width="${M.labelW}" height="${row.h}" fill="${pal[row.shade]}"/>`);
    for (const row of model.rows) out.push(rowLabel(row, pal));
    if (model.memoryRow) {
        const row = model.memoryRow;
        // the name runs up the left edge, clear of the axis labels
        const name = 'Memory' + (model.memory && model.memory.mocked ? (row.h < M.memoryShortH ? '*' : ' (est.)') : ''), cx = 11, cy = row.y + row.h / 2;
        out.push(`<text x="${cx}" y="${cy}" transform="rotate(-90 ${cx} ${cy})" text-anchor="middle" fill="${pal.label}" font-weight="bold">${name}</text>`);
        let lastY = Infinity;
        for (const tick of model.axis.ticks) {   // from the bottom up; a label too close to the one below is left out
            const y = memoryY(model, tick.bytes);
            if (lastY - y < M.memoryLabelGap) continue;
            lastY = y;
            out.push(`<text x="${M.labelW - 6}" y="${num(y + 3.5)}" text-anchor="end" fill="${pal.tickText}" font-size="10">${esc(tick.label)}</text>`);
        }
    }
    out.push(`<line x1="${M.labelW - 0.5}" y1="0" x2="${M.labelW - 0.5}" y2="${model.rowsHeight}" stroke="${pal.separator}"/>`);
    return out.join('');
}

function fillOf(item, pal) {
    switch (item.style) {
        case 'region': return pal.regionFill(item.depth);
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
    const pad = row.kind === 'strip' ? 1 : M.barPad, y = row.y + pad, h = row.h - 2 * pad, fill = fillOf(item, pal), stroke = strokeOf(item, pal);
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

/**
 * The items of the window `win` ({ x0, x1 }, x of the content) as the inside of an svg of width x1 - x0. Not here, because they do not depend on the
 * scroll: the rows, the grid, the end of the trace (layers of the page). A bar thinner than a pixel that starts inside the previous one of its row is left out.
 * The label of a bar is at its start (`data-li`); the view pins it to the left edge of the plot when the start is out of sight.
 */
export function drawPlot(model, view, win, pal, selectedId, mark = null) {
    if (model.view === 'memory') return drawMemory(model, view, win, pal, mark);
    const out = [];
    const margin = M.markerR + 2, tLo = view.timeAt(win.x0 - margin), tHi = view.timeAt(win.x1 + margin);
    const loT = tLo + view.minT, hiT = tHi + view.minT;
    model.rows.forEach((row, r) => {
        let drawnTo = -Infinity;
        forEachItemIn(model, r, loT, hiT, item => {
            const x1 = view.x(item.t0), x2 = view.x(item.t1);
            if (item.shape === 'bar' && x2 - x1 < 1 && x1 < drawnTo) return;
            drawnTo = Math.max(drawnTo, x1 + (item.shape === 'bar' ? M.minBarW : 0));
            drawItem(item, model, view, win, pal, selectedId, out);
        });
    });
    return out.join('') + (model.view === 'both' ? drawMemory(model, view, win, pal, mark) : '');
}

/** The memory plot in the window: gridlines, the level as filled steps, the peak; `mark` ({ t0, t1, bytes }) is a container, drawn as its bytes over its life. */
function drawMemory(model, view, win, pal, mark) {
    const out = [], row = model.memoryRow, series = model.series, width = win.x1 - win.x0;
    if (!series.length) return '';
    for (const tick of model.axis.ticks) {
        const y = num(memoryY(model, tick.bytes) + 0.5);
        out.push(`<line x1="0" x2="${width}" y1="${y}" y2="${y}" stroke="${pal.grid}"/>`);
    }
    const base = num(row.y + row.h - 4), xOf = t => view.x(t) - win.x0;
    // the steps in the window and the one before it, which holds the level at the left edge
    let first = 0;
    while (first + 1 < series.length && xOf(series[first + 1][0]) < -2) first++;
    let last = first;
    while (last + 1 < series.length && xOf(series[last][0]) <= width + 2) last++;
    let line = `M${num(xOf(series[first][0]))},${num(memoryY(model, series[first][1]))}`;
    for (let i = first + 1; i <= last; i++) line += ` H${num(xOf(series[i][0]))} V${num(memoryY(model, series[i][1]))}`;
    const closed = `${line} V${base} H${num(xOf(series[first][0]))} Z`;
    // pressure is the colour: from gray at nothing to dark red at the highest level of the trace (the gradient is in the plot's own coordinates)
    const high = memoryMax(series);
    let fill = pal.memoryFill, stroke = pal.memoryLine;
    if (high > 0) {
        const y2 = num(memoryY(model, high)), stops = (low, top, opacity) => `<stop offset="0" stop-color="${low}"${opacity ? ` stop-opacity="${opacity[0]}"` : ''}/><stop offset="1" stop-color="${top}"${opacity ? ` stop-opacity="${opacity[1]}"` : ''}/>`;
        out.push(`<defs><linearGradient id="tl-mem-line" gradientUnits="userSpaceOnUse" x1="0" y1="${base}" x2="0" y2="${y2}">${stops(pal.memoryLow, pal.memoryHigh)}</linearGradient>`
               + `<linearGradient id="tl-mem-fill" gradientUnits="userSpaceOnUse" x1="0" y1="${base}" x2="0" y2="${y2}">${stops(pal.memoryLow, pal.memoryHigh, [0.2, 0.5])}</linearGradient></defs>`);
        fill = 'url(#tl-mem-fill)';
        stroke = 'url(#tl-mem-line)';
    }
    out.push(`<path d="${closed}" fill="${fill}" stroke="none"/>`);
    out.push(`<path d="${line}" fill="none" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>`);
    if (mark) {
        const from = Math.max(mark.t0, model.range.minT), to = Math.min(mark.t1 === null ? model.range.maxT : mark.t1, model.range.maxT);
        if (to >= from) {
            const x1 = Math.max(-2, xOf(from)), x2 = Math.min(width + 2, xOf(to)), top = memoryY(model, Math.min(mark.bytes, model.axis.top));
            if (x2 >= x1) {
                out.push(`<rect x="${num(x1)}" y="${num(top)}" width="${num(Math.max(1.5, x2 - x1))}" height="${num(Math.max(1.5, base - top))}" fill="${pal.memoryMarkFill}" stroke="${pal.memoryMark}" stroke-width="1"/>`);
                // its start and end, over the plot's whole height
                for (const x of mark.t1 === null ? [xOf(from)] : [xOf(from), xOf(to)])   // a container never freed has no end
                    if (x >= -2 && x <= width + 2) out.push(`<line x1="${num(x)}" x2="${num(x)}" y1="${row.y}" y2="${base}" stroke="${pal.memoryMark}" stroke-width="1" stroke-dasharray="3 3"/>`);
            }
        }
    }
    drawMemoryEvents(model, view, win, pal, out);
    let peak = series[0];
    for (const point of series) if (point[1] > peak[1]) peak = point;
    const px = xOf(peak[0]);
    if (peak[1] > 0 && px >= -40 && px <= width + 40) {
        const py = memoryY(model, peak[1]);
        out.push(`<circle cx="${num(px)}" cy="${num(py)}" r="3" fill="${pal.memoryHigh}"/>`);
        const left = px > width - 90;   // at the right edge the label goes left of the point
        out.push(`<text x="${num(left ? px - 6 : px + 6)}" y="${num(py + 3.5)}" text-anchor="${left ? 'end' : 'start'}" fill="${pal.tickText}" font-size="10">peak ${esc(formatBytes(peak[1]))}</text>`);
    }
    return out.join('');
}

/**
 * Allocations (triangle up) and deallocations (down) with bytes, on the curve where they change the level. A mark within 3 px of the previous one of its kind is left out.
 * `data-tip` names the container.
 */
function drawMemoryEvents(model, view, win, pal, out) {
    const points = model.memory ? model.memory.points : [], width = win.x1 - win.x0, last = { 1: -Infinity, '-1': -Infinity };
    for (const [t, level, kind, bytes, label] of points) {
        if (!(bytes > 0) || t < model.range.minT || t > model.range.maxT) continue;
        const x = view.x(t) - win.x0;
        if (x < -6 || x > width + 6 || x - last[kind] < 3) continue;
        last[kind] = x;
        const y = memoryY(model, level), up = kind === 1, h = up ? -1 : 1;
        const pts = `${num(x)},${num(y + h * 4)} ${num(x - 3.5)},${num(y - h * 2.5)} ${num(x + 3.5)},${num(y - h * 2.5)}`;
        const tip = `+${formatDuration(t - model.range.minT)}: ${up ? 'allocated' : 'freed'} ${label} (${formatBytes(bytes)})`;
        out.push(`<polygon points="${pts}" fill="${up ? pal.memoryAlloc : pal.memoryFree}" stroke="${pal.rowEven}" stroke-width="0.5" data-tip="${esc(tip)}"/>`);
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
