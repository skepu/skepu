// test_free_rect.js — panzoom.js: the part of the graph that the floating views of the beta page leave free.
import { describe, it, expect, afterEach, vi } from 'vitest';
import { freeRect } from '../../script/panzoom.js';

const box = (left, top, width, height) => ({ left, top, width, height, right: left + width, bottom: top + height });

/** A page with the views at the places given; the legend is in its own place unless `floating`. */
function page(views, floating = false) {
    vi.stubGlobal('document', {
        documentElement: { dataset: { profile: 'beta' } },
        getElementById: id => id === 'legend-box' ? { classList: { contains: () => floating }, getBoundingClientRect: () => box(0, 0, 0, 0) }
            : views[id] ? { dataset: {}, getBoundingClientRect: () => views[id] } : null,
    });
    return { getBoundingClientRect: () => box(0, 0, 800, 700) };
}
afterEach(() => vi.unstubAllGlobals());

describe('the free area with the menu bar', () => {
    it('is below a wide bar', () => expect(freeRect(page({ menubar: box(10, 10, 600, 31) })).y1).toBe(51));
    it('is beside a folded one, for what is higher than wide', () => {
        expect(freeRect(page({ menubar: box(10, 10, 31, 31) }), true, () => ({ w: 100, h: 700 }))).toEqual({ x1: 51, y1: 0, x2: 800, y2: 700 });
    });
    it('takes it as part of where the views dock', () => expect(freeRect(page({ menubar: box(10, 10, 600, 31) }), false).y1).toBe(0));
});

describe('the free area with the legend in its own place', () => {
    const timeline = { 'gantt-pane': box(0, 500, 800, 200) };
    it('is above a wide legend', () => {
        expect(freeRect(page({ ...timeline, legend: box(10, 400, 600, 90) }))).toEqual({ x1: 0, y1: 0, x2: 800, y2: 390 });
    });
    it('is beside a narrow, high one', () => {
        expect(freeRect(page({ ...timeline, legend: box(10, 100, 200, 390) }))).toEqual({ x1: 220, y1: 0, x2: 800, y2: 490 });
    });
    it('takes no account of a legend that floats freely', () => {
        expect(freeRect(page({ ...timeline, legend: box(10, 100, 200, 390) }, true))).toEqual({ x1: 0, y1: 0, x2: 800, y2: 490 });
    });
});
