// test_legend_wrap.js — the legend wraps by entry.
import { describe, it, expect } from 'vitest';
import { packRows, isContinuation } from '../../script/legend_wrap.js';

const gaps = { section: 20, item: 10 };
const part = (section, from, to) => ({ section, from, to });

describe('the rows of the legend', () => {
    const sections = [{ title: 50, items: [40, 40, 40] }, { title: 60, items: [30, 30] }];
    it('is one row where all fits', () => expect(packRows(sections, 230, gaps)).toEqual([[part(0, 0, 3), part(1, 0, 2)]]));
    it('goes on with a section in the next row, filling the one before', () =>
        expect(packRows(sections, 220, gaps)).toEqual([[part(0, 0, 3), part(1, 0, 1)], [part(1, 1, 2)]]));
    it('splits a section that is wider than the legend', () =>
        expect(packRows(sections.slice(0, 1), 100, gaps)).toEqual([[part(0, 0, 2)], [part(0, 2, 3)]]));
    it('takes a section to the next row when not even one entry fits', () =>
        expect(packRows(sections, 190, gaps)).toEqual([[part(0, 0, 3)], [part(1, 0, 2)]]));
    it('counts a title that is wider than its entries', () => {
        const titled = [{ title: 50, items: [40] }, { title: 90, items: [10] }];
        expect(packRows(titled, 150, gaps)).toHaveLength(2);
        expect(packRows(titled, 160, gaps)).toHaveLength(1);
    });
    it('gives an entry that is wider than the legend a row to itself', () =>
        expect(packRows([{ title: 10, items: [200, 200] }], 100, gaps)).toEqual([[part(0, 0, 1)], [part(0, 1, 2)]]));
});

describe('the title of a section that goes on', () => {
    const rows = [[part(0, 0, 2), part(1, 0, 1)], [part(1, 1, 3)], [part(1, 3, 5)], [part(1, 5, 6)], [part(1, 6, 7), part(2, 0, 1)], [part(2, 1, 2)]];
    it('is left out where both rows have only that section', () =>
        expect(rows.map((_, i) => isContinuation(rows, i))).toEqual([false, false, true, true, false, false]));
});
