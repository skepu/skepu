// test_legend_float.js — the place of a floating legend: its setting text and where it may lie.
import { describe, it, expect } from 'vitest';
import { parsePlace, formatPlace, clampPlace, decideDock, dockKey, dockSpan, dockPlace, dockPosition, parseDockSetting, formatDockSetting } from '../../script/legend_place.js';

describe('the place of the legend as a setting', () => {
    it('is read from "x,y,v"', () => {
        expect(parsePlace('120,300,0')).toEqual({ x: 120, y: 300, vertical: false });
        expect(parsePlace('10,40.5,1')).toEqual({ x: 10, y: 40.5, vertical: true });
    });
    it('is nothing (docked) when empty or malformed', () => {
        for (const text of ['', undefined, '1,2', '1,2,3', 'a,b,0']) expect(parsePlace(text)).toBeNull();
    });
    it('is written so that it is read back', () => {
        expect(parsePlace(formatPlace({ x: 12.4, y: 99.6, vertical: true }))).toEqual({ x: 12, y: 100, vertical: true });
        expect(formatPlace(null)).toBe('');
    });
});

describe('clampPlace', () => {
    it('keeps the legend 10 px inside the container', () => {
        expect(clampPlace({ x: -50, y: 2000, vertical: false }, 200, 90, 800, 600)).toEqual({ x: 10, y: 500, vertical: false });
        expect(clampPlace({ x: 900, y: 0, vertical: true }, 90, 200, 800, 600)).toEqual({ x: 700, y: 10, vertical: true });
    });
    it('leaves a place that fits', () => {
        expect(clampPlace({ x: 100, y: 100, vertical: false }, 200, 90, 800, 600).x).toBe(100);
    });
});

describe('docking in a corner', () => {
    const free = { x1: 10, y1: 60, x2: 700, y2: 500 };
    it('is a setting "corner:tl|tr|br"; the bottom left is the legend\'s own place and is stored as nothing', () => {
        expect(parsePlace('corner:tr')).toEqual({ corner: 'tr', vertical: false });
        expect(parsePlace('corner:bl')).toBeNull();
        expect(formatPlace({ corner: 'br' })).toBe('corner:br');
        expect(formatPlace({ corner: 'bl' })).toBe('');
    });
    it('is where a corner of the box is within reach of the same corner of the free area, the nearest', () => {
        // a box of 200 x 90 with its top left at (x, y)
        expect(decideDock(30, 70, 200, 90, free, 60, false)).toEqual({ corner: 'tl', vertical: false });
        expect(decideDock(480, 80, 200, 90, free, 60, false)).toEqual({ corner: 'tr', vertical: false });
        expect(decideDock(20, 400, 200, 90, free, 60, false)).toEqual({ corner: 'bl', vertical: false });
        expect(decideDock(480, 420, 200, 90, free, 60, false)).toEqual({ corner: 'br', vertical: false });
    });
    it('is nothing where only the middle of the box is near a corner, or the box is far from them', () => {
        expect(decideDock(350, 280, 200, 90, free, 60, false)).toBeNull();
        expect(decideDock(30, 300, 200, 90, free, 60, false)).toBeNull();   // its top is far from the top and its bottom from the bottom
    });
    it('is an edge when both corners of it are near: a box about as wide as the free area at its top or bottom', () => {
        expect(decideDock(10, 62, 690, 90, free, 60, false)).toEqual({ edge: 'top', vertical: false });
        expect(decideDock(20, 405, 670, 90, free, 60, false)).toEqual({ edge: 'bottom', vertical: false });
    });
    it('counts a box that reaches past the free area as at that side: a wider box docks to the edge', () => {
        expect(decideDock(20, 65, 800, 90, free, 60, false)).toEqual({ edge: 'top', vertical: false });
        expect(decideDock(350, 280, 800, 90, free, 60, false)).toBeNull();
    });
    it('is the edge with the nearer corners if the box is near both', () => {
        const tall = { x1: 10, y1: 60, x2: 700, y2: 160 };
        expect(decideDock(10, 62, 690, 90, tall, 60, false).edge).toBe('top');
        expect(decideDock(10, 68, 690, 90, tall, 60, false).edge).toBe('bottom');
    });
    it('is only at the left corners for a box that is vertical, as it lies on the page', () => {
        // on the page the vertical box is 90 wide and 300 high
        expect(decideDock(12, 70, 90, 300, free, 60, true)).toEqual({ corner: 'tl', vertical: true });
        expect(decideDock(12, 200, 90, 300, free, 60, true)).toEqual({ corner: 'bl', vertical: true });
        expect(decideDock(600, 70, 90, 300, free, 60, true)).toBeNull();   // near the top right corner: not one that a vertical box docks to
        expect(decideDock(12, 70, 90, 440, free, 60, true)).toEqual({ edge: 'left', vertical: true });
    });
    it('has a span for an edge only, and a place from the free area', () => {
        expect(dockSpan({ edge: 'top' }, free)).toBe(690);
        expect(dockSpan({ edge: 'left' }, free)).toBe(440);
        expect(dockSpan({ corner: 'tl' }, free)).toBeNull();
        expect(dockPlace({ edge: 'bottom' }, free, 690, 90)).toEqual({ x: 10, y: 410 });
        expect(dockPlace({ corner: 'bl', vertical: true }, free, 300, 90)).toEqual({ x: 10, y: 200 });   // 300 is the length, unturned
        expect(dockPlace({ corner: 'tl', vertical: true }, free, 300, 90)).toEqual({ x: 10, y: 60 });
        expect(dockKey({ corner: 'tl', vertical: true })).not.toBe(dockKey({ corner: 'tl', vertical: false }));
    });
    it('is stored for an edge and a vertical corner', () => {
        for (const text of ['edge:top', 'edge:bottom', 'edge:left', 'corner:tl:v', 'corner:bl:v']) expect(formatPlace(parsePlace(text))).toBe(text);
        expect(parsePlace('corner:tr:v')).toBeNull();
    });
    it('puts a box against the corner', () => {
        expect(dockPosition('tl', free, 200, 90)).toEqual({ x: 10, y: 60 });
        expect(dockPosition('tr', free, 200, 90)).toEqual({ x: 500, y: 60 });
        expect(dockPosition('bl', free, 200, 90)).toEqual({ x: 10, y: 410 });
        expect(dockPosition('br', free, 200, 90)).toEqual({ x: 500, y: 410 });
    });
});

describe('the places of a view that is never turned (the info panel)', () => {
    const free = { x1: 10, y1: 60, x2: 700, y2: 500 };
    it('has the left and right edges as well, held by the corners on a side', () => {
        expect(decideDock(12, 70, 300, 440, free, 60, false, true)).toEqual({ edge: 'left', vertical: false });
        expect(decideDock(390, 62, 300, 440, free, 60, false, true)).toEqual({ edge: 'right', vertical: false });
        expect(decideDock(12, 60, 300, 440, free, 60, false, false)).toEqual({ corner: 'tl', vertical: false });   // not for a view that turns
    });
    it('puts a right edge against the right of the area', () => {
        expect(dockPlace({ edge: 'right' }, free, 300, 440)).toEqual({ x: 400, y: 60 });
    });
    it('is stored with all corners, edges and free places', () => {
        for (const text of ['corner:bl', 'corner:br', 'edge:right', 'edge:left', '120,300', 'pane'])
            expect(formatDockSetting(parseDockSetting(text))).toBe(text);
        expect(parseDockSetting('corner:xx')).toBeNull();
        expect(parseDockSetting('')).toBeNull();
    });
});

describe('docking by the menu bar', () => {
    const free = { x1: 10, y1: 10, x2: 800, y2: 600, bar: { x1: 10, y1: 10, x2: 410, y2: 41 } };
    const dock = (x, y, vertical = false, sides) => decideDock(x, y, 200, 40, free, 60, vertical, sides);
    it('is in the top left corner below the bar, or on it', () => {
        expect(dock(12, 55)).toEqual({ corner: 'tl', vertical: false });
        expect(dock(12, 12)).toEqual({ corner: 'tl', vertical: false });
        expect(dock(12, 90)).toEqual({ corner: 'tl', vertical: false });
        expect(dock(12, 130)).toBeNull();
    });
    it('is on the top, beside the bar, against its right end', () => {
        expect(dock(425, 12)).toEqual({ side: 'top', at: 0, vertical: false });
        expect(dock(390, 30)).toEqual({ side: 'top', at: 0, vertical: false });
        expect(dock(425, 130)).toBeNull();
    });
    it('is the whole top when the box reaches the right corner too', () => {
        expect(decideDock(425, 12, 370, 31, free, 60, false)).toEqual({ edge: 'top', vertical: false });
    });
    it('is in the top right corner at the top of the window', () => expect(dock(595, 12)).toEqual({ corner: 'tr', vertical: false }));
    it('tells the corner from the end of a folded bar by which is nearer', () => {
        const folded = { ...free, bar: { x1: 10, y1: 10, x2: 41, y2: 41 } };
        expect(decideDock(14, 12, 200, 40, folded, 60, false)).toEqual({ corner: 'tl', vertical: false });
        expect(decideDock(55, 12, 200, 40, folded, 60, false)).toEqual({ side: 'top', at: 0, vertical: false });
    });
    it('does not put a vertical legend beside the bar', () => expect(dock(425, 12, true)).toBeNull());
});
