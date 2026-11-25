// test_info_float.js — the sizes and the grip of the floating info panel.
import { describe, it, expect } from 'vitest';
import { parseSize, sizeIn, gripCorner } from '../../script/info_place.js';

describe('the size of the info panel', () => {
    const free = { x1: 10, y1: 60, x2: 700, y2: 500 };
    it('is read from "w,h"', () => {
        expect(parseSize('340,260')).toEqual({ w: 340, h: 260 });
        expect(parseSize('x')).toBeNull();
        expect(parseSize('')).toBeNull();
    });
    it('is its own in a corner or free, and one dimension is the free area\'s on an edge', () => {
        const size = { w: 340, h: 260 };
        expect(sizeIn({ corner: 'br' }, size, free)).toEqual(size);
        expect(sizeIn({ edge: 'top' }, size, free)).toEqual({ w: 690, h: 260 });
        expect(sizeIn({ edge: 'left' }, size, free)).toEqual({ w: 340, h: 440 });
    });
    it('is never smaller than the least', () => {
        expect(sizeIn({ corner: 'tl' }, { w: 10, h: 10 }, free)).toEqual({ w: 220, h: 120 });
    });
});

describe('the corner with the grip', () => {
    it('is away from the corner that the panel is docked in', () => {
        expect(gripCorner({ corner: 'br' })).toBe('tl');
        expect(gripCorner({ corner: 'tl' })).toBe('br');
        expect(gripCorner({ corner: 'tr' })).toBe('bl');
        expect(gripCorner({ corner: 'bl' })).toBe('tr');
    });
    it('is at the free side of an edge, and at the bottom right when free', () => {
        expect(gripCorner({ edge: 'top' })).toBe('br');
        expect(gripCorner({ edge: 'bottom' })).toBe('tr');
        expect(gripCorner({ edge: 'right' })).toBe('bl');
        expect(gripCorner({ x: 1, y: 2 })).toBe('br');
    });
});
