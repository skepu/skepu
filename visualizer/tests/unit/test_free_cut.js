// test_free_cut.js — free_cut.js: the free area without a docked legend or info panel.
import { describe, it, expect } from 'vitest';
import { cutFree } from '../../script/free_cut.js';

const rect = { x1: 0, y1: 50, x2: 800, y2: 600 };

describe('cutFree', () => {
  it('takes a band along an edge', () => {
    expect(cutFree(rect, { x1: 0, y1: 500, x2: 800, y2: 590 }, 'edge:bottom', 10).y2).toBe(490);
    expect(cutFree(rect, { x1: 0, y1: 60, x2: 800, y2: 120 }, 'edge:top', 10).y1).toBe(130);
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 90, y2: 590 }, 'edge:left', 10).x1).toBe(100);
  });
  it('takes the band of a corner view that leaves more', () => {
    // wide and low at the bottom left: the band along the bottom
    expect(cutFree(rect, { x1: 10, y1: 520, x2: 400, y2: 590 }, 'corner:bl', 10)).toEqual({ x1: 0, y1: 50, x2: 800, y2: 510 });
    // tall and narrow at the top right (a vertical legend would be at the left): the band along the right
    expect(cutFree(rect, { x1: 740, y1: 60, x2: 790, y2: 500 }, 'corner:tr', 10)).toEqual({ x1: 0, y1: 50, x2: 730, y2: 600 });
    // a vertical legend in the top left
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 60, y2: 400 }, 'corner:tl', 10).x1).toBe(70);
  });
  it('takes the band of a corner view that lets the shape be larger, whatever area it leaves', () => {
    const b = { x1: 10, y1: 400, x2: 400, y2: 590 };   // more is left above it than beside it
    expect(cutFree(rect, b, 'corner:bl', 10, { w: 100, h: 1000 })).toEqual({ x1: 410, y1: 50, x2: 800, y2: 600 });
    expect(cutFree(rect, b, 'corner:bl', 10, { w: 1000, h: 100 }).y2).toBe(390);
  });
  it('goes by the area where the shape is as large either way, or empty', () => {
    const b = { x1: 10, y1: 400, x2: 400, y2: 590 };
    expect(cutFree(rect, b, 'corner:bl', 10, { w: 0, h: 0 }).y2).toBe(390);
  });
  it('takes for a view on a side the band that leaves most, along the side or to one of its ends', () => {
    // high, at the right end of the top: what is left of it
    expect(cutFree(rect, { x1: 600, y1: 10, x2: 800, y2: 400 }, 'side:top', 10)).toEqual({ x1: 0, y1: 50, x2: 590, y2: 600 });
    // low and wide: below it
    expect(cutFree(rect, { x1: 200, y1: 50, x2: 700, y2: 100 }, 'side:top', 10).y1).toBe(110);
    expect(cutFree(rect, { x1: 740, y1: 300, x2: 800, y2: 360 }, 'side:right', 10)).toEqual({ x1: 0, y1: 50, x2: 730, y2: 600 });
  });
  it('leaves the rectangle for anything else', () => {
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 60, y2: 400 }, '', 10)).toBe(rect);
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 60, y2: 400 }, undefined, 10)).toBe(rect);
  });
});
