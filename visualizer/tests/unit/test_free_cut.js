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
  it('leaves the rectangle for anything else', () => {
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 60, y2: 400 }, '', 10)).toBe(rect);
    expect(cutFree(rect, { x1: 10, y1: 60, x2: 60, y2: 400 }, undefined, 10)).toBe(rect);
  });
});
