// test_info_pane.js — info_place.js: when a drag fuses the info panel to the bottom of the source browser, and how high it is there.
import { describe, it, expect } from 'vitest';
import { paneDrag, paneHeight, PANE_REACH_PX, MIN_H } from '../../script/info_place.js';

const box = { left: 600, right: 960, top: 100, bottom: 700 };   // 600 high: its lower third starts at 496

describe('paneDrag', () => {
  it('fuses in the lower third of the browser', () => {
    expect(paneDrag(700, 600, box, false)).toBe(true);
    expect(paneDrag(700, 497, box, false)).toBe(true);
    expect(paneDrag(700, 495, box, false)).toBe(false);
    expect(paneDrag(500, 600, box, false)).toBe(false);   // left of it
  });
  it('does not without a browser', () => {
    expect(paneDrag(700, 600, null, false)).toBe(false);
  });
  it('holds until the pointer leaves the upper half or the edges', () => {
    expect(paneDrag(700, 420, box, true)).toBe(true);     // above the third, in the lower half
    expect(paneDrag(700, 390, box, true)).toBe(false);
    expect(paneDrag(600 - PANE_REACH_PX, 600, box, true)).toBe(true);
    expect(paneDrag(600 - PANE_REACH_PX - 1, 600, box, true)).toBe(false);
    expect(paneDrag(700, 700 + PANE_REACH_PX + 1, box, true)).toBe(false);
  });
});

describe('paneHeight', () => {
  it('is as set, within the least and what leaves room for the code', () => {
    expect(paneHeight(260, 600, 120)).toBe(260);
    expect(paneHeight(10, 600, 120)).toBe(MIN_H);
    expect(paneHeight(900, 600, 120)).toBe(480);
  });
});
