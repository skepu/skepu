// test_tab_scroll.js — tab_scroll.js: when the tab bar can scroll and where a tab is revealed.
import { describe, it, expect } from 'vitest';
import { scrollState, scrollToReveal } from '../../script/tab_scroll.js';

describe('scrollState', () => {
  it('is not scrollable when the tabs fit', () => {
    expect(scrollState(0, 500, 500).scrollable).toBe(false);
    expect(scrollState(0, 500, 501).scrollable).toBe(false);   // a pixel of rounding
  });
  it('knows the ends', () => {
    expect(scrollState(0, 500, 900)).toEqual({ scrollable: true, atStart: true, atEnd: false });
    expect(scrollState(200, 500, 900)).toEqual({ scrollable: true, atStart: false, atEnd: false });
    expect(scrollState(400, 500, 900)).toEqual({ scrollable: true, atStart: false, atEnd: true });
    expect(scrollState(399.5, 500, 900).atEnd).toBe(true);
  });
});

describe('scrollToReveal', () => {
  const tab = { left: 600, right: 700 };
  it('leaves a tab in view', () => {
    expect(scrollToReveal(450, 500, tab, 8)).toBe(450);
  });
  it('scrolls to a tab at the right until it shows with the margin', () => {
    expect(scrollToReveal(0, 500, tab, 8)).toBe(208);
  });
  it('scrolls to a tab at the left', () => {
    expect(scrollToReveal(650, 500, tab, 8)).toBe(592);
    expect(scrollToReveal(100, 500, { left: 3, right: 90 }, 8)).toBe(0);
  });
});
