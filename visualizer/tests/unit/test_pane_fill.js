// test_pane_fill.js — pane_fill.js: what ends a pane's filling of the window.
import { describe, it, expect, vi } from 'vitest';

vi.stubGlobal('window', globalThis);   // state.js
const { endsFill } = await import('../../script/pane_fill.js');

describe('endsFill', () => {
  it('is any change of a pane or of the graph mode', () => {
    for (const key of ['source-open', 'gantt-open', 'graph-mode']) {
      expect(endsFill('source', key, false)).toBe(true);
      expect(endsFill('timeline', key, true)).toBe(true);
    }
  });
  it('is opening a floating view, not closing one', () => {
    expect(endsFill('source', 'guide-open', true)).toBe(true);
    expect(endsFill('source', 'guide-open', false)).toBe(false);
  });
  it('is a view placed where it is hidden', () => {
    expect(endsFill('source', 'guide-float', 'corner:br')).toBe(true);
    expect(endsFill('source', 'guide-float', 'tab')).toBe(false);
    expect(endsFill('timeline', 'guide-float', 'tab')).toBe(true);
    expect(endsFill('source', 'info-float', 'pane')).toBe(false);
  });
  it('is no other setting', () => {
    expect(endsFill('timeline', 'gantt-height', 300)).toBe(false);
    expect(endsFill('timeline', 'progress-bar', true)).toBe(false);
  });
});
