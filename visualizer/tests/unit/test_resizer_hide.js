// test_resizer_hide.js — resizer.js: a drag to the edge of the window means closing the pane.
import { describe, it, expect } from 'vitest';
import { atHideEdge, HIDE_EDGE_PX } from '../../script/resizer.js';

describe('atHideEdge', () => {
  it('is the far edge when the pane gets larger towards the near one', () => {
    expect(atHideEdge(1000 - HIDE_EDGE_PX, 1000, -1)).toBe(true);
    expect(atHideEdge(1000 - HIDE_EDGE_PX - 1, 1000, -1)).toBe(false);
    expect(atHideEdge(HIDE_EDGE_PX, 1000, -1)).toBe(false);   // the edge the pane grows towards
  });
  it('is the near edge the other way', () => {
    expect(atHideEdge(HIDE_EDGE_PX, 1000, 1)).toBe(true);
    expect(atHideEdge(HIDE_EDGE_PX + 1, 1000, 1)).toBe(false);
    expect(atHideEdge(1000, 1000, 1)).toBe(false);
  });
});
