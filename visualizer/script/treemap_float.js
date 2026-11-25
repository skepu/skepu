// treemap_float.js — the Time-Spent Diagram of index-beta.html is a floating window (float_window.js). The memory at a time (MemoryOverlay.js) is drawn in the
// same window, over the diagram.
import { State } from './state.js';
import { initFloatingWindow } from './float_window.js';

export function initTreemapFloat() {
  initFloatingWindow('treemap', {
    size: { w: 420, h: 320 },
    home: (free, w, h) => ({ x: free.x1, y: free.y2 - h }),   // the bottom left
    onShow: open => { if (State.floatTreemap) State.floatTreemap.setOpen(open); },   // it draws only while it is open
  });
}
