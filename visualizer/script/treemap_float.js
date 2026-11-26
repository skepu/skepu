// treemap_float.js — the floating Time-Spent Diagram of index-beta.html (float_window.js); the memory diagram (MemoryOverlay.js) covers it.
import { State } from './state.js';
import { initFloatingWindow } from './float_window.js';

export function initTreemapFloat() {
  initFloatingWindow('treemap', {
    size: { w: 420, h: 320 },
    home: (free, w, h) => ({ x: free.x1, y: free.y2 - h }),   // the bottom left
    onShow: open => { if (State.floatTreemap) State.floatTreemap.setOpen(open); },   // it draws only while it is open
  });
}
