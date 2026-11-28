// float_area.js — the part of the container that the source browser and the timeline leave free: where the floating views dock.
import { GAP } from './legend_place.js';
import { freeRect } from './panzoom.js';

/** In container pixels ({ x1, y1, x2, y2 }), with the margin. `bar` is the menu bar in it, which the docked views keep clear of (dock_manager.js), or null. */
export function freeArea(container) {
  const f = freeRect(document.getElementById('visualization'), false), cw = container.clientWidth, ch = container.clientHeight;
  return { x1: Math.max(GAP, f ? f.x1 : 0), y1: Math.max(GAP, f ? f.y1 : 0), x2: Math.min(cw - GAP, f ? f.x2 : cw), y2: Math.min(ch - GAP, f ? f.y2 : ch), bar: menuBar(container) };
}

function menuBar(container) {
  // on the designer the tools are beside the bar, on one surface with it
  const b = (document.getElementById('bar-group') ?? document.getElementById('menubar'))?.getBoundingClientRect(), c = container.getBoundingClientRect();
  return b?.width > 0 && b.height > 0 ? { x1: b.left - c.left, y1: b.top - c.top, x2: b.right - c.left, y2: b.bottom - c.top } : null;
}
