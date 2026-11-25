// float_area.js — the part of the container that the menu bar, the source browser and the timeline leave free: where the legend and the info panel dock.
import { GAP } from './legend_place.js';
import { freeRect } from './panzoom.js';

/** In container pixels ({ x1, y1, x2, y2 }), with the margin. */
export function freeArea(container) {
  const f = freeRect(document.getElementById('visualization'), false), cw = container.clientWidth, ch = container.clientHeight;
  return { x1: Math.max(GAP, f ? f.x1 : 0), y1: Math.max(GAP, f ? f.y1 : 0), x2: Math.min(cw - GAP, f ? f.x2 : cw), y2: Math.min(ch - GAP, f ? f.y2 : ch) };
}
