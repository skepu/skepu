// legend_place.js — the place of the floating legend (legend_float.js) as a setting, and where it may lie.

export const GAP = 10;   // from the edges of the container

export const CORNERS = ['tl', 'tr', 'bl', 'br'];

/** The top of what is below the menu bar `free.bar` ({ x1, y1, x2, y2 }) in the free area; its top without a bar. */
export const belowBar = free => free.bar ? free.bar.y2 + GAP : free.y1;

/**
 * Parses a place setting. "x,y,v": free (v 1: vertical). "corner:tl" (tl, tr, br), "corner:tl:v" (tl, bl): in a corner of the free area.
 * "edge:top" (top, bottom), "edge:left": along an edge, vertical on the left. "side:top:0.40" (top, bottom), "side:left:0.40:v": that far
 * along a side. Null: the legend's own place (bottom left) or a malformed value.
 */
export function parsePlace(text) {
  let m = /^corner:(tl|tr|br)$/.exec(text || '');
  if (m) return { corner: m[1], vertical: false };
  m = /^corner:(tl|bl):v$/.exec(text || '');
  if (m) return { corner: m[1], vertical: true };
  m = /^edge:(top|bottom|left)$/.exec(text || '');
  if (m) return { edge: m[1], vertical: m[1] === 'left' };
  m = /^side:(top|bottom):([01](?:\.\d+)?)$/.exec(text || '');
  if (m) return { side: m[1], at: Math.min(1, +m[2]), vertical: false };
  m = /^side:left:([01](?:\.\d+)?):v$/.exec(text || '');
  if (m) return { side: 'left', at: Math.min(1, +m[1]), vertical: true };
  m = /^(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),([01])$/.exec(text || '');
  return m ? { x: +m[1], y: +m[2], vertical: m[3] === '1' } : null;
}

export function formatPlace(place) {
  if (!place) return '';
  if (place.side) return `side:${place.side}:${place.at.toFixed(3)}${place.vertical ? ':v' : ''}`;
  if (place.edge) return `edge:${place.edge}`;
  if (place.corner) return place.vertical ? `corner:${place.corner}:v` : place.corner === 'bl' ? '' : `corner:${place.corner}`;
  return `${Math.round(place.x)},${Math.round(place.y)},${place.vertical ? 1 : 0}`;
}

/** Identifies where a docked place is, for telling whether it is the same one. */
export function dockKey(place) {
  if (place.side) return `side:${place.side}`;
  return place.edge ? `edge:${place.edge}` : `${place.vertical ? 'v:' : ''}${place.corner}`;
}

/** The place kept inside a container of `cw` x `ch`: a box of `w` x `h` as it lies on the page (a vertical legend's w and h are swapped). */
export function clampPlace(place, w, h, cw, ch) {
  return {
    x: Math.max(GAP, Math.min(place.x, cw - w - GAP)),
    y: Math.max(GAP, Math.min(place.y, ch - h - GAP)),
    vertical: place.vertical,
  };
}

/**
 * The dock of a box at (`x`, `y`) of size `w` x `h`, or null. A box corner within `reach` of the same corner of `free` ({ x1, y1, x2, y2 })
 * docks there (nearest wins); both corners of an edge dock to the edge. A box reaching past the area is at that side. `tl` is below the menu
 * bar; the area ends at the source browser and timeline. A vertical box docks only at the left corners, by its corners as it lies.
 *
 * With `free.bar`, a box on or below it counts as that near the top left corner as from the left; one at the bar's right end docks at the start
 * of the top side, which the layout keeps beside the bar (dock_manager.js).
 */
export function decideDock(x, y, w, h, free, reach, vertical, sides) {
  const distance = {};
  for (const corner of vertical ? ['tl', 'bl'] : CORNERS)
    distance[corner] = Math.hypot(
      corner[1] === 'l' ? Math.max(0, x - free.x1) : Math.max(0, free.x2 - (x + w)),
      corner[0] === 't' ? Math.max(0, y - (corner === 'tl' ? belowBar(free) : free.y1)) : Math.max(0, free.y2 - (y + h)));
  const end = free.bar && !vertical ? Math.hypot(x - free.bar.x2 - GAP, Math.max(0, y - free.y1)) : Infinity;
  const beside = end <= reach && end < distance.tl;
  if (beside) distance.tl = end;
  const near = corner => distance[corner] !== undefined && distance[corner] <= reach;
  // edges for two near corners: top and bottom (left if vertical) for a turnable box, also left and right otherwise (`sides`)
  const pairs = vertical ? [['left', 'tl', 'bl']] : [['top', 'tl', 'tr'], ['bottom', 'bl', 'br'], ...(sides ? [['left', 'tl', 'bl'], ['right', 'tr', 'br']] : [])];
  let held = null, heldDistance = Infinity;
  for (const [edge, a, b] of pairs)
    if (!(beside && edge === 'left') && near(a) && near(b) && distance[a] + distance[b] < heldDistance) { held = edge; heldDistance = distance[a] + distance[b]; }
  if (held) return { edge: held, vertical: !!vertical };
  let best = null;
  for (const corner of Object.keys(distance)) if (near(corner) && (!best || distance[corner] < distance[best])) best = corner;
  if (best === 'tl' && beside) return { side: 'top', at: 0, vertical: false };
  return best && { corner: best, vertical: !!vertical };
}

/**
 * The side of the free area that a box lying at (`x`, `y`) with the size `w` x `h` is docked to away from its corners, or null: the nearest of `sides`
 * within `reach` of the box's own side (or past it). { side, at }: `at` is how far along the side it is, 0 to 1.
 */
export function decideSide(x, y, w, h, free, reach, sides) {
  const distance = { top: y - free.y1, bottom: free.y2 - (y + h), left: x - free.x1, right: free.x2 - (x + w) };
  const side = sides.filter(s => distance[s] <= reach).sort((a, b) => distance[a] - distance[b])[0];
  if (!side) return null;
  const flat = side === 'top' || side === 'bottom';
  const travel = flat ? free.x2 - free.x1 - w : free.y2 - free.y1 - h, along = flat ? x - free.x1 : y - free.y1;
  return { side, at: travel > 0 ? Math.max(0, Math.min(1, along / travel)) : 0 };
}

/** The length of a docked box that is held between two corners (its width, unturned), or null for one held by one. */
export function dockSpan(place, free) {
  if (!place.edge) return null;
  return place.edge === 'left' ? free.y2 - free.y1 : free.x2 - free.x1;
}

/** The top left of a docked box of `w` x `h` (as it is before it is turned: a vertical one lies `h` wide and `w` high). */
export function dockPlace(place, free, w, h) {
  if (place.side) {
    // as on the page: a vertical box lies `h` wide and `w` high
    const [pw, ph] = place.vertical ? [h, w] : [w, h];
    const x = free.x1 + place.at * Math.max(0, free.x2 - free.x1 - pw), y = free.y1 + place.at * Math.max(0, free.y2 - free.y1 - ph);
    return { x: place.side === 'left' ? free.x1 : place.side === 'right' ? free.x2 - pw : x, y: place.side === 'top' ? free.y1 : place.side === 'bottom' ? free.y2 - ph : y };
  }
  if (place.edge) return { x: place.edge === 'right' ? free.x2 - w : free.x1, y: place.edge === 'bottom' ? free.y2 - h : free.y1 };
  if (place.vertical) return { x: free.x1, y: place.corner === 'tl' ? free.y1 : free.y2 - w };
  return dockPosition(place.corner, free, w, h);
}

/** Where a box of `w` x `h` lies in a corner of the free area. */
export function dockPosition(corner, free, w, h) {
  return { x: corner[1] === 'l' ? free.x1 : free.x2 - w, y: corner[0] === 't' ? free.y1 : free.y2 - h };
}

/**
 * Parses the place of a view that never turns (info panel): all corners, edges and sides, no "v"; "pane": fused to the bottom of the source
 * browser; "tab": a tab of it. Null if malformed.
 */
export function parseDockSetting(text) {
  if (text === 'pane') return { pane: true, vertical: false };
  if (text === 'tab') return { tab: true, vertical: false };
  let m = /^corner:(tl|tr|bl|br)$/.exec(text || '');
  if (m) return { corner: m[1], vertical: false };
  m = /^edge:(top|bottom|left|right)$/.exec(text || '');
  if (m) return { edge: m[1], vertical: false };
  m = /^side:(top|bottom|left|right):([01](?:\.\d+)?)$/.exec(text || '');
  if (m) return { side: m[1], at: Math.min(1, +m[2]), vertical: false };
  m = /^(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)$/.exec(text || '');
  return m ? { x: +m[1], y: +m[2], vertical: false } : null;
}

export function formatDockSetting(place) {
  if (place.tab) return 'tab';
  if (place.pane) return 'pane';
  if (place.side) return `side:${place.side}:${place.at.toFixed(3)}`;
  if (place.edge) return `edge:${place.edge}`;
  if (place.corner) return `corner:${place.corner}`;
  return `${Math.round(place.x)},${Math.round(place.y)}`;
}
