// info_place.js — the size and the grip of the floating info panel (info_float.js).

export const MIN_W = 220, MIN_H = 120;

/** "w,h" to { w, h }; null if malformed. */
export function parseSize(text) {
  const m = /^(\d+),(\d+)$/.exec(text || '');
  return m ? { w: +m[1], h: +m[2] } : null;
}

/**
 * The panel's size in a place: an edge fixes one dimension to the free area. Docked it fits that area; floating it fits `page` ({ w, h }), if
 * given, so that heading and grip stay in the window.
 */
export function sizeIn(place, size, free, page) {
  const w = place.edge === 'top' || place.edge === 'bottom' ? free.x2 - free.x1 : size.w;
  const h = place.edge === 'left' || place.edge === 'right' ? free.y2 - free.y1 : size.h;
  const room = place.corner || place.edge || place.side ? { w: free.x2 - free.x1, h: free.y2 - free.y1 } : page;
  return { w: Math.min(Math.max(MIN_W, w), room?.w ?? Infinity), h: Math.min(Math.max(MIN_H, h), room?.h ?? Infinity) };
}

/** Whether the panel's content lies at the bottom of its box, where it is lower than that. */
export const lowAnchored = place => !!(place.pane || place.corner?.startsWith('b') || place.edge === 'bottom' || place.side === 'bottom');

/** The corner of the panel that the size grip is at, away from where the panel is held: 'tl', 'tr', 'bl' or 'br'. */
export function gripCorner(place) {
  if (place.corner) return (place.corner[0] === 't' ? 'b' : 't') + (place.corner[1] === 'l' ? 'r' : 'l');
  const side = place.edge || place.side;
  if (side === 'bottom') return 'tr';
  if (side === 'right') return 'bl';
  return 'br';
}

/** The panel stays in the source browser's lower part (zone) and nearer than REACH_PX to it (hold) once it is there; `box` is { left, right, top, bottom }. */
export const PANE_ZONE = 0.66, PANE_HOLD = 0.5, PANE_REACH_PX = 24;

/** Whether the pointer fuses the panel to the bottom of the source browser `box`: in its lower third, then until above its middle or outside. */
export function paneDrag(x, y, box, held) {
  if (!box) return false;
  const height = box.bottom - box.top;
  if (held) return x >= box.left - PANE_REACH_PX && x <= box.right + PANE_REACH_PX && y >= box.top + PANE_HOLD * height && y <= box.bottom + PANE_REACH_PX;
  return x >= box.left && x <= box.right && y >= box.top + PANE_ZONE * height && y <= box.bottom;
}

/** The height of the panel fused to the source browser: as set, within the least and what leaves `codeMin` of the browser's height for the code. */
export function paneHeight(wanted, browserHeight, codeMin) {
  return Math.round(Math.max(MIN_H, Math.min(wanted, browserHeight - codeMin)));
}

