// note_place.js — where a new note goes in a graph that is not laid out again. Pure: no DOM.
'use strict';

export const GAP = 24;
const MARGIN = 4;   // between boxes
const STEPS = 5;    // places tried away from the node, on each side

const overlaps = (a, b) => a.x1 < b.x2 + MARGIN && b.x1 < a.x2 + MARGIN && a.y1 < b.y2 + MARGIN && b.y1 < a.y2 + MARGIN;

/** Whether no `taken` box covers a box of `size` with the centre `c`. */
function isFree(c, size, taken) {
  const box = { x1: c.x - size.w / 2, x2: c.x + size.w / 2, y1: c.y - size.h / 2, y2: c.y + size.h / 2 };
  return !taken.some(t => overlaps(box, t));
}

/**
 * The centre of a free box of `size` for a node of the region that has the box `region`: inside it, from the upper right, else beside it, where the region
 * grows to. `taken` and `vertical` as for freeSpot().
 */
export function freeSpotInside(region, size, taken, vertical) {
  const w = size.w / 2, h = size.h / 2;
  for (let y = region.y1 + h + MARGIN; y <= region.y2 - h - MARGIN; y += h)
    for (let x = region.x2 - w - MARGIN; x >= region.x1 + w + MARGIN; x -= w)
      if (isFree({ x, y }, size, taken)) return { x, y };
  return freeSpot(region, size, taken, vertical);
}

/**
 * The centre of a free box of `size` ({ w, h }) near the box `anchor` ({ x1, y1, x2, y2 }): beside it and a little further along the ranks, where a child
 * would be, or the nearest such place that none of the `taken` boxes covers. `vertical`: the ranks go down.
 */
export function freeSpot(anchor, size, taken, vertical) {
  // `a` is across the ranks, `r` along them
  const [a, r, wide, high] = vertical ? ['x', 'y', size.w, size.h] : ['y', 'x', size.h, size.w];
  const mid = (anchor[r + '1'] + anchor[r + '2']) / 2;
  const at = (across, along) => ({ [a]: across, [r]: along });
  const places = [];
  for (let i = 0; i < STEPS; i++)
    for (const j of [1, 0, 2, -1, 3])
      for (const side of [1, -1]) {
        const edge = side > 0 ? anchor[a + '2'] : anchor[a + '1'];
        places.push({ cost: Math.hypot(i * (wide + GAP), (j - 1) * (high + GAP / 2)) + (side < 0 ? 1 : 0),
          centre: at(edge + side * (GAP + wide / 2 + i * (wide + GAP)), mid + j * (high + GAP / 2)) });
      }
  places.sort((p, q) => p.cost - q.cost);
  const found = places.find(p => isFree(p.centre, size, taken));
  // all taken: past everything
  return found ? found.centre : at(Math.max(anchor[a + '2'], ...taken.map(t => t[a + '2'])) + GAP + wide / 2, mid + high + GAP / 2);
}

const meets = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;

/**
 * Where a window of `size` ({ w, h }) goes on a `page` ({ width, height }) by the node at `node` ({ left, top, right, bottom }): { x, y }, right of the
 * node, else left of it, below or above, if that is clear of the `avoid` boxes; else the clear place along their edges that is nearest to the node.
 */
export function windowSpot(node, size, page, avoid = []) {
  const { w, h } = size;
  const at = (x, y) => {
    const left = Math.max(0, Math.min(x, page.width - w)), top = Math.max(0, Math.min(y, page.height - h));
    return { left, top, right: left + w, bottom: top + h };
  };
  const right = node.right + GAP / 2, left = node.left - GAP / 2 - w, below = node.bottom + GAP / 2, above = node.top - GAP / 2 - h;
  const beside = [at(right, node.top), at(left, node.top), at(node.left, below), at(node.left, above)];
  const clear = p => !avoid.some(b => meets(p, b));
  const free = p => clear(p) && !meets(p, node);
  const xs = [right, left, node.left, ...avoid.flatMap(b => [b.left - GAP / 2 - w, b.right + GAP / 2])];
  const ys = [node.top, below, above, ...avoid.flatMap(b => [b.top - GAP / 2 - h, b.bottom + GAP / 2])];
  const away = p => Math.hypot(p.left + w / 2 - (node.left + node.right) / 2, p.top + h / 2 - (node.top + node.bottom) / 2);
  const along = xs.flatMap(x => ys.map(y => at(x, y))).filter(free).sort((p, q) => away(p) - away(q));
  const found = beside.find(free) ?? along[0] ?? beside.find(clear) ?? beside[0];
  return { x: found.left, y: found.top };
}
