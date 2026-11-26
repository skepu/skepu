// dock_layout.js — where the docked views of index-beta.html lie so that none covers another. Pure: rectangles in, rectangles out.
//
// An item is { id, dock, w, h, minW, minH, shrink } or { id, fixed: rect }: `dock` is { corner } | { edge } (stretched along it) | { side, at } (on a side,
// `at` of the way along it, 0 to 1); w and h are as it lies on the page. Items come in the order of their priority: each keeps clear of those before it.
// A stretched one comes after all the others whatever its priority, and is shortened to fit between them.

const EPS = 0.5;

const AXES = {
  x: { pos: 'x', len: 'w', min: 'minW', lo: 'x1', hi: 'x2', cross: 'y' },
  y: { pos: 'y', len: 'h', min: 'minH', lo: 'y1', hi: 'y2', cross: 'x' },
};

/** The side or sides that a dock holds a view to. */
const sidesOf = dock => dock.corner ? [dock.corner[0] === 't' ? 'top' : 'bottom', dock.corner[1] === 'l' ? 'left' : 'right'] : [dock.edge || dock.side];
/** The axes along which a docked view can move, those of its sides: a corner view up or down first, so that views in a corner stack. */
const axesOf = dock => [...new Set(sidesOf(dock).map(side => side === 'top' || side === 'bottom' ? 'x' : 'y'))].sort().reverse();

const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));

/** Where an item lies in the free area ({ x1, y1, x2, y2 }) with nothing in its way. */
export function preferredRect(item, free) {
  const { dock } = item, W = free.x2 - free.x1, H = free.y2 - free.y1;
  let { w, h } = item;
  if (dock.edge === 'top' || dock.edge === 'bottom') w = W;
  if (dock.edge === 'left' || dock.edge === 'right') h = H;
  // one that cannot be made smaller starts in the area all the same
  w = Math.min(w, W);
  h = Math.min(h, H);
  const along = dock.side ? dock.at : 0;
  let x = free.x1 + along * Math.max(0, W - w), y = free.y1 + along * Math.max(0, H - h);
  for (const side of sidesOf(dock)) {
    if (side === 'left') x = free.x1;
    if (side === 'right') x = free.x2 - w;
    if (side === 'top') y = free.y1;
    if (side === 'bottom') y = free.y2 - h;
  }
  return { x, y, w, h };
}

/** Whether two rectangles ({ x, y, w, h }) are nearer than `gap` to each other. */
export function collides(a, b, gap) {
  return a.x < b.x + b.w + gap - EPS && b.x < a.x + a.w + gap - EPS && a.y < b.y + b.h + gap - EPS && b.y < a.y + a.h + gap - EPS;
}

const clear = (rect, others, gap) => !others.some(o => collides(rect, o, gap));

/** The position along an axis nearest to the rectangle's at which it is clear of the others and inside the free area, or null. */
function slide(rect, axis, others, free, gap) {
  const a = AXES[axis], lo = free[a.lo], hi = free[a.hi] - rect[a.len], from = rect[a.pos];
  const places = [from, lo, hi, ...others.flatMap(o => [o[a.pos] - gap - rect[a.len], o[a.pos] + o[a.len] + gap])];
  let best = null;
  for (const p of places) {
    if (p < lo - EPS || p > hi + EPS) continue;
    const moved = { ...rect, [a.pos]: p };
    if (clear(moved, others, gap) && (!best || Math.abs(p - from) < Math.abs(best[a.pos] - from))) best = moved;
  }
  return best;
}

/** The rectangle shortened to a gap between the others along an axis: the longest that is at least `min`, the nearest of those as long; or null. */
function shorten(rect, axis, others, free, gap, min) {
  const a = AXES[axis], across = AXES[a.cross];
  const inTheWay = others.filter(o => o[across.pos] < rect[across.pos] + rect[across.len] + gap - EPS && rect[across.pos] < o[across.pos] + o[across.len] + gap - EPS)
    .map(o => [o[a.pos] - gap, o[a.pos] + o[a.len] + gap]).sort((p, q) => p[0] - q[0]);
  const gaps = [];
  let start = free[a.lo];
  for (const [from, to] of inTheWay) {
    if (from > start) gaps.push([start, Math.min(from, free[a.hi])]);
    start = Math.max(start, to);
  }
  if (free[a.hi] > start) gaps.push([start, free[a.hi]]);
  let best = null;
  for (const [from, to] of gaps) {
    const length = Math.min(rect[a.len], to - from);
    if (length < min - EPS) continue;
    const moved = { ...rect, [a.len]: length, [a.pos]: clamp(rect[a.pos], from, to - length) };
    if (!best || length > best[a.len] + EPS || (length > best[a.len] - EPS && Math.abs(moved[a.pos] - rect[a.pos]) < Math.abs(best[a.pos] - rect[a.pos]))) best = moved;
  }
  return best;
}

/** The stretched rectangle further in from its edge, past one of the others, and shortened there; the nearest such place, or null. */
function shortenInward(rect, axis, others, free, gap, min) {
  const a = AXES[axis], c = AXES[a.cross];
  const places = others.flatMap(o => [o[c.pos] - gap - rect[c.len], o[c.pos] + o[c.len] + gap])
    .filter(p => p >= free[c.lo] - EPS && p <= free[c.hi] - rect[c.len] + EPS)
    .sort((p, q) => Math.abs(p - rect[c.pos]) - Math.abs(q - rect[c.pos]));
  for (const p of places) {
    const short = shorten({ ...rect, [c.pos]: p }, axis, others, free, gap, min);
    if (short) return short;
  }
  return null;
}

/** One item clear of the rectangles `others`: along its sides, else shortened there, else further in from them; null if there is no room anywhere. */
function fit(item, rect, others, free, gap) {
  if (clear(rect, others, gap)) return rect;
  const axes = axesOf(item.dock), a = item.dock.edge ? AXES[axes[0]] : null;
  for (const axis of axes) {
    const moved = slide(rect, axis, others, free, gap);
    if (moved) return moved;
  }
  if (item.shrink || a) {
    for (const axis of axes) {
      const short = shorten(rect, axis, others, free, gap, item[AXES[axis].min]);
      if (short) return short;
    }
  }
  if (a) return shortenInward(rect, axes[0], others, free, gap, item[AXES[axes[0]].min]);
  for (const axis of axes) {
    const inward = slide(rect, AXES[axis].cross, others, free, gap);
    if (inward) return inward;
  }
  return null;
}

/**
 * The rectangles of the items, by id: { x, y, w, h, overlap }. `overlap`: there was no room, and it lies where it would with nothing in its way.
 */
export function resolveDocks(items, free, gap) {
  const placed = new Map();
  const others = [];
  const stretched = item => !item.fixed && !!item.dock.edge;
  const ordered = [...items.filter(i => i.fixed), ...items.filter(i => !i.fixed && !stretched(i)), ...items.filter(stretched)];
  for (const item of ordered) {
    if (item.fixed) { placed.set(item.id, { ...item.fixed, overlap: false }); others.push(item.fixed); continue; }
    const wanted = preferredRect(item, free), rect = fit(item, wanted, others, free, gap);
    placed.set(item.id, { ...(rect || wanted), overlap: !rect });
    others.push(rect || wanted);
  }
  return placed;
}

/**
 * The size nearest to `to` (from `from`, which fits) at which `fits(size)` holds, for a size { w, h }: each dimension in turn, to a pixel.
 */
export function largestFit(from, to, fits) {
  const size = { ...from };
  for (const d of ['w', 'h']) {
    if (to[d] <= size[d] || fits({ ...size, [d]: to[d] })) { size[d] = to[d]; continue; }
    let lo = size[d], hi = to[d];
    while (hi - lo > 1) {
      const mid = Math.floor((lo + hi) / 2);
      if (fits({ ...size, [d]: mid })) lo = mid; else hi = mid;
    }
    size[d] = lo;
  }
  return size;
}
