// pack_edges.js — the dependences of one node of Circle Packing, as arcs between its circle and those of the others. Pure: no DOM.
'use strict';

const BOW = 0.18;       // how far an arc bends from the straight line, of the line's length
const HEAD_PX = 8;      // the length of an arrowhead on the screen
const NEAR_PX = 24;     // rims nearer than this on the screen leave no room for an arc between them
const NEAR_REACH = 0.45;   // of the radius from a centre: where the arc then ends, inside the circle

/**
 * Node id -> its dependences [{ source, target }], from the edges of a graph ([{ data: { source, target, type } }]). One for each pair and direction;
 * none from a node to itself.
 */
export function indexDependences(edges) {
  const index = new Map(), seen = new Set();
  for (const { data: { source, target, type } } of edges) {
    const key = source + '>' + target;
    if (!type?.endsWith('-dep') || source === target || seen.has(key)) continue;
    seen.add(key);
    const edge = { source, target };
    for (const id of [source, target]) {
      if (!index.has(id)) index.set(id, []);
      index.get(id).push(edge);
    }
  }
  return index;
}

/**
 * The arc from the rim of the circle `from` to that of `to` ({ x, y, r }), or from inside them if they are neighbours, bent to the right of its direction,
 * so that arcs both ways between two circles lie apart: { line, head } as path data, the head of the same size on the screen at zoom `k`. null for circles
 * with one centre.
 */
export function dependenceArc(from, to, k) {
  const dx = to.x - from.x, dy = to.y - from.y, length = Math.hypot(dx, dy);
  if (!length) return null;
  const bend = { x: (from.x + to.x) / 2 - dy * BOW, y: (from.y + to.y) / 2 + dx * BOW };
  const toward = (a, b) => { const l = Math.hypot(b.x - a.x, b.y - a.y) || 1; return { x: (b.x - a.x) / l, y: (b.y - a.y) / l }; };
  const reach = (length - from.r - to.r) * k < NEAR_PX ? NEAR_REACH : 1;
  const rim = c => { const u = toward(c, bend); return { x: c.x + u.x * c.r * reach, y: c.y + u.y * c.r * reach }; };
  const start = rim(from), tip = rim(to), u = toward(bend, tip), size = HEAD_PX / k;
  const base = { x: tip.x - u.x * size, y: tip.y - u.y * size };
  const at = p => `${+p.x.toFixed(3)},${+p.y.toFixed(3)}`;
  const side = s => ({ x: base.x - u.y * s, y: base.y + u.x * s });
  return { line: `M${at(start)} Q${at(bend)} ${at(base)}`, head: `M${at(tip)} L${at(side(size / 2))} L${at(side(-size / 2))} Z` };
}
