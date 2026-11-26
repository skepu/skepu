// free_cut.js — the graph is fitted to the part of its element that the floating views leave free. Each docked view takes a band of that part; what is
// left is a rectangle again.

/**
 * `rect` ({ x1, y1, x2, y2 }) without the view `b` (the same shape) docked as `dock`. 'edge:top|bottom|left|right' takes a band along that edge.
 * 'corner:tl|tr|bl|br' takes a band along the top or bottom, or along the left or right, and 'side:…' a band along that side or from the view to one of
 * its ends: whichever lets what has the `shape` ({ w, h }) be larger, then whichever leaves more. `gap` is kept free around the view. Other docks leave
 * `rect` as it is.
 */
export function cutFree(rect, b, dock, gap, shape) {
  const [kind, where] = String(dock || '').split(':');
  const cuts = {
    top:    r => ({ ...r, y1: Math.max(r.y1, b.y2 + gap) }),
    bottom: r => ({ ...r, y2: Math.min(r.y2, b.y1 - gap) }),
    left:   r => ({ ...r, x1: Math.max(r.x1, b.x2 + gap) }),
    right:  r => ({ ...r, x2: Math.min(r.x2, b.x1 - gap) }),
  };
  const size = r => ({ w: Math.max(0, r.x2 - r.x1), h: Math.max(0, r.y2 - r.y1) });
  const zoom = r => shape?.w > 0 && shape.h > 0 ? Math.min(size(r).w / shape.w, size(r).h / shape.h) : 0;
  const area = r => size(r).w * size(r).h;
  const best = sides => sides.map(side => cuts[side](rect)).reduce((a, r) => (zoom(r) - zoom(a) || area(r) - area(a)) > 0 ? r : a);
  if (kind === 'edge') return cuts[where] ? cuts[where](rect) : rect;
  if (kind === 'side') return cuts[where] ? best([where, ...(where === 'top' || where === 'bottom' ? ['left', 'right'] : ['top', 'bottom'])]) : rect;
  if (kind === 'corner' && where && where.length === 2) return best([where[0] === 't' ? 'top' : 'bottom', where[1] === 'l' ? 'left' : 'right']);
  return rect;
}
