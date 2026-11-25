// free_cut.js — the graph is fitted to the part of its element that the floating views leave free. A docked legend or info panel takes a corner or an edge of
// that part; what is left is a rectangle again.

/**
 * `rect` ({ x1, y1, x2, y2 }) without the view `b` (the same shape) docked as `dock`: 'edge:top|bottom|left|right' and 'side:…' take a band along that edge; 'corner:tl|tr|bl|br'
 * takes a band along the top or bottom, or along the left or right, whichever leaves more. `gap` is kept free around the view. Other docks leave `rect` as it is.
 */
export function cutFree(rect, b, dock, gap) {
  const [kind, where] = String(dock || '').split(':');
  const cuts = {
    top:    r => ({ ...r, y1: Math.max(r.y1, b.y2 + gap) }),
    bottom: r => ({ ...r, y2: Math.min(r.y2, b.y1 - gap) }),
    left:   r => ({ ...r, x1: Math.max(r.x1, b.x2 + gap) }),
    right:  r => ({ ...r, x2: Math.min(r.x2, b.x1 - gap) }),
  };
  if (kind === 'edge' || kind === 'side') return cuts[where] ? cuts[where](rect) : rect;
  if (kind === 'corner' && where && where.length === 2) {
    const across = cuts[where[0] === 't' ? 'top' : 'bottom'](rect), along = cuts[where[1] === 'l' ? 'left' : 'right'](rect);
    const area = r => Math.max(0, r.x2 - r.x1) * Math.max(0, r.y2 - r.y1);
    return area(along) > area(across) ? along : across;
  }
  return rect;
}
