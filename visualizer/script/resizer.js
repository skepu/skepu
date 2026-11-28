// resizer.js — a bar that is dragged to change the size of a pane (the gutter between the graph and the right pane, the bar between the source
// and the info pane), for SkeVU and the designer. The pointer drags it; the arrow keys move it when it has the focus.

/**
 * @param {HTMLElement} bar
 * @param {object} options
 * @param {'x'|'y'} options.axis      'x': a bar between panes side by side; 'y': one above the other
 * @param {number}  [options.direction=-1]  -1: moving the bar left (x) or up (y) makes the pane larger; 1: the other way
 * @param {function} options.size     () => the size of the pane now, in px
 * @param {function} options.setSize  (px) => set the size of the pane (the bar clamps it between `min` and `max`)
 * @param {number}  [options.min=0]
 * @param {function} [options.max]    () => the largest size, in px
 * @param {number}  [options.step=30] the size that an arrow key changes it by
 * @param {function} [options.onStart]  a drag begins
 * @param {function} [options.onEnd]    a drag ends, or a key moved the bar
 * @param {function} [options.onHide]   (sizeBefore) the pane was dragged to the window edge (HIDE_EDGE_PX) while shrinking: close it;
 *                                      `sizeBefore`: its size when the drag began
 * @param {function} [options.onFill]   the pane was dragged to the opposite edge and has its size from before the drag again: let it fill the window
 * @param {function} [options.isFilled] () => whether it does; a drag away from that edge, or the shrinking key, then calls `onRestore`
 * @param {function} [options.onRestore]
 */
/** How near the edge of the window a drag must be to mean closing the pane. */
export const HIDE_EDGE_PX = 12;

/**
 * Whether `pos` (clientX or clientY) in a window `length` px long is at the edge that shrinks the pane: the far one for `direction` -1.
 */
export function atHideEdge(pos, length, direction) {
  return direction < 0 ? pos >= length - HIDE_EDGE_PX : pos <= HIDE_EDGE_PX;
}

export function attachResizer(bar, options) {
  var horizontal = options.axis === 'x';
  var direction  = options.direction == null ? -1 : options.direction;
  var min = options.min || 0;
  var step = options.step || 30;
  var clamp = function(px) { return Math.round(Math.max(min, Math.min(px, options.max ? options.max() : Infinity))); };

  bar.setAttribute('role', 'separator');
  bar.setAttribute('aria-orientation', horizontal ? 'vertical' : 'horizontal');
  bar.tabIndex = 0;
  bar.style.touchAction = 'none';

  var filled = function() { return !!options.isFilled && options.isFilled(); };

  bar.addEventListener('pointerdown', function(event) {
    event.preventDefault();
    var start = horizontal ? event.clientX : event.clientY, startSize = options.size();
    var restSize = startSize;   // the one it has when not filling the window
    bar.setPointerCapture(event.pointerId);
    document.body.style.cursor = horizontal ? 'col-resize' : 'ns-resize';
    if (options.onStart) options.onStart();
    function move(e) {
      var pos = horizontal ? e.clientX : e.clientY;
      var length = horizontal ? window.innerWidth : window.innerHeight;
      var atFarEdge = !!options.onFill && atHideEdge(pos, length, -direction);
      if (filled()) {
        if (atFarEdge) return;
        options.onRestore();
        restSize = options.size();
      } else if (atFarEdge) {
        options.setSize(startSize);
        void bar.offsetHeight;        // applied while the styles of a drag hold, so that the pane does not slide there
        up();
        options.onFill();
        return;
      }
      if (options.onHide && atHideEdge(pos, length, direction)) {
        up();
        options.onHide(restSize);   // it slides away from the size it has now
        return;
      }
      options.setSize(clamp(startSize + direction * (pos - start)));
    }
    function up() {
      bar.removeEventListener('pointermove', move);
      bar.removeEventListener('pointerup', up);
      bar.removeEventListener('pointercancel', up);
      document.body.style.cursor = '';
      if (options.onEnd) options.onEnd();
    }
    bar.addEventListener('pointermove', move);
    bar.addEventListener('pointerup', up);
    bar.addEventListener('pointercancel', up);
  });

  bar.addEventListener('keydown', function(event) {
    var grow = horizontal ? 'ArrowLeft' : 'ArrowUp', shrink = horizontal ? 'ArrowRight' : 'ArrowDown';
    if (event.key !== grow && event.key !== shrink) return;
    event.preventDefault();
    var more = (event.key === grow) === (direction < 0);       // does the key make the pane larger
    if (filled()) { if (!more) options.onRestore(); return; }
    options.setSize(clamp(options.size() + (more ? step : -step)));
    if (options.onEnd) options.onEnd();
  });
}
