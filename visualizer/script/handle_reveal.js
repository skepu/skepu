// handle_reveal.js — index-beta.html: the handles on the edges of the floating views (.edge-tab, .edge-line) and the corner button show only while the
// pointer is near them, and during a drag. The class `near` is what the style looks for.

/** Whether a point is within `reach` of a rectangle ({ left, right, top, bottom }). */
export function isNear(x, y, rect, reach) {
  return x >= rect.left - reach && x <= rect.right + reach && y >= rect.top - reach && y <= rect.bottom + reach;
}

export const REVEAL_REACH_PX = 40;

export function initHandleReveal() {
  const handles = () => document.querySelectorAll('.edge-tab, .edge-line, #corner-toggle');
  let dragging = false, x = -1e4, y = -1e4;
  function update() {
    handles().forEach(el => {
      const box = el.getBoundingClientRect();
      el.classList.toggle('near', box.width > 0 && (dragging && el.classList.contains('near') || isNear(x, y, box, REVEAL_REACH_PX)));
    });
  }
  const schedule = update;   // a handful of elements: no need to wait for a frame
  document.addEventListener('pointermove', e => { x = e.clientX; y = e.clientY; schedule(); });
  document.addEventListener('pointerdown', () => { dragging = true; });
  document.addEventListener('pointerup', () => { dragging = false; schedule(); });
  document.addEventListener('pointercancel', () => { dragging = false; schedule(); });
  document.addEventListener('pointerleave', () => { x = y = -1e4; schedule(); });
}
