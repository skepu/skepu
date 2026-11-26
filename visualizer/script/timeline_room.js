// timeline_room.js — index-beta.html: the timeline is no higher than what the menu bar, and the legend in its own place under it, leave of the window.

const GAP = 10;   // beta.css: --float-gap, under the timeline, above it and above the legend

/** The most that the timeline can be, px; Infinity on the other pages. */
export function timelineRoom() {
  if (globalThis.document?.documentElement.dataset.profile !== 'beta') return Infinity;
  const bar = document.getElementById('menu-row'), legend = document.getElementById('legend-box');
  if (!bar) return Infinity;
  const own = legend?.offsetHeight && !legend.classList.contains('floating') ? GAP + legend.offsetHeight : 0;
  return Math.floor(window.innerHeight - bar.getBoundingClientRect().bottom - own - 2 * GAP);
}

/** Calls `callback` when the room may have changed. */
export function followTimelineRoom(callback) {
  if (document.documentElement.dataset.profile !== 'beta') return;
  window.addEventListener('resize', callback);
  const legend = document.getElementById('legend-box'), bar = document.getElementById('menu-row');
  if (typeof ResizeObserver !== 'undefined') {
    const sizes = new ResizeObserver(callback);
    for (const view of [legend, bar]) if (view) sizes.observe(view);
  }
  if (legend) new MutationObserver(callback).observe(legend, { attributes: true, attributeFilter: ['class'] });
}
