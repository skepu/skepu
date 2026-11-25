// tab_scroll.js — index-beta.html: the tab bar of the code view scrolls sideways; the two buttons beside it (shown only when it overflows) step along it, a
// wheel over it scrolls it, and the tab that becomes active is brought into view.

/** What the bar can do: whether it overflows, and whether it is at either end. */
export function scrollState(scrollLeft, clientWidth, scrollWidth) {
  return { scrollable: scrollWidth > clientWidth + 1, atStart: scrollLeft <= 0, atEnd: scrollLeft + clientWidth >= scrollWidth - 1 };
}

/** The scroll position that shows a tab ({ left, right } in the bar's content) in the view with `margin` around it; unchanged if it is in view already. */
export function scrollToReveal(scrollLeft, viewWidth, tab, margin) {
  if (tab.left - margin < scrollLeft) return Math.max(0, tab.left - margin);
  if (tab.right + margin > scrollLeft + viewWidth) return tab.right + margin - viewWidth;
  return scrollLeft;
}

export const STEP_FRACTION = 0.66;   // of the bar's width, for a click on a button

export function initTabScroll() {
  const bar = document.getElementById('cpp_tab_bar');
  const strip = document.getElementById('cpp_tab_strip');
  const prev = document.getElementById('cpp-tabs-prev'), next = document.getElementById('cpp-tabs-next');
  if (!bar || !strip || !prev || !next) return;

  function update() {
    const s = scrollState(bar.scrollLeft, bar.clientWidth, bar.scrollWidth);
    strip.classList.toggle('scrollable', s.scrollable);
    prev.disabled = s.atStart;
    next.disabled = s.atEnd;
  }
  const step = dir => bar.scrollBy({ left: dir * bar.clientWidth * STEP_FRACTION, behavior: 'smooth' });
  prev.addEventListener('click', () => step(-1));
  next.addEventListener('click', () => step(1));
  bar.addEventListener('wheel', e => {
    if (!scrollState(bar.scrollLeft, bar.clientWidth, bar.scrollWidth).scrollable || Math.abs(e.deltaX) >= Math.abs(e.deltaY)) return;
    e.preventDefault();
    bar.scrollLeft += e.deltaY;
  }, { passive: false });
  bar.addEventListener('scroll', update);

  function revealActive() {
    const tab = bar.querySelector('.cpp-tab.active');
    if (!tab) return;
    const left = scrollToReveal(bar.scrollLeft, bar.clientWidth, { left: tab.offsetLeft, right: tab.offsetLeft + tab.offsetWidth }, 8);
    if (left !== bar.scrollLeft) bar.scrollTo({ left, behavior: 'smooth' });
  }
  // tabs come and go with the trace; the active one changes by its class
  new MutationObserver(records => {
    update();
    if (records.some(r => r.type === 'childList' || (r.type === 'attributes' && r.target.classList.contains('active')))) revealActive();
  }).observe(bar, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(update).observe(bar);
  window.addEventListener('resize', update);
  update();
}
