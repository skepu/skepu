// quick_tip.js — the flyout of the quick buttons (#tools): label and event count below the button under the pointer or focus.
import { glyphInfo } from './settings.js';

const QUICK = '.node-type, .quick-action';
const isQuick = el => el.matches?.(QUICK);
const LOCKED = '⊘';   // the reason of a lock goes to screen readers
const OPEN_DELAY_MS = 350;
const CLOSE_DELAY_MS = 120;
const LINGER_MS = 500;   // after a flyout closed, the next opens at once within this time

export function initQuickTip() {
  const tip = document.getElementById('quick-tip');
  const group = document.getElementById('bar-group');
  if (!tip || !group) return;
  const label = tip.querySelector('.qt-label'), count = tip.querySelector('.qt-count');
  let openTimer = 0, closeTimer = 0, closedAt = 0, current = null;

  const place = btn => {
    const info = glyphInfo(btn);
    label.textContent = info.label;
    count.textContent = info.reason ? LOCKED : info.state || (info.count === null ? '' : info.count.toLocaleString('en-US'));
    count.setAttribute('aria-label', info.reason);
    tip.classList.toggle('qt-reason', !!info.reason);
    const bar = group.getBoundingClientRect(), r = btn.getBoundingClientRect();
    const x = r.left - bar.left + r.width / 2 - tip.offsetWidth / 2;
    const max = document.documentElement.clientWidth - bar.left - tip.offsetWidth - 8;
    const left = Math.max(0, Math.min(x, max));
    tip.style.left = left + 'px';
    tip.style.setProperty('--qt-arrow', (r.left - bar.left + r.width / 2 - left) + 'px');
  };
  const show = btn => {
    clearTimeout(closeTimer);
    current = btn;
    place(btn);
    tip.classList.add('open');
    tip.setAttribute('aria-hidden', 'false');
  };
  const hide = () => {
    clearTimeout(openTimer);
    clearTimeout(closeTimer);
    closeTimer = setTimeout(() => {
      if (tip.classList.contains('open')) closedAt = Date.now();
      tip.classList.remove('open');
      tip.setAttribute('aria-hidden', 'true');
      current = null;
    }, CLOSE_DELAY_MS);
  };
  const enter = btn => {
    clearTimeout(openTimer);
    clearTimeout(closeTimer);
    if (tip.classList.contains('open') || Date.now() - closedAt < LINGER_MS) show(btn);
    else openTimer = setTimeout(() => show(btn), OPEN_DELAY_MS);
  };

  // the capture phase sees pointerenter and pointerleave of every element inside a button too: only the button itself counts
  group.addEventListener('pointerenter', e => { if (isQuick(e.target)) enter(e.target); }, true);
  group.addEventListener('pointerleave', e => { if (isQuick(e.target)) hide(); }, true);
  group.addEventListener('focusin', e => { const b = e.target.closest?.(QUICK); if (b && b.matches(':focus-visible')) enter(b); });
  group.addEventListener('focusout', e => { if (e.target.closest?.(QUICK)) hide(); });
  // the counts follow the trace and the locks while the flyout is open
  new MutationObserver(() => { if (current && tip.classList.contains('open')) place(current); })
    .observe(group, { attributes: true, subtree: true, attributeFilter: ['data-reason', 'hidden', 'class'] });
}
