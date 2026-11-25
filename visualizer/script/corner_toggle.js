// corner_toggle.js — index-beta.html: the source browser and the timeline meet at the bottom right. The button at the middle of the line where they touch
// says which of them reaches the corner of the window; a click gives it to the other. Setting 'corner': source | timeline.
import { State } from './state.js';
import { saveSettings } from './settings.js';

export function initCornerToggle() {
  const button = document.getElementById('corner-toggle');
  const container = document.querySelector('.outer_container');
  const right = document.getElementById('right_pane');
  const gantt = document.getElementById('gantt-pane');
  if (!button || !container || !right || !gantt) return;

  const timelineHasIt = () => State.settings.get('corner') === 'timeline';

  function update() {
    document.documentElement.classList.toggle('corner-timeline', timelineHasIt());
    button.title = timelineHasIt() ? 'The source browser reaches the corner' : 'The timeline reaches the corner';
    const r = right.getBoundingClientRect(), g = gantt.getBoundingClientRect(), c = container.getBoundingClientRect();
    // the views at the first load are held off-screen and slide in: their places are not final
    const settled = !/\b(hold|enter)-(timeline|source)\b/.test(document.documentElement.className);
    const shown = settled && r.width > 0 && r.height > 0 && g.width > 0 && g.height > 0;
    button.hidden = !shown;
    if (!shown) return;
    // the line between them: vertical beside the timeline, or horizontal under the source browser
    const x = timelineHasIt() ? r.left + r.width / 2 : (g.right + r.left) / 2;
    const y = timelineHasIt() ? (r.bottom + g.top) / 2 : g.top + g.height / 2;
    button.style.left = (x - c.left) + 'px';
    button.style.top = (y - c.top) + 'px';
  }

  button.addEventListener('click', () => {
    State.settings.set('corner', timelineHasIt() ? 'source' : 'timeline');
    saveSettings();
    update();
  });
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(update);
    [container, right, gantt].forEach(el => observer.observe(el));
  }
  window.addEventListener('resize', update);
  State.settings.onChange(keys => { if (keys.includes('corner')) update(); });
  new MutationObserver(update).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  new MutationObserver(update).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  update();
}
