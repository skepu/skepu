// pane_fill.js — index-beta.html and the designer: the source browser or the timeline fills the window under the menu bar; the other one, the graph and the
// floating views are hidden (beta.css). Not stored.
import { State } from './state.js';
import { holdViews } from './panzoom.js';
import { shortcutsOpen } from './shortcuts.js';

const PANES = { source: 'the source browser', timeline: 'the timeline' };

let filled = null;

/** 'source', 'timeline' or null. */
export const filledPane = () => filled;

/** Whether a change of settings asks for a view that is hidden, or opens or closes a pane, while `pane` fills the window. */
export function endsFill(pane, key, value) {
  if (key === 'source-open' || key === 'gantt-open' || key === 'graph-mode') return true;
  if (key.endsWith('-open')) return !!value;
  // a view dragged or sent to a place that is hidden
  return key.endsWith('-float') && value !== 'pane' && !(value === 'tab' && pane === 'source');
}

function sync() {
  const root = document.documentElement;
  for (const name of Object.keys(PANES)) root.classList.toggle('pane-fill-' + name, filled === name);
  for (const button of document.querySelectorAll('.edge-fill')) {
    const on = filled === button.dataset.pane;
    button.title = on ? 'Restore' : `Fill the window with ${PANES[button.dataset.pane]}`;
    button.setAttribute('aria-label', button.title);
    button.setAttribute('aria-pressed', String(on));
  }
}

export function fillPane(name) {
  if (filled === name) return;
  restorePane();
  holdViews(true);
  filled = name;
  sync();
}

export function restorePane() {
  if (!filled) return;
  filled = null;
  holdViews(false);
  sync();
}

/** Restores a filling pane if it hides the view `name`, which the user has asked for; returns whether it did. */
export function uncover(name) {
  if (!filled || filled === 'source' && State.settings.get(name + '-float') === 'tab') return false;
  restorePane();
  return true;
}

export function initPaneFill() {
  const buttons = document.querySelectorAll('.edge-fill');
  if (!buttons.length) return;
  for (const button of buttons) {
    button.addEventListener('click', () => { if (filled === button.dataset.pane) restorePane(); else fillPane(button.dataset.pane); });
  }
  // the tab strip of a filled source browser starts beside the menu bar, which folds and unfolds
  const bar = document.getElementById('bar-group') ?? document.getElementById('menubar');
  // unrounded: the line before the first tab starts where the bar ends
  const clearBar = () => document.documentElement.style.setProperty('--bar-width', `${bar.getBoundingClientRect().width}px`);
  if (bar) {
    clearBar();
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(clearBar).observe(bar);
  }
  // one press does one thing: the shortcuts dialog and a view that fills the page from a tab are closed first
  document.addEventListener('keydown', e => {
    if (!filled || e.key !== 'Escape' || e.defaultPrevented || shortcutsOpen() || document.querySelector('.float-open.filled')) return;
    e.preventDefault();
    restorePane();
  });
  State.settings.onChange(keys => {
    if (filled && keys.some(key => endsFill(filled, key, State.settings.get(key)))) restorePane();
  });
  sync();
}
