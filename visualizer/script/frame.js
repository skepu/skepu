// frame.js — what SkeVU and the designer do alike with their pages: the source pane and its gutter, the folding menu bar and the scroll behaviour.
import { State } from './state.js';
import { saveSettings } from './settings.js';
import { menuClose } from './menu.js';
import { attachResizer } from './resizer.js';
import { setPaneOpen, PANE_SLIDE_MS } from './panes.js';
import { isAway, callUp } from './source_pins.js';
import { filledPane, fillPane, restorePane, uncover } from './pane_fill.js';

/** View › Scroll Behaviour: whether a plain wheel zooms instead of panning. */
export function setWheelZoom(on) {
  State.settings.set('wheel-zoom', !!on);
  saveSettings();
}

export function markScrollMenu() {
  const zooms = State.settings.get('wheel-zoom');
  for (const [id, on] of [['menu-radio-scroll-pan', !zooms], ['menu-radio-scroll-zoom', zooms]]) {
    const icon = document.getElementById(id)?.querySelector('.menu-icon');
    if (icon) icon.textContent = on ? '✓' : '';
  }
}

/** Panes slide only when the user opens or closes them, not for the first trace (early.js sets the class; this removes it). */
export function enablePaneAnimation() {
  document.documentElement.classList.remove('no-pane-anim');
}

// `animate` (true only): the pane slides; restored panes and defaults are set at once.
export function openSourcePane(animate) {
  State.settings.set('source-open', true);
  setPaneOpen(document.getElementById('right_pane'),  true, 'width', animate === true);
  setPaneOpen(document.getElementById('split-gutter'), true, 'width', animate === true);
  saveSettings();
}

export function closeSourcePane(animate) {
  State.settings.set('source-open', false);
  setPaneOpen(document.getElementById('right_pane'),  false, 'width', animate === true);
  setPaneOpen(document.getElementById('split-gutter'), false, 'width', animate === true);
  saveSettings();
}

export function toggleSourcePane() {
  enablePaneAnimation();
  if (State.settings.get('source-open')) closeSourcePane(true); else openSourcePane(true);
}

/** The gutter between the graph and the source pane, and the buttons on the handle tabs. */
export function attachSourceGutter() {
  var beta    = document.documentElement.dataset.profile === 'beta';
  var gutter  = document.getElementById('split-gutter');
  var rightEl = document.getElementById('right_pane');
  var fills   = !!gutter && !!gutter.querySelector('.edge-fill');
  var keepWidth = function(px) { rightEl.style.flex = '0 0 ' + px + 'px'; State.settings.set('right-pane-width', px); saveSettings(); };
  if (gutter && rightEl) attachResizer(gutter, {
    axis: 'x', min: 120,
    max:     function() {
      var room = rightEl.parentElement ? rightEl.parentElement.clientWidth : window.innerWidth;
      var barMin = beta ? parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--bar-min')) + 40 : 0;   // the bar and the gaps around it
      return room - Math.max(200, barMin || 0);
    },
    size:    function() { return rightEl.offsetWidth; },
    setSize: function(px) { rightEl.style.flex = '0 0 ' + px + 'px'; },
    onEnd:   function() { if (!filledPane()) { State.settings.set('right-pane-width', rightEl.offsetWidth); saveSettings(); } },
    onFill:  fills ? function() { fillPane('source'); } : undefined,
    isFilled:  function() { return filledPane() === 'source'; },
    onRestore: restorePane,
    // dragged to the edge: it closes from the size it has, and has its old one again when it opens
    onHide:  beta ? function(before) {
      enablePaneAnimation();
      closeSourcePane(true);
      setTimeout(function() { keepWidth(before); }, PANE_SLIDE_MS + 100);
    } : undefined,
  });

  // the buttons on a handle tab are in the bar that drags
  document.querySelectorAll('.edge-hide, .edge-fill').forEach(function(b) { b.addEventListener('pointerdown', function(e) { e.stopPropagation(); }); });
}

const MENUBAR_SLIVER_PX = 4;

/**
 * Folds the menu bar up to a sliver, or back (`animate`: slide, as for a user's click). The unfold button shows while it is a sliver. The slide is a
 * Web Animation: it does not depend on a style flush between two inline values, which a CSS transition does.
 */
export function applyMenubar(collapsed, animate) {
  var bar = document.getElementById('menubar'), unfold = document.getElementById('menubar-unfold');
  if (!bar) return;
  if (bar._slide) { bar._slide.cancel(); bar._slide = null; }
  bar.classList.remove('menubar-sliding');
  if (unfold) unfold.hidden = !collapsed;
  if (collapsed === bar.classList.contains('menubar-collapsed')) return;
  menuClose();
  // the beta page folds the bar sideways into its fold button; the other pages fold it up to a sliver
  var wide = document.documentElement.dataset.profile === 'beta', prop = wide ? 'maxWidth' : 'maxHeight';
  var size = function() { return wide ? bar.offsetWidth : bar.offsetHeight; };
  var shut = wide ? bar.querySelector('.menu-fold-btn').offsetWidth + 2 : MENUBAR_SLIVER_PX;
  var from = size();
  bar.classList.toggle('menubar-collapsed', collapsed);
  var slide = animate && bar.animate && !(typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches);
  if (!slide) return;
  var to = collapsed ? shut : size();   // the open size is measured with the bar open
  from = collapsed ? from : shut;
  bar.classList.add('menubar-sliding');
  var animation = bar._slide = bar.animate([{ [prop]: from + 'px' }, { [prop]: to + 'px' }], { duration: PANE_SLIDE_MS, easing: 'ease' });
  var end = function() { if (bar._slide === animation) { bar._slide = null; bar.classList.remove('menubar-sliding'); window.dispatchEvent(new Event('resize')); } };
  animation.onfinish = end;
  animation.oncancel = end;
  setTimeout(function() { if (bar._slide === animation) { animation.cancel(); end(); } }, PANE_SLIDE_MS + 100);   // frames can be withheld (an unfocused webview): the end state does not wait for them
}

export function toggleMenubar() {
  State.settings.set('menubar-collapsed', !State.settings.get('menubar-collapsed'));
  applyMenubar(State.settings.get('menubar-collapsed'), true);
  saveSettings();
}

/** The menu bar as the settings have it; a click on the folded sliver unfolds it. */
export function initMenubar() {
  applyMenubar(State.settings.get('menubar-collapsed'), false);
  document.getElementById('menubar').addEventListener('click', function(e) { if (e.target === e.currentTarget && e.currentTarget.classList.contains('menubar-collapsed')) toggleMenubar(); });
}

/** Docks a window as a tab of the source browser, opening both, or lets it float at its default place. */
export function toggleTab(name) {
  const dock = State.settings.get(name + '-float') !== 'tab';
  State.settings.set(name + '-float', dock ? 'tab' : '');
  if (dock) State.settings.set(name + '-open', true);
  saveSettings();
  if (dock) callUp(name);
}

/** Shows or closes a floating window; one that is away with the source browser is called up. */
export function toggleWindow(name) {
  const key = name + '-open', away = isAway(name);
  if (State.settings.get(key) && uncover(name)) return;   // open, but out of sight: it is shown, not closed
  State.settings.set(key, away || !State.settings.get(key));
  saveSettings();
  if (away) callUp(name);
}
