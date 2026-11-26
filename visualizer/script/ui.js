// ui.js — Source pane, alerts, setting-changed debounce, legend, and page init.
// Entry-point module: imports from all other modules and wires up window exports.
import { cycleTab, isAway, callUp } from './source_pins.js';
import { descendantsOf, drawnCollapsed } from './nesting.js';
import { State, SETTING_CHANGED_DEBOUNCE_MS,
         INFO_PANE_MIN_H, AUTO_RENDER_THRESHOLD,
         HLJS_THEME_DEFAULT_LIGHT, HLJS_THEME_DEFAULT_DARK } from './state.js';
import { saveSettings, loadSettings, applyStoredLayout, toggleSetting } from './settings.js';
import { navigateHeatmap } from './heatmap.js';
import { installMenus, enableMenuItem, menuClose } from './menu.js';
import { attachResizer } from './resizer.js';
import { setPaneOpen, PANE_SLIDE_MS } from './panes.js';
import { reveal } from './reveal.js';
import { isDagless } from './treemap_model.js';
import { installShortcuts, shortcutsOpen, toggleShortcuts } from './shortcuts.js';
import { installTour } from './tour.js';
import { initLegendFloat } from './legend_float.js';
import { initCornerToggle } from './corner_toggle.js';
import { initHandleReveal } from './handle_reveal.js';
import { initInfoFloat } from './info_float.js';
import { initTabScroll } from './tab_scroll.js';
import { initPlaybackFloat } from './playback_float.js';
import { initTreemapFloat } from './treemap_float.js';
import { initViewMenu } from './view_menu.js';
import { initGuideView } from './guide_view.js';
import { buildThemeMenu, buildSpectrumMenu } from './appearance.js';
import './graph.js';   // side-effect: creates GraphView, LegendView, SimulationEngine, sets State.*, wires window globals

// ── Colour spectrum helpers ───────────────────────────────────────────────────

// Re-render the legend panel.  Delegates to State.legendView (set by graph.js).
function renderLegend() {
  if (State.legendView) State.legendView.render(State.settings.get('dark-mode'));
}

// Sync the checkmarks in the Color Spectrum dropdown menu, then re-render the
// legend so the gradient bar reflects the newly active spectrum.
export function syncSpectrumMenuIcons() {
  document.querySelectorAll('.spectrum-radio').forEach(function(b) {
    b.querySelector('.menu-icon').textContent = b.dataset.spectrum === State.settings.get('color-spectrum') ? '✓' : '';
  });
  renderLegend();
}

// Called by inline onclick handlers in index.html when the user picks a spectrum.
export function colorSpectrumChanged(name) {
  State.settings.set('color-spectrum', name);
  syncSpectrumMenuIcons();
  if (typeof saveSettings === 'function') saveSettings();
  settingChanged();
}

window.syncSpectrumMenuIcons = syncSpectrumMenuIcons;
window.colorSpectrumChanged  = colorSpectrumChanged;

// ── Gantt / timeline helpers ──────────────────────────────────────────────────

export function openGanttPane() {
  // a pane with neither part on shows the chart
  if (!State.settings.get('timeline-gantt') && !State.settings.get('timeline-memory')) State.settings.set('timeline-gantt', true);
  State.settings.set('gantt-open', true);
  if (State.timelineView) State.timelineView.open();
}

export function closeGanttPane() {
  if (document.body.classList.contains('no-graph')) return;   // the timeline stands in for the graph: it stays
  State.settings.set('gantt-open', false);
  if (State.timelineView) State.timelineView.close();
}

export function toggleGanttPane() {
  enablePaneAnimation();
  if (State.settings.get('gantt-open')) closeGanttPane(); else openGanttPane();
  saveSettings();
}

function reRenderGanttPreservingScroll() {
  if (State.timelineView) State.timelineView.reRenderPreservingScroll();
}

function initGanttPinchZoom() {
  if (State.timelineView) State.timelineView.initPinchZoom();
}

/** Whether the graph area shows the Treemap: + and - then dive in and out. */
/** Whether the memory overlay is open: + and - then dive in and out. */
function memoryShown() {
  return !!State.memoryOverlay && State.memoryOverlay.isOpen;
}

function treemapShown() {
  return !!State.treemapView && State.settings.get('graph-mode') === 'treemap';
}

function floatTreemapShown() {
  return !!State.floatTreemap && State.floatTreemap.active;
}

/** The user guide of the beta page (guide_view.js). */
export function toggleGuide() {
  toggleWindow('guide');
}

/** The floating Treemap of the beta page: shown and hiding with the menu item. */
export function toggleTreemap() {
  toggleWindow('treemap');
}

export function toggleTreemapTab() { toggleTab('treemap'); }
export function toggleGuideTab() { toggleTab('guide'); }

/** Docks a window as a tab of the source browser, opening both, or lets it float at its default place. */
function toggleTab(name) {
  const dock = State.settings.get(name + '-float') !== 'tab';
  State.settings.set(name + '-float', dock ? 'tab' : '');
  if (dock) State.settings.set(name + '-open', true);
  saveSettings();
  if (dock) callUp(name);
}

/** Shows or closes a floating window; one that is away with the source browser is called up. */
function toggleWindow(name) {
  const key = name + '-open', away = isAway(name);
  State.settings.set(key, away || !State.settings.get(key));
  saveSettings();
  if (away) callUp(name);
}

export function recenterGraph() {
  if (State.settings.get('graph-mode') === 'none') return;
  if (State.treemapView && State.treemapView.active) State.treemapView.resetView();
  else if (State.graphView)
    State.graphView.relayout();
}

window.openGanttPane               = openGanttPane;
window.closeGanttPane              = closeGanttPane;
window.toggleGanttPane             = toggleGanttPane;
window.recenterGraph               = recenterGraph;

// ── graph.js exposes render() via State.graphView; this local helper is used
// by the many call sites in this module that need closePopup() + render together.
export function fetchViewDataAndRender() {
  closePopup();
  if (State.graphView) State.graphView.render();
}

/**
 * First load of the beta page: the graph is under a curtain and the other views off-screen (early.js), each released when loaded. `name`:
 * 'curtain' (with the legend), 'timeline' or 'source'.
 */
function releaseView(name) {
  var html = document.documentElement, held = name === 'curtain' ? 'curtain-held' : 'hold-' + name;
  if (!html.classList.contains(held)) return;
  html.classList.remove(held);
  var entering = 'enter-' + name;
  html.classList.add(entering);
  setTimeout(function() { html.classList.remove(entering); }, 600);
}

/** Panes slide only when the user opens or closes them, not for the first trace (early.js sets the class; this removes it). */
export function enablePaneAnimation() {
  document.documentElement.classList.remove('no-pane-anim');
}

/** The page of an editor (VS Code): the source is in the editor's own files, so the right pane is only the info pane. */
export const inEditor = () => document.documentElement.classList.contains('editor');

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

/** Whether the info panel opens when a node is selected (View > Info Panel). Off closes it. */
export function setInfoEnabled(on) {
  State.settings.set('info-enabled', !!on);
  if (!State.settings.get('info-enabled')) closePopup();
  else if (State._ganttSelectedNodeId && State.infoView) State.infoView.open(State._ganttSelectedNodeId, 'info-panel');
  saveSettings();
}

export function toggleInfoPanel() { setInfoEnabled(!State.settings.get('info-enabled')); }

export function toggleSourcePane() {
  enablePaneAnimation();
  if (State.settings.get('source-open')) closeSourcePane(true); else openSourcePane(true);
}

// To close popup window
export function closePopup()
{
  document.getElementById('info_window').style.flex = '0 0 0em';
  document.getElementById('info_window').classList.remove('info-open');
  if (inEditor()) {   // the right pane is only the info pane there: it closes, unless a selection that follows at once opens it again
    clearTimeout(_closeInfoTimer);
    _closeInfoTimer = setTimeout(function() { if (State.settings.get('source-open')) closeSourcePane(true); }, 120);
  }
}
let _closeInfoTimer = null;

let _alertTimer = null;

export function showAlert(msg) {
  var bar = document.getElementById('alert-bar');
  if (!bar) return;
  clearTimeout(_alertTimer);
  bar.textContent = msg;
  bar.style.display = 'block';
  bar.classList.add('alert-shown');
}

export function clearAlert() {
  var bar = document.getElementById('alert-bar');
  if (!bar) return;
  bar.classList.remove('alert-shown');
  clearTimeout(_alertTimer);
  // the beta page's alert slides out with its text (index-beta.html)
  var slide = document.documentElement.dataset.profile === 'beta' && bar.textContent;
  var done = function() { bar.style.display = 'none'; bar.textContent = ''; };
  if (slide) _alertTimer = setTimeout(done, 400); else done();
}

// Called whenever a menu setting changes.  For small graphs it triggers an immediate
// re-render; for large graphs it shows an alert reminding the user to apply manually.
// Debounced so rapid successive calls (e.g. a checkbox dispatching its own onchange
// AND menuToggleCheck calling us) coalesce into a single action.
export function settingChanged() {
  clearTimeout(State._settingChangedTimer);
  State._settingChangedTimer = setTimeout(function () {
    renderLegend();
    if (State._lastNodeCount === 0) return; // no graph loaded yet
    // the threshold is for laying out a large graph; the Treemap and Circle Packing have none
    if (State._lastNodeCount <= AUTO_RENDER_THRESHOLD || isDagless(State.settings.get('graph-mode'))) {
      clearAlert();
      fetchViewDataAndRender();
    } else {
      showAlert('⚠ Large graph: update with View › Apply Settings.');
    }
  }, SETTING_CHANGED_DEBOUNCE_MS);
}

export function toggleDarkMode() {
  if (inEditor()) return;   // the theme of the editor decides: theme_vscode.js
  setDarkMode(!State.settings.get('dark-mode'));
}

/** Dark mode on or off, with what depends on it (the timeline, the legend, the code theme). */
export function setDarkMode(on) {
  if (State.settings.get('dark-mode') === on) return;
  State.settings.set('dark-mode', on);
  if (State.settings.get('gantt-open') && State._lastGraphNodes.length) reRenderGanttPreservingScroll();
  renderLegend();
  // Switch to the canonical code theme for the new mode.
  var defaultTheme = State.settings.get('dark-mode') ? HLJS_THEME_DEFAULT_DARK : HLJS_THEME_DEFAULT_LIGHT;
  if (typeof setHljsTheme === 'function') setHljsTheme(defaultTheme);
  saveSettings();
}

export function toggleCodePaths() {
  State.settings.set('code-paths', !State.settings.get('code-paths'));
  saveSettings();
}

export function toggleTooltips() {
  State.settings.set('tooltips', !State.settings.get('tooltips'));
  saveSettings();
}

export function toggleWrapLines() {
  State.settings.set('wrap-lines', !State.settings.get('wrap-lines'));
  saveSettings();
}

export function toggleDefinitions() {
  State.settings.set('pin-definitions', !State.settings.get('pin-definitions'));
  saveSettings();
}

/** Show or hide the progress bar of the simulation (View > Progress Bar; it is turned on when a simulation starts). */
export function setProgressBar(on) {
  State.settings.set('progress-bar', !!on);
  saveSettings();
}

export function toggleProgressBar() { setProgressBar(!State.settings.get('progress-bar')); }

/** Whether a plain wheel zooms the graph instead of panning it (View > Scroll Behaviour). */
export function setWheelZoom(on) {
  State.settings.set('wheel-zoom', !!on);
  saveSettings();
}

export function setScrollPan()  { setWheelZoom(false); }
export function setScrollZoom() { setWheelZoom(true); }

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

export function toggleLegend()
{
  enablePaneAnimation();
  State.settings.set('legend-open', !State.settings.get('legend-open'));
  var el = document.getElementById('legend');
  if (State.settings.get('legend-open')) renderLegend();      // before it slides open, so the slide targets its height with the legend
  setPaneOpen(el, State.settings.get('legend-open'), 'height', true);
  saveSettings();
}


export function load()
{
  // The menus (script/menu.js), and the two that are the same in the designer (script/appearance.js).
  installMenus();
  installShortcuts();
  installTour();
  document.addEventListener('menuopen', updateNeededItems);
  buildThemeMenu(document.getElementById('hljs-theme-menu'), function(theme) { window.setHljsTheme(theme); });
  buildSpectrumMenu(document.getElementById('spectrum-menu'), function(name) { colorSpectrumChanged(name); });

  // Load persisted settings first so all State.* values are set before the
  // DOM is manipulated below.
  loadSettings();
  if (State.simEngine) State.simEngine.setProgressBarEnabled(State.settings.get('progress-bar'));
  if (State.simEngine) State.simEngine.setBuildUp(State.settings.get('playback-build'));
  if (State.simEngine) State.simEngine.setSpeed(State.settings.get('playback-speed'));

  // Sliding starts after the first trace is drawn, which happens with the panes already in place.
  if (State.provider) {
    var panel = document.getElementById('welcome-panel');
    State.provider.on('rendersettled', function() {
      // the page makes a render before there is a trace: that is not the first trace that is drawn
      if (!State._traceLoaded) return;
      var go = function() {
        reveal(document.documentElement, panel);       // the splash fades out: reveal.js; nothing if it is not held
        releaseView('curtain');
        requestAnimationFrame(enablePaneAnimation);    // after the frame that has the panes in place: nothing that is pending slides
      };
      // the badges of the source pane are put in a little after the render: they would come in while the splash is half gone
      if (State.sourceView) State.sourceView.whenPlaced(go); else go();
    });
    // the timeline's content is in with the data (GraphView leaves it frames to slide in), the source browser's when its code is highlighted
    State.provider.on('data', function() {
      if (!State._traceLoaded) return;
      releaseView('timeline');
      if (State.sourceView) State.sourceView.whenHighlighted(function() { releaseView('source'); }); else releaseView('source');
    });
    var releaseAll = function() { ['curtain', 'timeline', 'source'].forEach(releaseView); };
    // a first trace that fails to be drawn is no reason to keep the splash
    State.provider.on('error', function() { reveal(document.documentElement, panel); releaseAll(); });
    setTimeout(releaseAll, 8000);   // a first render that never settles
  }

  // ── The gutter between the graph and the right pane (script/resizer.js, as in the designer) ─────────
  var gutter  = document.getElementById('split-gutter');
  var rightEl = document.getElementById('right_pane');
  if (gutter && rightEl) attachResizer(gutter, {
    axis: 'x', min: 120,
    max:     function() {
      var room = rightEl.parentElement ? rightEl.parentElement.clientWidth : window.innerWidth;
      var barMin = document.documentElement.dataset.profile === 'beta' ? parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--bar-min')) + 40 : 0;   // the bar and the gaps around it
      return room - Math.max(200, barMin);
    },
    size:    function() { return rightEl.offsetWidth; },
    setSize: function(px) { rightEl.style.flex = '0 0 ' + px + 'px'; },
    onEnd:   saveSettings,
    // dragged to the edge: it closes from the size it has, and has its old one again when it opens
    onHide:  document.documentElement.dataset.profile === 'beta' ? function(before) {
      enablePaneAnimation();
      closeSourcePane(true);
      setTimeout(function() { rightEl.style.flex = '0 0 ' + before + 'px'; State.settings.set('right-pane-width', before); saveSettings(); }, PANE_SLIDE_MS + 100);
    } : undefined,
  });

  // the buttons on a handle tab (index-beta.html) are in the bar that drags
  document.querySelectorAll('.edge-hide').forEach(function(b) { b.addEventListener('pointerdown', function(e) { e.stopPropagation(); }); });

  applyStoredLayout();
  initLegendFloat();
  initCornerToggle();
  initInfoFloat();
  initPlaybackFloat();
  initTreemapFloat();
  initViewMenu();
  initGuideView();
  initHandleReveal();
  initTabScroll();
  initGanttPinchZoom();
  // Apply legend visibility now that #legend is in the DOM (_legendOpen was set by loadSettings).
  setPaneOpen(document.getElementById('legend'), State.settings.get('legend-open'), 'height', false);
  applyMenubar(State.settings.get('menubar-collapsed'), false);
  document.getElementById('menubar').addEventListener('click', function(e) { if (e.target === e.currentTarget && e.currentTarget.classList.contains('menubar-collapsed')) toggleMenubar(); });   // the sliver
  syncSpectrumMenuIcons();   // paint the legend gradient bar with the restored spectrum
  if (inEditor()) State.settings.set('source-open', false);   // opens with the first selection: openInfoPane
  if (!State.settings.get('source-open')) closeSourcePane();
  if (State.settings.get('gantt-open')) openGanttPane();

  // Highlight any pre-rendered source panes (active first, rest deferred).
  if (State.sourceView)
    State.sourceView.highlightAllBlocks(document.getElementById('cpp_tab_panes'));

  // Needed to render the graph
  fetchViewDataAndRender();



  var infoWindow = document.getElementById('info_window');
  if (document.documentElement.dataset.profile !== 'beta') attachResizer(document.getElementById('info-resizer'), {   // the beta page's panel has its own (info_float.js)
    axis: 'y', min: INFO_PANE_MIN_H,
    size:    function() { return infoWindow.offsetHeight; },
    setSize: function(px) { infoWindow.style.flex = '0 0 ' + px + 'px'; },
    onStart: function() { infoWindow.classList.add('resizing'); },
    onEnd:   function() {
      infoWindow.classList.remove('resizing');
      var rightPane = document.getElementById('right_pane');
      if (rightPane && infoWindow.offsetHeight > INFO_PANE_MIN_H)
        State.settings.set('info-pane-ratio', infoWindow.offsetHeight / rightPane.offsetHeight);
      saveSettings();
    },
  });


  var ganttPane = document.getElementById('gantt-pane');
  var ganttBar  = document.getElementById('gantt-resizer');
  if (ganttPane && ganttBar) {
    attachResizer(ganttBar, {
      axis: 'y', min: State.timelineView.minPaneHeight,
      max:     function() { return State.timelineView.maxPaneHeight; },
      size:    function() { return ganttPane.offsetHeight; },
      setSize: function(px) { State.timelineView.setPaneHeight(px); },
      onStart: function() { ganttPane.classList.add('resizing'); },
      onEnd:   function() {
        ganttPane.classList.remove('resizing');
        State.settings.set('gantt-height', State.timelineView.chosenHeight);
        saveSettings();
      },
      onHide:  document.documentElement.dataset.profile === 'beta' ? function(before) {   // as the source browser's
        enablePaneAnimation();
        closeGanttPane();
        saveSettings();
        setTimeout(function() { State.timelineView.setPaneHeight(before); State.settings.set('gantt-height', State.timelineView.chosenHeight); saveSettings(); }, PANE_SLIDE_MS + 100);
      } : undefined,
    });
    ganttBar.addEventListener('dblclick', function() {
      State.timelineView.setPaneHeight(0);
      State.settings.set('gantt-height', 0);
      saveSettings();
    });
  }

  window.addEventListener("keydown", function(event) {
    // Don't steal keypresses from inputs, and ignore modifier combos.
    if (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA') return;
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    // while the shortcuts are shown the keys are not for the viewer: ? closes them, Esc is shortcuts.js
    if (shortcutsOpen()) { if (event.key === "?") toggleShortcuts(); return; }

    if (event.key === "?") { toggleShortcuts(); }
    else if (event.key === " ") {
      event.preventDefault();   // prevent page scroll
      fetchViewDataAndRender();
    }
    else if (event.key === "a") { toggleSetting('container-allocations'); }
    else if (event.key === "d") { toggleSetting('container-deallocations'); }
    else if (event.key === "k") { toggleSetting('container-snapshots'); }
    else if (event.key === "n") { toggleSetting('anti-deps'); }
    else if (event.key === "t") { toggleSetting('container-transfers'); }
    else if (event.key === "r") { toggleSetting('show_regions'); }
    else if (event.key === "u") { toggleSetting('container-updates'); }
    else if (event.key === "l") { toggleSetting('edge-labels'); }
    else if (event.key === "e") { if (!State.settings.lock('dag-features')) expandSelectedRecursively(); }
    else if (event.key === "c") { if (!State.settings.lock('dag-features')) collapseSelectedRecursively(); }
    else if (event.key === "+") { if (memoryShown()) State.memoryOverlay.tree.dive(); else if (treemapShown()) State.treemapView.dive(); else if (floatTreemapShown()) State.floatTreemap.dive(); else expandSelected(); }
    else if (event.key === "-") { if (memoryShown()) State.memoryOverlay.tree.surface(); else if (treemapShown()) State.treemapView.surface(); else if (floatTreemapShown()) State.floatTreemap.surface(); else collapseSelected(); }
    else if (event.key === "i") { State.settings.set('aggregate', State.settings.get('aggregate') === 'none' ? 'name' : 'none'); saveSettings(); settingChanged(); }
    else if (event.key === "f") { toggleSetting('fusion_analysis'); }
    else if (event.key === "g") { toggleGanttPane(); }
    else if (event.key === "h") { toggleMenubar(); }
    else if (event.key === "m") { toggleDarkMode(); }
    else if (event.key === "s") { if (!inEditor()) toggleSourcePane(); }   // no source pane in the editor
    else if (event.key === "o") { toggleInfoPanel(); }
    else if (event.key === "p") { if (State.simEngine) State.simEngine.toggle(); }
    else if (event.key === "Tab") {
      // Tab / Shift+Tab: forward / backward through the tabs of the source browser
      if (!inEditor() && cycleTab(event.shiftKey ? -1 : 1, switchTab)) event.preventDefault();
    }
    else if (event.key === "ArrowLeft") {
      if (State.simEngine && State.simEngine.isActive) { State.simEngine.step(-1); event.preventDefault(); }
      else if (navigateHeatmap(-1)) event.preventDefault();
      else if (State.simEngine && State.simEngine.stepFromSelection(-1)) event.preventDefault();
    }
    else if (event.key === "ArrowRight") {
      if (State.simEngine && State.simEngine.isActive) { State.simEngine.step(+1); event.preventDefault(); }
      else if (navigateHeatmap(1)) event.preventDefault();
      else if (State.simEngine && State.simEngine.stepFromSelection(+1)) event.preventDefault();
    }
    else if (event.key === "x" || event.key === "Escape") {
      closePopup();
    }
  });
}

// ── Expand / collapse actions ─────────────────────────────────────────────────
// Collapse/expand state is stored in State._collapsedNodes (persistent_region_id
// → true/false).  Every change triggers a full re-fetch so the server returns
// the correctly filtered node set; no client-side show/hide needed.

// Regions and fusion nodes are collapsed the same way: by the id that the backend gives them.
function _collapsibleId(d) {
  return d.type === 'region' || d.type === 'tree-region' ? (d.persistent_region_id === 'region_global' ? null : d.persistent_region_id)
       : d.type === 'fusion' ? d.persistent_fusion_id
       : null;
}

// With View > Regions off every region is drawn expanded, whatever is set here: say so, instead of doing nothing.
function _regionsAreShown() {
  if (State.settings.get('show_regions')) return true;
  showAlert('Regions are off: enable Nodes › Regions (R) and apply.');
  return false;
}

// Collapse or expand the regions and fusion nodes of `nodes` (data of graph nodes); with `recursive` everything inside them too (Once
// leaves the state of what is inside as it is).
function _setRegions(nodes, collapsed, recursive) {
  var changed = false;
  nodes.forEach(function(d) {
    var id = _collapsibleId(d);
    if (id && (d.type !== 'region' && d.type !== 'tree-region' || _regionsAreShown())) {
      State._collapsedNodes[id] = collapsed;
      (d.persistent_region_ids || []).forEach(function(member) { State._collapsedNodes[member] = collapsed; });
      if (recursive) descendantsOf(State._regionParents, id).forEach(function(c) { State._collapsedNodes[c] = collapsed; });
      changed = true;
    }
  });
  if (changed) fetchViewDataAndRender();
}

function _setSelectedRegions(collapsed, recursive) {
  if (State.graphView) _setRegions(State.graphView.selectedNodes(), collapsed, recursive);
}

/** Collapses or expands the region or fusion node whose data is `node` (the context menu of a node does not select it). */
export function setRegionsOf(node, collapsed, recursive) { _setRegions([node], collapsed, recursive); }

function _setAllRegions(collapsed) {
  if (!_regionsAreShown()) return;
  var pids = State._allRegionPids || Object.keys(State._collapsedNodes);
  pids.forEach(function(pid) { if (pid !== 'region_global') State._collapsedNodes[pid] = collapsed; });
  fetchViewDataAndRender();
}

// Expand the regions that are drawn collapsed, and leave the ones inside them as they are: one level.
function _expandAllRegionsOnce() {
  if (!_regionsAreShown()) return;
  var pids = State._allRegionPids || Object.keys(State._collapsedNodes);
  drawnCollapsed(State._regionParents, State._collapsedNodes, pids).forEach(function(pid) { State._collapsedNodes[pid] = false; });
  fetchViewDataAndRender();
}

function _setAllFusions(collapsed) {
  var pids = State._allFusionPids || [];
  if (!pids.length) {
    showAlert('No fusion nodes: enable Nodes › Fusion Candidates and apply.');
    return;
  }
  pids.forEach(function(pid) { State._collapsedNodes[pid] = collapsed; });
  fetchViewDataAndRender();
}

// ── Which of the menu actions would do something now ─────────────────────────

// Set when a menu opens (menu.js says 'menuopen'): an item with `data-needs` that would do nothing is disabled, and its title says what it needs.
// The actions themselves still tell the same, if they are called some other way.
var ACTION_NEEDS = {
  trace:     { has: function() { return State._traceLoaded; },
               why: 'Load a trace first' },
  tabs:      { has: function() { return document.querySelectorAll('.cpp-tab').length > 1; },
               why: 'There is only one source tab' },
  selection: { has: function() { return State.graphView && State.graphView.selectedNodes().some(function(d) { return _collapsibleId(d) && (d.type !== 'region' || State.settings.get('show_regions')); }); },
               why: 'Select a region or fusion node' },
  regions:   { has: function() { return State.settings.get('show_regions') && (State._allRegionPids || []).length > 0; },
               why: 'No regions: enable Nodes › Regions and apply' },
  fusions:   { has: function() { return (State._allFusionPids || []).length > 0; },
               why: 'No fusion nodes: enable Nodes › Fusion Candidates and apply' },
};

function updateNeededItems() {
  document.querySelectorAll('[data-needs]').forEach(function(item) {
    var need = ACTION_NEEDS[item.dataset.needs];
    var ok = !!(need && need.has());
    enableMenuItem(item, ok);
    item.title = ok ? '' : need.why;
  });
}

export function collapseSelectedRecursively() { _setSelectedRegions(true,  true); }
export function expandSelectedRecursively()   { _setSelectedRegions(false, true); }
export function collapseSelected()            { _setSelectedRegions(true,  false); }
export function expandSelected()              { _setSelectedRegions(false, false); }
export function collapseAllRegions()          { _setAllRegions(true); }
export function expandAllRegions()            { _setAllRegions(false); }
export function expandAllRegionsOnce()        { _expandAllRegionsOnce(); }
export function collapseAllFusions()          { _setAllFusions(true); }
export function expandAllFusions()            { _setAllFusions(false); }

// ── Menu icons and the info pane (called by the other modules through window) ────

export function syncExternalMenuIcons() {
  function mark(id, on) {
    var b = document.getElementById(id);
    if (b) b.querySelector('.menu-icon').textContent = on ? '✓' : '';
  }
  mark('menu-check-legend',      State.settings.get('legend-open'));
  mark('menu-check-treemap',     State.settings.get('treemap-open') && !isAway('treemap'));
  mark('menu-check-guide',       State.settings.get('guide-open') && !isAway('guide'));
  for (const name of ['treemap', 'guide']) mark(`menu-check-${name}-tab`, State.settings.get(name + '-float') === 'tab');
  mark('menu-check-source',      State.settings.get('source-open'));
  mark('menu-check-source-title', State.settings.get('source-open'));
  mark('menu-check-info',        State.settings.get('info-enabled'));
  mark('menu-check-info-web',    State.settings.get('info-enabled'));
  mark('menu-check-progress',    State.settings.get('progress-bar'));
  mark('menu-radio-scroll-pan',  !State.settings.get('wheel-zoom'));
  mark('menu-radio-scroll-zoom', State.settings.get('wheel-zoom'));
  mark('menu-check-code-paths',  State.settings.get('code-paths'));
  mark('menu-check-definitions', State.settings.get('pin-definitions'));
  mark('menu-check-wrap',        State.settings.get('wrap-lines'));
  mark('menu-check-tooltips',    State.settings.get('tooltips'));
  mark('menu-check-dark',        State.settings.get('dark-mode'));
  // hljs theme icons are owned by SourceCodeView (window.setHljsTheme / window._applyHljsTheme wired in graph.js).
  if (State.sourceView) State.sourceView.syncThemeIcons();
}

/** Open the info pane to the height that was remembered, or a default one. */
export function openInfoPane() {
  if (!State.settings.get('info-enabled')) return;
  var rightEl = document.getElementById('right_pane');
  var infoEl  = document.getElementById('info_window');
  if (inEditor()) {   // the right pane is the info pane: it opens with the first selection and has the whole pane
    clearTimeout(_closeInfoTimer);
    if (!State.settings.get('source-open')) openSourcePane(true);
    infoEl.style.flex = '1 1 auto';
    return;
  }
  infoEl.classList.add('info-open');   // the floating panel of index-beta.html shows by it
  if (State.settings.get('info-pane-ratio') > 0 && rightEl)
    infoEl.style.flex = '0 0 ' + Math.round(State.settings.get('info-pane-ratio') * rightEl.offsetHeight) + 'px';
  else
    infoEl.style.flex = '0 0 10em';
}

// ── Global exposure ───────────────────────────────────────────────────────────
// Functions that the other modules and the controls of the markup (data-click, see actions.js) call by their names.
window.syncExternalMenuIcons       = syncExternalMenuIcons;
window.openInfoPane                = openInfoPane;
window.load                        = load;
window.enablePaneAnimation         = enablePaneAnimation;
window.openSourcePane              = openSourcePane;
window.closeSourcePane             = closeSourcePane;
window.toggleSourcePane            = toggleSourcePane;
window.toggleInfoPanel             = toggleInfoPanel;
window.setInfoEnabled              = setInfoEnabled;
window.setRegionsOf                = setRegionsOf;
window.toggleCodePaths             = toggleCodePaths;
window.toggleDefinitions           = toggleDefinitions;
window.toggleWrapLines             = toggleWrapLines;
window.toggleTooltips              = toggleTooltips;
window.toggleLegend                = toggleLegend;
window.toggleMenubar               = toggleMenubar;
window.applyMenubar                = applyMenubar;
window.toggleProgressBar           = toggleProgressBar;
window.toggleTreemap               = toggleTreemap;
window.toggleGuide                 = toggleGuide;
window.toggleTreemapTab            = toggleTreemapTab;
window.toggleGuideTab              = toggleGuideTab;
window.setScrollPan                = setScrollPan;
window.setScrollZoom               = setScrollZoom;
window.setProgressBar              = setProgressBar;
window.closePopup                  = closePopup;
window.showAlert                   = showAlert;
window.clearAlert                  = clearAlert;
window.settingChanged              = settingChanged;
window.toggleDarkMode              = toggleDarkMode;
window.collapseSelectedRecursively = collapseSelectedRecursively;
window.expandSelectedRecursively   = expandSelectedRecursively;
window.collapseSelected            = collapseSelected;
window.expandSelected              = expandSelected;
window.collapseAllRegions          = collapseAllRegions;
window.expandAllRegions            = expandAllRegions;
window.expandAllRegionsOnce        = expandAllRegionsOnce;
window.collapseAllFusions          = collapseAllFusions;
window.expandAllFusions            = expandAllFusions;
