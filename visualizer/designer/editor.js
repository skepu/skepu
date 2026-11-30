// editor.js — the designer page: a graph editor for a design (model.js) beside its program (codegen.js).
// The graph uses the style of SkeVU (script/graph_style.js), the code the source view of SkeVU (script/SourceCodeView.js); the legend, menus, hover and
// floating views are those of index-beta.html. The design is the only state (state.js); everything else is derived from it on change. Modules:
//   state.js      the design, derived data, helpers, `changed`
//   graphview.js  graph nodes, edges, style, legend, hover, selection
//   codeview.js   programs and trace in the source view
//   status.js     problems and statistics
//   inspector.js  properties of the selection
//   actions.js    editing actions, modes, keys
//   menus.js      the designer's own menus
//   generator_panel.js, code_drawer.js    random designs and code style
//   help.js       shortcuts and user guide

import { S, $, LAYOUT, changed, history, setChecked } from './state.js';
import { initGraph } from './graphview.js';
import { initCode } from './codeview.js';
import { initActions, setMode } from './actions.js';
import { initMenus } from './menus.js';
import { initGeneratorPanel } from './generator_panel.js';
import { initCodeDrawer } from './code_drawer.js';
import './status.js';                 // register their `hooks`
import { renderInspector } from './inspector.js';
import { installMenus, menuClose } from '../script/menu.js';
import { State } from '../script/state.js';
import { useSettingsKey, loadSettings, saveSettings, applyStoredLayout } from '../script/settings.js';
import { enablePaneAnimation, openSourcePane, closeSourcePane, toggleSourcePane, attachSourceGutter, initMenubar, toggleMenubar, setWheelZoom, markScrollMenu } from '../script/frame.js';
import { readWheelZoom, writeWheelZoom } from '../script/appearance.js';
import { shortcutsOpen } from '../script/shortcuts.js';
import { initHelp } from './help.js';
import { setPaneOpen } from '../script/panes.js';
import { initLegendFloat } from '../script/legend_float.js';
import { initInfoFloat } from '../script/info_float.js';
import { initHandleReveal } from '../script/handle_reveal.js';
import { initPaneFill } from '../script/pane_fill.js';
import { initTabScroll } from '../script/tab_scroll.js';

/** The floating views of index-beta.html, with a stored layout of the designer's own. */
function initViews() {
    useSettingsKey(LAYOUT);
    // the defaults here; a legend as wide as the window would push the fitted graph beside it
    State.settings.update({ 'info-size': '420,360', 'legend-width': 480 });
    loadSettings();
    State.settings.set('wheel-zoom', readWheelZoom());
    State.settings.set('dark-mode', document.documentElement.classList.contains('dark-mode'));   // the guide's window follows it
    window.openSourcePane = openSourcePane;                                                       // for a view docked as a source tab
    attachSourceGutter();
    applyStoredLayout();
    initLegendFloat();
    initInfoFloat();
    initPaneFill();
    initHandleReveal();
    initTabScroll();
    initMenubar();
    setPaneOpen($('#legend'), State.settings.get('legend-open'), 'height', false);
    if (!State.settings.get('source-open')) closeSourcePane();

    const toggleLegend = () => { enablePaneAnimation(); State.settings.toggle('legend-open'); setPaneOpen($('#legend'), State.settings.get('legend-open'), 'height', true); saveSettings(); };
    const toggleDark = () => $('#menu-dark').click();
    const showProperties = on => { State.settings.set('info-enabled', on); saveSettings(); renderInspector(true); };
    const toggleProperties = () => showProperties(!State.settings.get('info-enabled'));
    window.setInfoEnabled = showProperties;                                            // the ✕ of the panel (info_float.js)
    $('#menu-source').onclick = toggleSourcePane;
    $('#menu-properties').onclick = toggleProperties;
    $('#menu-legend').onclick = toggleLegend;
    $('.menu-fold-title').onclick = toggleMenubar;
    for (const button of document.querySelectorAll('.edge-hide')) button.onclick = toggleSourcePane;
    for (const [id, on] of [['#menu-radio-scroll-pan', false], ['#menu-radio-scroll-zoom', true]])
        $(id).onclick = () => { menuClose(); setWheelZoom(on); writeWheelZoom(on); };
    const marks = () => {
        for (const [id, key] of [['#menu-source', 'source-open'], ['#menu-properties', 'info-enabled'], ['#menu-legend', 'legend-open']]) setChecked($(id), State.settings.get(key));
        markScrollMenu();
    };
    State.settings.onChange(marks);
    marks();

    const keys = { s: toggleSourcePane, o: toggleProperties, h: toggleMenubar, m: toggleDark };
    document.addEventListener('keydown', e => {
        if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey || shortcutsOpen() || !keys[e.key]) return;
        menuClose();
        keys[e.key]();
    });
}

/** View › Wrap Lines, after the source view is made. */
function initWrapping() {
    const apply = () => { S.source.setWrapLines(State.settings.get('wrap-lines')); setChecked($('#menu-wrap'), State.settings.get('wrap-lines')); };
    $('#menu-wrap').onclick = () => { State.settings.toggle('wrap-lines'); saveSettings(); };
    State.settings.onChange(keys => { if (keys.includes('wrap-lines')) apply(); });
    apply();
}

function start() {
    installMenus();
    initViews();
    initGraph();
    initCode();
    initActions();
    initMenus();
    initGeneratorPanel();
    initCodeDrawer();
    initWrapping();
    initHelp();
    document.documentElement.style.setProperty('--tools-width', `${$('#tools').offsetWidth}px`);
    setMode('explore');
    changed({ structure: true });
    history.reset(JSON.stringify(S.design));              // the initial design is not an undo step
    requestAnimationFrame(() => { enablePaneAnimation(); S.fitter.fit(); });
}

start();

// state handles for tests and the console
window.designer = { get design() { return S.design; }, get result() { return S.result; }, get cy() { return S.cy; }, get programs() { return S.programs; }, get source() { return S.source; }, get legend() { return S.legend; } };
