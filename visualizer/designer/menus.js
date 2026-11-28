// menus.js — the designer's menus: Design (new, examples, open, save), Add and View.
import { PATTERNS, emptyDesign, sampleDesign, allSkeletonsDesign, poolingDesign } from './model.js';
import { writeAppearance, showDarkMode, buildThemeMenu, buildSpectrumMenu, showSpectrumMenu, showChoiceMenu, markChoice, HLJS_THEME_DEFAULT_LIGHT, HLJS_THEME_DEFAULT_DARK } from '../script/appearance.js';
import { hideTooltip } from '../script/tooltip.js';
import { $, S, download, el, find, hooks, kindOf, normalize, say, setChecked, store, stored } from './state.js';
import { darkNow, provider, renderLegend, settings, stylesheet } from './graphview.js';
import { text } from './inspector.js';
import { addNode, replace, selectById, setMode } from './actions.js';
import { showContextMenu } from '../script/context_menu.js';
import { State } from '../script/state.js';
import { guideItems, guideMenu } from './help.js';

export function addMenu() {
    // the checked type is what a canvas click adds (add mode)
    const item = (type, text, title) => {
        const b = el('button', { className: 'menu-radio', title }, el('span', { className: 'menu-icon' }), text);
        b.dataset.add = type;
        return b;
    };
    const menu = $('#add-menu');
    // skeletons, then External and I/O (host blocks), then Region
    for (const p of Object.keys(PATTERNS).filter(p => !PATTERNS[p].host)) menu.append(item(p, p, PATTERNS[p].doc));
    menu.append(el('hr', { className: 'menu-sep' }), item('External', 'External', PATTERNS.External.doc), item('IO', 'I/O', PATTERNS.IO.doc),
                el('hr', { className: 'menu-sep' }), item('Region', 'Region', 'Group of calls (trace region)'));
    for (const b of document.querySelectorAll('#add-menu [data-add]')) b.onclick = () => setMode(S.adding === b.dataset.add ? 'explore' : 'add', b.dataset.add);
}

/**
 * The graph context menus (opened on press). On a node: the Edit actions on the selection (the node is selected first if it is not). On the canvas:
 * the Add items, which add at the click position without changing the mode.
 */
export function contextMenus() {
    const label = b => [...b.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join('');
    const key = b => b.querySelector('.menu-key')?.textContent;
    // an item mirrors its Edit-menu button (action and enabled state)
    const editItem = id => { const b = $(id); return { label: key(b) ? `${label(b)}  (${key(b)})` : label(b), disabled: b.disabled, onClick: () => b.click() }; };
    const SELECTION = ['#duplicate', '#group-nodes', '#group-loop', '#ungroup', '#delete'];
    const separator = () => el('hr', { className: 'menu-sep' });

    S.cy.on('cxttapstart', evt => {
        hideTooltip();
        const mouse = evt.originalEvent, t = evt.target;
        if (!mouse) return;
        if (t === S.cy) {
            const groups = [];                                        // the Add menu sections
            for (const b of document.querySelectorAll('#add-menu [data-add]')) {
                const section = groups.at(-1);
                if (!section || b.previousElementSibling?.tagName === 'HR') groups.push([b]); else section.push(b);
            }
            const items = groups.flatMap((g, i) => [...(i ? [separator()] : []), ...g.map(b => ({ label: label(b), title: b.title, onClick: () => addNode(b.dataset.add, evt.position) }))]);
            showContextMenu(mouse.clientX, mouse.clientY, items);
        } else if (t.isNode() && kindOf(t.id())) {
            if (!t.selected()) selectById(t.id());
            showContextMenu(mouse.clientX, mouse.clientY, [...SELECTION.map(editItem), ...guideItems(t.data(), find(t.id()))]);
        } else if (t.isNode()) guideMenu(mouse, t.data());           // a transfer or a scalar
    });
}

export function initMenus() {
    addMenu();
    $('#new').onclick = () => { if (confirm('Start an empty design?')) replace(emptyDesign()); };
    $('#sample').onclick = () => { if (confirm('Replace the design with the Smoothing example?')) replace(sampleDesign()); };
    $('#pooling').onclick = () => { if (confirm('Replace the design with the Pooling and reductions example?')) replace(poolingDesign()); };
    $('#all-skeletons').onclick = () => { if (confirm('Replace the design with the All skeletons example?')) replace(allSkeletonsDesign()); };
    $('#save').onclick = () => download(`${S.design.name}.json`, JSON.stringify(S.design, null, 2), 'application/json');
    $('#load').onclick = () => $('#load-file').click();
    $('#load-file').onchange = async e => {
        const file = e.target.files[0];
        if (!file) return;
        try { replace(normalize(JSON.parse(await file.text()))); } catch { say('Not a design file.'); }
        e.target.value = '';
    };

    const colors = () => document.querySelectorAll('[data-color]').forEach(b => setChecked(b, b.dataset.color === settings.get('node-color-call')));
    document.querySelectorAll('[data-color]').forEach(b => {
        b.onclick = () => { settings.set('node-color-call', b.dataset.color); store('skevu-designer-color', b.dataset.color); colors(); S.cy.style().update(); renderLegend(); };
    });
    colors();
    const labels = stored('skevu-designer-edge-labels', false);
    const showEdgeLabels = on => { settings.set('edge-labels', on); setChecked($('#menu-edge-labels'), on); store('skevu-designer-edge-labels', on); S.cy.style(stylesheet()); };
    showEdgeLabels(labels);
    $('#menu-edge-labels').onclick = () => showEdgeLabels(!settings.get('edge-labels'));
    const paths = stored('skevu-designer-paths', true);
    S.source.setCodePaths(paths);
    setChecked($('#menu-paths'), paths);
    $('#menu-paths').onclick = () => { const on = !stored('skevu-designer-paths', true); store('skevu-designer-paths', on); setChecked($('#menu-paths'), on); S.source.setCodePaths(on); };
    setChecked($('#menu-dark'), darkNow());
    $('#menu-dark').onclick = () => {
        const on = !darkNow();
        showDarkMode(on);
        S.source.refreshSelectionColors();
        writeAppearance({ darkMode: on });
        S.source.setTheme(on ? HLJS_THEME_DEFAULT_DARK : HLJS_THEME_DEFAULT_LIGHT);
        setChecked($('#menu-dark'), on);
        State.settings.set('dark-mode', on);
        S.cy.style().update();
        renderLegend();
    };
    buildThemeMenu($('#hljs-theme-menu'), theme => S.source.setTheme(theme));
    S.source.syncThemeIcons();
    const pickSpectrum = name => {
        provider.colorSpectrum = name;
        writeAppearance({ colorSpectrum: name });
        markChoice('.spectrum-radio', 'spectrum', name);
        S.cy.style().update();
        renderLegend();
    };
    buildSpectrumMenu($('#spectrum-menu'), pickSpectrum);
    hooks.colorByMenu = (x, y) => showChoiceMenu(x, y, document.querySelectorAll('[data-color]'), b => b.dataset.color === settings.get('node-color-call'));      // right click on the color bar
    hooks.spectrumMenu = (x, y) => showSpectrumMenu(x, y, provider.colorSpectrum, pickSpectrum);          // click on the color bar
    markChoice('.spectrum-radio', 'spectrum', provider.colorSpectrum);

    contextMenus();
}
