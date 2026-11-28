// code_drawer.js — the code style options in a drawer above the code, and the design name, edited in the program's tab.
import { CODE, $, S, changed, codeOptions, hooks, store, stored } from './state.js';
import { renderCode } from './codeview.js';
import { pinnedView } from '../script/source_pins.js';
import { setPaneOpen, isPaneOpen } from '../script/panes.js';

const OPEN = 'skevu-designer-drawer';
const SPACING = ['compact', 'balanced', 'readable'];   // from low to high

export function initCodeDrawer() {
    const drawer = $('#code-drawer'), toggle = $('#code-style');
    const show = (open, animate) => { setPaneOpen(drawer, open, 'height', animate); toggle.setAttribute('aria-pressed', String(open)); };
    toggle.onclick = () => { const open = !isPaneOpen(drawer); show(open, true); store(OPEN, open); };
    show(stored(OPEN, false), false);

    const choices = [...drawer.querySelectorAll('[data-code]')], spacing = $('#code-spacing');
    const mark = () => {
        choices.forEach(b => b.setAttribute('aria-pressed', String(codeOptions[b.dataset.code] === b.dataset.value)));
        spacing.value = Math.max(0, SPACING.indexOf(codeOptions.whitespace));
        spacing.title = codeOptions.whitespace;
        spacing.setAttribute('aria-valuetext', codeOptions.whitespace);
    };
    const set = (key, value) => { codeOptions[key] = value; store(CODE, codeOptions); mark(); renderCode(); hooks.renderInspector(true); };
    choices.forEach(b => { b.onclick = () => set(b.dataset.code, b.dataset.value); });
    spacing.oninput = () => set('whitespace', SPACING[spacing.value]);
    mark();

    // a click on the shown program tab edits the name; before the tab's own handler, which makes any tab the shown one
    $('#cpp_tab_bar').addEventListener('click', e => {
        const tab = e.target.closest('.cpp-tab');
        if (!tab?.classList.contains('active') || tab.textContent.endsWith('.json') || pinnedView()) return;
        e.stopPropagation();
        rename(tab);
    }, true);
}

function rename(tab) {
    const strip = $('#cpp_tab_strip'), at = tab.getBoundingClientRect(), base = strip.getBoundingClientRect();
    const input = Object.assign(document.createElement('input'), { id: 'design-name', type: 'text', value: S.design.name, spellcheck: false, ariaLabel: 'File name' });
    Object.assign(input.style, { left: `${at.left - base.left}px`, width: `${Math.max(at.width, 140)}px`, height: `${at.height}px` });
    let done = false;
    const end = keep => {
        if (done) return;
        done = true;
        const name = input.value.trim() || 'design';
        input.remove();
        if (keep && name !== S.design.name) { S.design.name = name; changed(); }
    };
    input.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') end(true); else if (e.key === 'Escape') end(false); };
    input.onblur = () => end(true);
    strip.append(input);
    input.select();
}
