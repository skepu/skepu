// test_quick_actions.js — the quick buttons that are not the toggles of a node type: the state of the regions and of the aggregation.
import { describe, it, expect, beforeEach } from 'vitest';

const store = {};
globalThis.window = globalThis;
globalThis.localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
globalThis.document = { getElementById: () => null, querySelectorAll: () => [], querySelector: () => null, documentElement: { classList: { toggle() {}, contains: () => false } } };

const { State } = await import('../../script/state.js');
const { regionsState, syncQuickActions } = await import('../../script/quick_actions.js');

describe('the state of the regions', () => {
    beforeEach(() => { State._allRegionPids = ['region_global', 'a', 'b']; });
    it('is collapsed, expanded or partial, and none without regions', () => {
        State._collapsedNodes = { a: true, b: true };
        expect(regionsState()).toBe('collapsed');
        State._collapsedNodes = { a: false, b: false };
        expect(regionsState()).toBe('expanded');
        State._collapsedNodes = { a: true, b: false };
        expect(regionsState()).toBe('partial');
        State._allRegionPids = ['region_global'];
        expect(regionsState()).toBeNull();
    });
});

describe('the quick buttons for the aggregation', () => {
    const button = () => {
        const attributes = {};
        return { dataset: {}, setAttribute: (k, v) => { attributes[k] = v; }, pressed: () => attributes['aria-pressed'] };
    };
    const withButtons = (map, run) => {
        const real = document.getElementById;
        document.getElementById = id => map[id] ?? null;
        try { run(); } finally { document.getElementById = real; }
    };
    beforeEach(() => { State.settings.restoreDefaults(); });
    it('show Off as not pressed, By Name as mixed and By Name and Location as pressed', () => {
        const b = button();
        for (const [mode, pressed, text] of [['none', 'false', 'Off'], ['name', 'mixed', 'By Name'], ['name-location', 'true', 'By Name and Location']]) {
            State.settings.set('aggregate', mode);
            withButtons({ 'quick-aggregate': b }, () => { syncQuickActions(); });
            expect([b.pressed(), b.dataset.state]).toEqual([pressed, text]);
        }
    });
});

describe('the quick button for the regions', () => {
    const button = () => {
        const attributes = {};
        return { hidden: false, dataset: {}, setAttribute: (k, v) => { attributes[k] = v; }, pressed: () => attributes['aria-pressed'] };
    };
    const run = (b, run) => {
        const real = document.getElementById;
        document.getElementById = id => (id === 'quick-regions' ? b : null);
        try { run(); } finally { document.getElementById = real; }
    };
    beforeEach(() => { State.settings.restoreDefaults(); State._allRegionPids = ['region_global', 'a', 'b']; });
    it('shows only with regions on and in the trace', () => {
        const b = button();
        State._collapsedNodes = { a: true, b: true };
        State.settings.set('show_regions', false);
        run(b, () => { syncQuickActions(); });
        expect(b.hidden).toBe(true);
        State.settings.set('show_regions', true);
        run(b, () => { syncQuickActions(); });
        expect(b.hidden).toBe(false);
        State._allRegionPids = ['region_global'];
        run(b, () => { syncQuickActions(); });
        expect(b.hidden).toBe(true);
    });
    it('is pressed when all are collapsed, mixed when some are, and not pressed when none', () => {
        const b = button();
        State.settings.set('show_regions', true);
        for (const [flags, pressed] of [[{ a: true, b: true }, 'true'], [{ a: true, b: false }, 'mixed'], [{ a: false, b: false }, 'false']]) {
            State._collapsedNodes = flags;
            run(b, () => { syncQuickActions(); });
            expect(b.pressed()).toBe(pressed);
        }
    });
});
