// test_settings_menu.js — settings in the page: the menu follows effective values and disables a locked item with its reason; shortcuts respect the lock;
// a stored preference returns when the lock ends; backend requests use effective values.
import { describe, it, expect, beforeEach, afterEach } from 'vitest';

const store = {};
const element = () => {
    const e = { style: {}, value: '', textContent: '', dataset: {}, classList: { toggle() {}, add() {}, remove() {}, contains: () => false } };
    e.querySelector = () => element();
    return e;
};
const regionsItem = { tagName: 'BUTTON', disabled: false, title: '', dataset: { ctrl: 'show_regions' }, icon: { textContent: '' }, querySelector() { return this.icon; } };
globalThis.window = globalThis;
globalThis.localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
globalThis.document = {
    querySelectorAll: s => (s.startsWith('.menu-check[data-ctrl="show_regions"]') ? [regionsItem] : []),
    querySelector: () => null, getElementById: id => (id === 'menu-row' ? { querySelectorAll: s => document.querySelectorAll(s) } : element()),
    documentElement: { classList: { toggle() {}, contains: () => false } },
};

const { State } = await import('../../script/state.js');
const { toggleSetting, menuSelectRadio, menuRestoreDefaults, loadSettings, saveSettings, syncSettingsMenu, menuToggleGroup, glyphInfo } = await import('../../script/settings.js');
const { TraceDataProvider } = await import('../../script/TraceDataProvider.js');
const { SETTINGS_KEY: KEY, shownChoices } = await import('../../script/appearance.js');

const mode = value => menuSelectRadio({ dataset: { ctrl: 'graph-mode', value } });

describe('the request to the backend', () => {
    const request = async settings => {
        const requests = [];
        const provider = new TraceDataProvider({ fetchGraph: async p => { requests.push(p); return { nodes: [], edges: [], timeline_nodes: [] }; }, settings });
        await provider.fetch();
        return requests[0];
    };

    it('expands every region only when they are not shown', async () => {
        expect((await request({ 'graph-mode': 'dependence-dag', show_regions: false })).expand_all_regions).toBe(true);
        expect((await request({ 'graph-mode': 'dependence-dag', show_regions: true })).expand_all_regions).toBe(false);
        expect((await request({ 'graph-mode': 'program-tree', show_regions: false })).expand_all_regions).toBe(false);
    });

    it('has the updates of a container as edges unless they are shown as nodes', async () => {
        expect((await request({})).data_as_edges).toBe(true);
        expect((await request({ 'container-updates': true })).data_as_edges).toBe(false);
    });
});

describe('drawing the graph again for a choice in the menu', () => {
    let redraws = 0;
    const pick = (ctrl, value) => menuSelectRadio({ dataset: { ctrl, value } });
    beforeEach(() => { State.settings.restoreDefaults(); redraws = 0; globalThis.settingChanged = () => { redraws++; }; });
    afterEach(() => { delete globalThis.settingChanged; });

    it('does not happen for what only the hierarchies draw while the graph is not one', () => {
        pick('group-by', 'pattern');
        expect([State.settings.get('group-by'), redraws]).toEqual(['pattern', 0]);
        mode('none');
        redraws = 0;
        pick('group-by', 'file');
        expect(redraws).toBe(0);
    });

    it('never happens for the grouping of the diagram, which has its own', () => {
        mode('circle-packing');
        redraws = 0;
        pick('diagram-group-by', 'pattern');
        expect([State.settings.get('diagram-group-by'), State.settings.get('group-by'), redraws]).toEqual(['pattern', 'region', 0]);
    });

    it('happens for it in a hierarchy, and for any other choice', () => {
        mode('circle-packing');
        redraws = 0;
        pick('group-by', 'pattern');
        expect(redraws).toBe(1);
        mode('dependence-dag');
        redraws = 0;
        pick('direction', 'horizontal');
        expect(redraws).toBe(1);
    });
});

describe('the Regions menu item and its shortcut', () => {
    beforeEach(() => {
        for (const k of Object.keys(store)) delete store[k];
        State.settings.restoreDefaults();
        Object.assign(regionsItem, { disabled: false, title: '' });
        regionsItem.icon.textContent = '';
        delete regionsItem.dataset.locked;
    });

    it('is checked and disabled in Program Tree mode, with the reason, and is as it was after leaving it', () => {
        mode('program-tree');
        expect([regionsItem.disabled, regionsItem.icon.textContent, regionsItem.title]).toEqual([true, '✓', 'Always on in Program Tree mode']);
        mode('dependence-dag');
        expect([regionsItem.disabled, regionsItem.icon.textContent, regionsItem.title]).toEqual([false, '', '']);
    });

    it('keeps the stored choice: the shortcut does nothing in Program Tree mode, and the choice returns afterwards', () => {
        toggleSetting('show_regions');
        expect(State.settings.raw('show_regions')).toBe(true);
        mode('program-tree');
        toggleSetting('show_regions');
        expect(State.settings.raw('show_regions')).toBe(true);
        mode('dependence-dag');
        expect([State.settings.get('show_regions'), regionsItem.icon.textContent]).toEqual([true, '✓']);
        toggleSetting('show_regions');
        expect([State.settings.get('show_regions'), regionsItem.icon.textContent]).toEqual([false, '']);
    });

    it('is enabled again by Restore Defaults', () => {
        mode('program-tree');
        menuRestoreDefaults();
        expect([State.settings.get('graph-mode'), regionsItem.disabled]).toEqual(['dependence-dag', false]);
    });

    it('is as stored when the settings are loaded, and the stored preference is the one saved, not the forced value', () => {
        store[KEY] = JSON.stringify({ checkboxes: { show_regions: false }, selects: { 'graph-mode': 'program-tree' } });
        loadSettings();
        expect([State.settings.get('show_regions'), State.settings.raw('show_regions'), regionsItem.disabled, regionsItem.icon.textContent]).toEqual([true, false, true, '✓']);
        saveSettings();
        expect(JSON.parse(store[KEY]).checkboxes.show_regions).toBe(false);
    });

    it('does not touch the title of an item that is not locked by a rule', () => {
        regionsItem.title = 'a title of its own';
        syncSettingsMenu();
        expect(regionsItem.title).toBe('a title of its own');
    });
});

describe('Restore Defaults', () => {
    it('opens the legend and turns snapshots off', () => {
        State.settings.set('legend-open', false);
        State.settings.set('container-snapshots', true);
        menuRestoreDefaults();
        expect([State.settings.get('legend-open'), State.settings.get('container-snapshots')]).toEqual([true, false]);
    });
});

describe('a stored choice that the menu no longer offers', () => {
    it('is dropped on load, and the default stays', () => {
        const items = ['duration-total', 'elements'].map(value => ({ dataset: { value }, querySelector: () => ({}) }));
        const real = document.querySelectorAll;
        document.querySelectorAll = sel => (sel === '.menu-radio[data-ctrl="node-color-call"]' ? items : []);
        store[KEY] = JSON.stringify({ selects: { 'node-color-call': 'fan-in' } });
        loadSettings();
        document.querySelectorAll = real;
        expect(State.settings.get('node-color-call')).toBe('duration-total');
    });
});

describe('the items for an MPI program', () => {
    const item = (cls, ctrl, value) => ({ hidden: false, dataset: { ctrl, value }, classList: { contains: c => c === cls } });
    const withItems = (items, run) => {
        const real = document.querySelectorAll;
        document.querySelectorAll = sel => (sel === '[data-mpi]' ? items : []);
        try { run(); } finally { document.querySelectorAll = real; }
    };

    it('are hidden for a trace without ranks, and shown for one with ranks', () => {
        const imbalance = item('menu-radio', 'node-color-call', 'imbalance'), comms = item('menu-check', 'communications');
        State._isMpi = false;
        withItems([imbalance, comms], () => { syncSettingsMenu(); });
        expect([imbalance.hidden, comms.hidden]).toEqual([true, true]);
        State._isMpi = true;
        withItems([imbalance, comms], () => { syncSettingsMenu(); });
        expect([imbalance.hidden, comms.hidden]).toEqual([false, false]);
    });

    it('keep the colour that is chosen shown', () => {
        const imbalance = item('menu-radio', 'node-color-call', 'imbalance');
        State._isMpi = false;
        State.settings.set('node-color-call', 'imbalance');
        withItems([imbalance], () => { syncSettingsMenu(); });
        expect(imbalance.hidden).toBe(false);
        State.settings.set('node-color-call', 'duration-total');
        withItems([imbalance], () => { syncSettingsMenu(); });
        expect(imbalance.hidden).toBe(true);
    });
});

describe('the colour menu of the legend', () => {
    it('offers what the menu shows: the colours for an MPI program are not offered for a trace of another kind', () => {
        const choices = [{ hidden: false, dataset: { value: 'duration-total' } }, { hidden: true, dataset: { value: 'imbalance' } }, { hidden: false, dataset: { value: 'dag-depth' } }];
        expect(shownChoices(choices).map(c => c.dataset.value)).toEqual(['duration-total', 'dag-depth']);
        choices[1].hidden = false;
        expect(shownChoices(choices)).toHaveLength(3);
    });

    it('also takes a list of nodes, as querySelectorAll gives', () => {
        const list = { 0: { hidden: true }, 1: { hidden: false }, length: 2 };
        expect(shownChoices(list)).toEqual([{ hidden: false }]);
    });
});

describe('stored settings from before the Aggregate setting', () => {
    const load = stored => { store[KEY] = JSON.stringify(stored); State.settings.set('aggregate', 'none'); loadSettings(); return State.settings.get('aggregate'); };

    it('become it', () => {
        expect(load({ checkboxes: { collapse_iteration: true }, selects: { aggregate_by: 'name-location' } })).toBe('name-location');
        expect(load({ checkboxes: { collapse_iteration: true }, selects: {} })).toBe('name');
        expect(load({ checkboxes: { collapse_iteration: false }, selects: { aggregate_by: 'name-location' } })).toBe('none');
    });
});

describe('the menus that a lock greys', () => {
    // an element that has data-lock: it is greyed and shut while the setting that it names is locked, and has the reason as the tooltip of its title
    const make = key => {
        const classes = new Set(), title = { title: '', dataset: {} };
        return { dataset: { lock: key }, classList: { toggle: (c, on) => { on ? classes.add(c) : classes.delete(c); }, contains: c => classes.has(c) }, querySelector: () => title, title, classes };
    };

    it('follows the lock of its setting, and says why', () => {
        const edges = make('dag-features'), original = document.querySelectorAll;
        document.querySelectorAll = s => (s === '[data-lock]' ? [edges] : []);
        try {
            State.settings.set('graph-mode', 'dependence-dag');
            syncSettingsMenu();
            expect([edges.classes.has('menu-locked'), edges.title.title]).toEqual([false, '']);
            State.settings.set('graph-mode', 'treemap');
            syncSettingsMenu();
            expect(edges.classes.has('menu-locked')).toBe(true);
            expect(edges.title.title).toMatch(/Not in the Treemap/);
            State.settings.set('graph-mode', 'dependence-dag');
            syncSettingsMenu();
            expect([edges.classes.has('menu-locked'), edges.title.title]).toEqual([false, '']);
        } finally {
            document.querySelectorAll = original;
        }
    });
});


describe('the items for the events of the trace', () => {
    const make = (kind, title = '') => {
        const classes = new Set();
        return { dataset: { inTrace: kind }, title, classList: { toggle: (c, on) => { on ? classes.add(c) : classes.delete(c); }, contains: c => classes.has(c) }, classes };
    };
    const withItems = (items, run) => {
        const real = document.querySelectorAll;
        document.querySelectorAll = sel => (sel === '[data-in-trace]' ? items : []);
        try { run(); } finally { document.querySelectorAll = real; State._eventCounts = null; }
    };

    it('are dimmed for events that the trace lacks, with the count of the others as the tooltip', () => {
        const sync = make('snapshot'), forward = make('prng', 'Random streams and their advances before calls');
        State._eventCounts = { snapshot: 0, prng: 12 };
        withItems([sync, forward], () => { syncSettingsMenu(); });
        expect([sync.classes.has('menu-absent'), sync.title]).toEqual([true, 'Not in the trace']);
        expect([forward.classes.has('menu-absent'), forward.title]).toEqual([false, 'Random streams and their advances before calls\n12 in the trace']);
    });

    it('hide a glyph button of the menu bar for events that the trace lacks, and leave its title alone', () => {
        const button = make('snapshot');
        button.classes.add('node-type');
        State._eventCounts = { snapshot: 0 };
        withItems([button], () => { syncSettingsMenu(); });
        expect([button.classes.has('menu-absent'), button.title]).toEqual([true, '']);
    });

    it('are not dimmed before a trace is loaded, and the tooltip is the one of the item', () => {
        const item = make('snapshot', 'a title');
        State._eventCounts = null;
        withItems([item], () => { syncSettingsMenu(); });
        expect([item.classes.has('menu-absent'), item.title]).toEqual([false, 'a title']);
    });

    it('follow the next trace', () => {
        const item = make('transfer');
        State._eventCounts = { transfer: 0 };
        withItems([item], () => {
            syncSettingsMenu();
            State._eventCounts = { transfer: 3 };
            syncSettingsMenu();
        });
        expect([item.classes.has('menu-absent'), item.title]).toEqual([false, '3 in the trace']);
    });
});

describe('the glyph buttons of the menu bar', () => {
    const IDS = 'container-allocations container-deallocations';
    const button = ctrl => {
        const attributes = {};
        return { dataset: { ctrl }, title: '', disabled: false, setAttribute: (k, v) => { attributes[k] = v; }, pressed: () => attributes['aria-pressed'] };
    };
    const withButtons = (buttons, run) => {
        const real = document.querySelectorAll;
        document.querySelectorAll = sel => (sel === '.node-type' ? buttons : []);
        try { run(); } finally { document.querySelectorAll = real; }
    };
    beforeEach(() => { State.settings.restoreDefaults(); });

    it('are pressed when all their checks are on, mixed when some are, and not pressed when none', () => {
        const b = button(IDS);
        withButtons([b], () => {
            State.settings.update({ 'container-allocations': false, 'container-deallocations': false });
            syncSettingsMenu();
            expect(b.pressed()).toBe('false');
            State.settings.set('container-allocations', true);
            syncSettingsMenu();
            expect(b.pressed()).toBe('mixed');
            State.settings.set('container-deallocations', true);
            syncSettingsMenu();
            expect(b.pressed()).toBe('true');
        });
    });

    it('turn all their checks on when some are off, and all off when all are on', () => {
        const b = button(IDS);
        State.settings.update({ 'container-allocations': true, 'container-deallocations': false });
        menuToggleGroup(b);
        expect([State.settings.get('container-allocations'), State.settings.get('container-deallocations')]).toEqual([true, true]);
        menuToggleGroup(b);
        expect([State.settings.get('container-allocations'), State.settings.get('container-deallocations')]).toEqual([false, false]);
    });

    it('leave a locked check out: the others decide the state and are the ones toggled', () => {
        const b = button('container-updates element-accesses');
        State.settings.lock = id => (id === 'element-accesses' ? 'held' : null);
        try {
            State.settings.update({ 'container-updates': true });
            withButtons([b], () => { syncSettingsMenu(); });
            expect([b.pressed(), b.disabled]).toEqual(['true', false]);
            menuToggleGroup(b);
            expect([State.settings.get('container-updates'), State.settings.raw('element-accesses')]).toEqual([false, false]);
        } finally {
            delete State.settings.lock;
        }
    });

    it('are disabled, with the reason, when all their checks are locked', () => {
        const b = button('element-accesses');
        mode('treemap');
        withButtons([b], () => { syncSettingsMenu(); });
        expect([b.disabled, b.dataset.reason]).toEqual([true, expect.stringMatching(/Not in the Treemap/)]);
        mode('dependence-dag');
    });

    it('have a label, the events of their kinds and the reason of a lock for the flyout', () => {
        const b = { dataset: { label: 'Transfers', inTrace: 'transfer synchronization' } };
        State._eventCounts = { transfer: 3, synchronization: 4 };
        expect(glyphInfo(b)).toEqual({ label: 'Transfers', count: 7, reason: '', state: '' });
        State._eventCounts = null;
        expect(glyphInfo(b).count).toBeNull();
    });
});
