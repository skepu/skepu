// test_source_pins.js — which view the source browser shows in place of the code.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { dockPin, showPin, pinnedView, keepPin, cycleTab, isAway, callUp, onCall } from '../../script/source_pins.js';

const values = new Map();
let saved = 0, opened = 0;
beforeEach(() => {
    keepPin({ get: key => values.get(key) ?? '', set: (key, value) => values.set(key, value) }, () => saved++, () => { opened++; values.set('source-open', true); });
    for (const name of ['guide', 'treemap']) dockPin(name, false);
    values.clear();
    saved = 0;
    opened = 0;
});

describe('the views that are tabs of the source browser', () => {
    it('show the code until one is picked', () => {
        dockPin('guide', true);
        expect(pinnedView()).toBeNull();
        showPin('guide');
        expect(pinnedView()).toBe('guide');
        showPin(null);
        expect(pinnedView()).toBeNull();
        expect(saved).toBe(2);
    });
    it('do not show one that has no tab', () => {
        dockPin('guide', true);
        showPin('guide');
        showPin('treemap');
        expect(pinnedView()).toBe('guide');
    });
    it('show the same one again when its tab comes back', () => {
        dockPin('guide', true);
        showPin('guide');
        dockPin('guide', false);   // the browser is closed
        expect(pinnedView()).toBeNull();
        showPin(null);             // nothing to leave
        dockPin('guide', true);
        expect(pinnedView()).toBe('guide');
    });
});

describe('a view that is asked for', () => {
    const called = [];
    onCall(name => called.push(name));
    beforeEach(() => { called.length = 0; });
    it('opens the closed browser that it is a tab of, and is in front when its tab is there', () => {
        values.set('guide-float', 'tab');
        expect(isAway('guide')).toBe(true);
        callUp('guide');
        expect(opened).toBe(1);
        expect(called).toEqual(['guide']);
        dockPin('guide', true);
        expect(pinnedView()).toBe('guide');
    });
    it('comes in front in an open browser', () => {
        values.set('guide-float', 'tab');
        values.set('source-open', true);
        dockPin('guide', true);
        callUp('guide');
        expect(opened).toBe(0);
        expect(pinnedView()).toBe('guide');
    });
    it('leaves the browser alone when it floats', () => {
        values.set('guide-float', 'corner:tr');
        expect(isAway('guide')).toBe(false);
        callUp('guide');
        expect(opened).toBe(0);
        expect(called).toEqual([]);
    });
});

describe('going through the tabs', () => {
    afterEach(() => vi.unstubAllGlobals());
    /** A strip with the tabs of the docked views and two files, the second of them shown under any view. */
    function strip(pins) {
        const tabs = [...pins.map(pin => ({ dataset: { pin }, classList: { contains: () => false } })),
            ...['a', 'b'].map(name => ({ name, dataset: {}, classList: { contains: () => name === 'b' } }))];
        vi.stubGlobal('document', { querySelectorAll: () => tabs, getElementById: () => null });
        for (const pin of pins) dockPin(pin, true);
        const files = [];
        return { files, go: by => cycleTab(by, (tab, index) => { showPin(null); files.push([tab.name, index]); }) };
    }
    it('takes the views first, then the files, and wraps around', () => {
        const { files, go } = strip(['treemap', 'guide']);
        showPin('treemap');
        go(1);
        expect(pinnedView()).toBe('guide');
        go(1);
        expect(files).toEqual([['a', 0]]);
    });
    it('goes backwards from the first view to the last file', () => {
        const { files, go } = strip(['treemap']);
        showPin('treemap');
        go(-1);
        expect(files).toEqual([['b', 1]]);
    });
    it('goes from the last file to the first view', () => {
        const { go } = strip(['guide']);
        go(1);
        expect(pinnedView()).toBe('guide');
    });
});

describe('the place of a window as a setting', () => {
    it('keeps a tab', async () => {
        const { parseDockSetting, formatDockSetting } = await import('../../script/legend_place.js');
        expect(parseDockSetting('tab')).toEqual({ tab: true, vertical: false });
        expect(formatDockSetting({ tab: true, x: 1, y: 2 })).toBe('tab');
    });
});
