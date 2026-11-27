// test_color_spectrum.js — the rainbow spectrum: a backend gets a colour of a hue that differs clearly from the others'; the categories of Color by pattern share the spectrum.
import { describe, it, expect } from 'vitest';
import { TraceDataProvider, COLOR_SPECTRUMS, BACKEND_ORDER, PATTERN_ORDER, CATEGORY_ORDER, OTHER_CATEGORIES, callCategory } from '../../script/TraceDataProvider.js';
import { presentCategories } from '../../script/categories.js';

const provider = colorSpectrum => new TraceDataProvider({ fetchGraph: () => Promise.reject(new Error('none')), settings: {}, colorSpectrum });
const rgb = css => css.match(/\d+/g).map(Number);
const hue = ([r, g, b]) => {
    const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
    const h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return (h * 60 + 360) % 360;
};
const apart = (a, b) => { const d = Math.abs(a - b) % 360; return Math.min(d, 360 - d); };
const minGap = colors => {
    const hues = colors.map(c => hue(rgb(c)));
    let least = 360;
    hues.forEach((h, i) => hues.forEach((o, j) => { if (i < j) least = Math.min(least, apart(h, o)); }));
    return least;
};

describe('the rainbow spectrum', () => {
    const p = provider('rainbow');

    it('has the colours of visible light, violet to red, at hues that are the same distance apart', () => {
        const hues = COLOR_SPECTRUMS.rainbow.stops.map(c => hue(c));
        expect(hues[0]).toBeGreaterThan(260);
        expect(hues[hues.length - 1]).toBeLessThan(5);
        for (let i = 1; i < hues.length; i++) expect(Math.abs(hues[i - 1] - hues[i] - 40)).toBeLessThan(2);
    });

    it('gives every backend a hue that differs from all the others', () => {
        expect(minGap(BACKEND_ORDER.map(b => p.backendColor(b)))).toBeGreaterThanOrEqual(38);
    });

    it('puts the categories on the hues themselves, and keeps the colour of each whatever else there is', () => {
        for (const b of BACKEND_ORDER) expect(COLOR_SPECTRUMS.rainbow.stops.map(c => `rgb(${c.join(',')})`)).toContain(p.backendColor(b));
        expect(p.backendColor('CPU')).toBe(p.backendColor('CPU'));
        expect(p.backendColor('Nothing')).toBeNull();
        expect(p.patternColor('MapOverlap 3D')).toBe(p.patternColor('MapOverlap'));
    });

    it('does not change what the other spectra give', () => {
        const v = provider('viridis');
        expect(v.backendColor('OpenMP')).toBe(v.spectrumColor(1 / 5)); // the second of the six backends
    });
});

describe('the default spectrum', () => {
    const p = provider('default');

    it('goes from green to red by hue, through yellow and orange, and not through the olive that a blend by RGB has', () => {
        expect(p.spectrumColor(0)).toBe('rgb(0,255,0)');
        expect(p.spectrumColor(0.5)).toBe('rgb(255,255,0)');
        expect(p.spectrumColor(1)).toBe('rgb(255,0,0)');
        const hues = Array.from({ length: 21 }, (_, i) => hue(rgb(p.spectrumColor(i / 20))));
        for (let i = 1; i < hues.length; i++) expect(hues[i]).toBeLessThanOrEqual(hues[i - 1] + 1e-6);
        expect(hues[0]).toBeCloseTo(120, 0);
        expect(hues[20]).toBeCloseTo(0, 0);
        // saturation does not dip in the middle, as an RGB blend's does
        for (let i = 0; i <= 20; i++) { const c = rgb(p.spectrumColor(i / 20)); expect(Math.max(...c) - Math.min(...c)).toBeGreaterThanOrEqual(250); }
    });
});

describe('the categories of Color by pattern', () => {
    it('share the spectrum: the skeleton patterns first, then the other kinds of node, each with a colour of its own', () => {
        expect(CATEGORY_ORDER).toEqual([...PATTERN_ORDER, ...OTHER_CATEGORIES]);
        for (const spectrum of ['default', 'viridis', 'rainbow']) {
            const p = provider(spectrum);
            const colors = CATEGORY_ORDER.map(n => p.patternColor(n));
            expect(new Set(colors).size).toBe(CATEGORY_ORDER.length);
            colors.forEach(c => expect(c).toMatch(/^rgb\(\d+,\d+,\d+\)$/));
            expect(p.patternColor('Map 2D')).toBe(p.patternColor('Map'));
            expect(p.patternColor('Nothing')).toBeNull();
        }
    });

    it('have the darkened colour of the borders too', () => {
        const p = provider('viridis');
        for (const name of CATEGORY_ORDER) expect(p.patternColor(name, true)).not.toBe(p.patternColor(name));
    });

    it('name the nodes by their type', () => {
        expect(['skeleton_call', 'external', 'snapshot', 'transfer', 'communication', 'allocation'].map(type => callCategory({ type, pattern: 'Map 1D', label: 'x' })))
            .toEqual(['Map', 'External', 'Snapshot', 'Transfer', 'Communication', '']);
        expect(callCategory({ type: 'external', label: 'OpenCL initialization' })).toBe('Initialization');
    });
});

describe('the categories of Color by pattern that a trace has', () => {
    it('are the ones that its nodes or events are of, in the order of the pool', () => {
        expect(presentCategories([{ type: 'snapshot' }, { type: 'skeleton_call', pattern: 'MapOverlap 2D' }, { type: 'skeleton_call', pattern: 'Map 1D' },
                                  { type: 'copy' }, { type: 'allocation' }, { type: 'external', label: 'OpenCL initialization' }]))
            .toEqual(['Map', 'MapOverlap', 'External', 'Initialization', 'Snapshot']);
        expect(presentCategories([])).toEqual([]);
    });

    it('are the only ones that share the spectrum, and are spread over all of it', async () => {
        const fetchGraph = async () => ({ nodes: [], edges: [], timeline_nodes: [], categories: ['Map', 'MapOverlap', 'Snapshot'] });
        const p = new TraceDataProvider({ fetchGraph, settings: {}, colorSpectrum: 'viridis' });
        const before = p.patternColor('Snapshot');                                        // no trace yet: all categories share it
        await p.fetch();
        expect(p.patternColor('Map')).toBe(p.spectrumColor(0));
        expect(p.patternColor('MapOverlap')).toBe(p.spectrumColor(0.5));
        expect(p.patternColor('Snapshot')).toBe(p.spectrumColor(1));
        expect(p.patternColor('Snapshot')).not.toBe(before);
        expect(p.patternColor('Reduce')).toBeNull();                                      // not in the trace
    });
});

