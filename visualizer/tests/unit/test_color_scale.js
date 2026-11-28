// test_color_scale.js — the log scale of the node colours.
import { describe, it, expect } from 'vitest';
import { TraceDataProvider, buildMinmax } from '../../script/TraceDataProvider.js';
import { Settings, SETTING_DEFS } from '../../script/settings_model.js';

const node = data => ({ data: { type: 'skeleton_call', ...data } });
const nodes = [node({ duration: 0, dag_depth: 0 }), node({ duration: 1, dag_depth: 1 }), node({ duration: 10, dag_depth: 2 }), node({ duration: 100, dag_depth: 4 })];
const provider = settings => new TraceDataProvider({ fetchGraph: () => Promise.reject(new Error('none')), settings });
const colors = (p, key) => nodes.map(n => p.normFromData(key, n.data, buildMinmax(nodes, [])));

describe('the log scale of the node colours', () => {
    it('spaces values by their ratios, with 0 and the smallest value above it at the low end', () => {
        const p = provider({ 'node-color-call': 'duration-total', 'node-color-log': true });
        const [zero, one, ten, hundred] = colors(p, 'node-color-call');
        expect([zero, one, hundred]).toEqual([0, 0, 1]);
        expect(ten).toBeCloseTo(0.5, 6);
        const ele = data => ({ data: key => data[key] });
        expect(p.normFromEle('node-color-call', ele(nodes[2].data), buildMinmax(nodes, []))).toBeCloseTo(0.5, 6);
    });

    it('is linear when off, and leaves the sizes linear', () => {
        expect(colors(provider({ 'node-color-call': 'duration-total' }), 'node-color-call')).toEqual([0, 0.01, 0.1, 1]);
        expect(colors(provider({ 'node-size-call': 'duration-total', 'node-color-log': true }), 'node-size-call')).toEqual([0, 0.01, 0.1, 1]);
    });

    it('is locked off where the colours are categories, and keeps the choice', () => {
        const s = new Settings(SETTING_DEFS, { 'node-color-log': true, 'node-color-call': 'pattern' });
        expect(s.get('node-color-log')).toBe(false);
        expect(s.lock('node-color-log')).toBeTruthy();
        s.set('node-color-call', 'elements');
        expect(s.get('node-color-log')).toBe(true);
    });
});
