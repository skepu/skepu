// test_aggregated_measures.js — the colour and size measures of a node that stands for several iterations (Aggregate) are over its iterations, in the graph and the timeline.
import { describe, it, expect } from 'vitest';
import { TraceDataProvider, buildMinmax } from '../../script/TraceDataProvider.js';

const call = (id, durations, extra = {}) => ({ data: { type: 'skeleton_call', id, duration: durations[0], durations, iteration_count: durations.length, elements: [10, 10], ...extra } });
const nodes = [call('loop', [10, 20, 30]), call('once', [40]), call('short', [5])];
const ele = data => ({ data: key => data[key] });
const provider = mode => new TraceDataProvider({ fetchGraph: () => Promise.reject(new Error('none')), settings: { 'node-color-call': mode } });

describe('the total time of an aggregated node', () => {
    it('is the sum of its iterations, on a scale of the totals', () => {
        const mm = buildMinmax(nodes, []);
        expect(mm['duration-total']).toEqual({ min: 5, max: 60 });
        const p = provider('duration-total');
        expect(p.normFromEle('node-color-call', ele(nodes[0].data), mm)).toBe(1);                       // 60, not the 10 of the first iteration
        expect(p.normFromEle('node-color-call', ele(nodes[1].data), mm)).toBeCloseTo(35 / 55, 6);
        expect(p.normFromData('node-color-call', nodes[0].data, mm)).toBe(1);
    });

    it('is unchanged for a node that is not aggregated', () => {
        expect(buildMinmax([call('a', [7]), call('b', [9])], [])['duration-total']).toEqual({ min: 7, max: 9 });
    });
});

describe('the other measures of an aggregated node', () => {
    it('add up the work, and average the rates', () => {
        const mm = buildMinmax(nodes, []);
        expect(mm.elements).toEqual({ min: 100, max: 300 });                                             // 3 iterations of 100 elements
        expect(mm['duration-per-element']).toEqual({ min: 0.05, max: 0.4 });                              // loop: 60 over 300
        expect(provider('elements').dataValue('elements', nodes[0].data)).toBe(300);
        expect(provider('x').dataValue('duration-per-element', nodes[0].data)).toBeCloseTo(0.2, 6);
        expect(provider('x').dataValue('iterations', nodes[0].data)).toBe(3);
    });
});

describe('the time of snapshots and collectives', () => {
    const snap = { data: { type: 'snapshot', id: 's', start: 0, end: 500, duration: 500, durations: [500, 700], iteration_count: 2 } };
    const comm = { data: { type: 'communication', id: 'k', start: 0, end: 5, duration: 5, durations: [5] } };

    it('is on the scale of the calls, and of the total over the iterations', () => {
        const mm = buildTimeline_([...nodes, snap, comm]);
        expect(mm['duration-total']).toEqual({ min: 5, max: 1200 });
        const p = provider('duration-total');
        expect(p.normFromEle('node-color-call', ele(snap.data), mm)).toBe(1);
        expect(p.normFromEle('node-color-call', ele(comm.data), mm)).toBe(0);
    });
});
const buildTimeline_ = nodes => buildMinmax(nodes, []);

