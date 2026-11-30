// test_initialization.js — the initialization events of a trace, which Trace > Include Initialization Events can leave out before any view sees them.
import { describe, it, expect, beforeAll } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isInitialization, evictInitialization } from '../../script/initialization.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../..');

// the backend worker, loaded once
const replies = {};
let seq = 0;
const call = async (type, payload = {}) => {
    const id = String(++seq);
    await globalThis.self.onmessage({ data: { id, type, ...payload } });
    return replies[id];
};
beforeAll(async () => {
    globalThis.self = { postMessage: m => { replies[m.id] = m; }, location: { href: 'file://' + join(ROOT, 'script/backend/visualizer.js') }, addEventListener() {} };
    await import(join(ROOT, 'script/backend/visualizer.js'));
});

describe('what an initialization event is', () => {
    it('is an external event of the start of a backend', () => {
        expect(isInitialization({ type: 'external', label: 'OpenCL initialization' })).toBe(true);
        expect(isInitialization({ type: 'external', label: 'CUDA initialization' })).toBe(true);
        expect(isInitialization({ type: 'external', label: 'CUDA bandwidth measurement' })).toBe(true);
        expect(isInitialization({ type: 'external', label: 'fill' })).toBe(false);
        expect(isInitialization({ type: 'skeleton_call', label: 'initialization' })).toBe(false);
    });

    it('is replaced by an event of no type that is read, the others keep their places', () => {
        const events = [{ type: 'external', label: 'OpenCL initialization' }, { type: 'skeleton_call', label: 'a' }];
        const kept = evictInitialization(events);
        expect(kept.map(e => e.type)).toEqual(['evicted', 'skeleton_call']);
        expect(kept[1]).toBe(events[1]);
        const none = [{ type: 'skeleton_call' }];
        expect(evictInitialization(none)).toBe(none);
    });
});

describe('the graph of a trace without its initialization events', () => {

    beforeAll(async () => {
        const text = readFileSync(join(ROOT, 'examples/dnn_cifar10/trace_dnn_cifar10_opencl.json'), 'utf-8');
        await call('load', { traceJson: text, traceFilename: 'trace.json', cppFiles: {}, snapshotFiles: {} });
    });

    const labels = g => g.timeline_nodes.map(n => n.data.label);
    const start = g => Math.min(...g.timeline_nodes.map(n => n.data.start ?? n.data.region_start).filter(v => v != null));

    it('has them by default', async () => {
        const g = await call('graph', { show_regions: true });
        expect(labels(g).filter(l => /initialization/.test(l)).length).toBeGreaterThan(0);
    });

    it('does not have them, nor in the badges, nor in the count of events, and starts at the first other event', async () => {
        const all = await call('graph', { show_regions: true });
        const g = await call('graph', { show_regions: true, ignore_initialization: true });
        expect(labels(g).some(l => /initialization/.test(l))).toBe(false);
        expect(g.badge_nodes.some(n => /initialization/.test(n.data.label ?? ''))).toBe(false);
        expect(g.nodes.some(n => /initialization/.test(n.data.label ?? ''))).toBe(false);
        expect(g.event_count).toBe(all.event_count - labels(all).filter(l => /initialization/.test(l)).length);
        expect(start(g)).toBeGreaterThan(start(all));
        expect(g.timeline_nodes.length).toBe(all.timeline_nodes.length - (labels(all).length - labels(g).length));
    });

    it('has the categories of the trace, without the initialization when it is left out', async () => {
        const all = await call('graph', { show_regions: true });
        const g = await call('graph', { show_regions: true, ignore_initialization: true });
        expect(all.categories).toContain('Initialization');
        expect(g.categories).not.toContain('Initialization');
        expect(g.categories).toEqual(all.categories.filter(c => c !== 'Initialization'));
        expect(all.categories.indexOf('Map')).toBeLessThan(all.categories.indexOf('External'));
    });

    it('is the graph of the trace again when they are back', async () => {
        const g = await call('graph', { show_regions: true });
        expect(labels(g).some(l => /initialization/.test(l))).toBe(true);
    });
});
