// test_analysis.js — the events-only analyses (backend/analysis.js), the trace reader and the
// critical path (backend/graph_analysis.js), on small fixtures and on the shipped DNN trace.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseTrace } from '../../script/backend/trace.js';
import * as A from '../../script/backend/analysis.js';
import { criticalPath } from '../../script/backend/graph_analysis.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '../..');
const load = rel => parseTrace(readFileSync(join(ROOT, rel), 'utf8'));
const fixture = name => load(`tests/fixtures/${name}.json`).events;

describe('parseTrace', () => {
    it('numbers the events of an array', () => {
        const { header, events } = parseTrace('[{"type":"allocation","label":"A"},{"type":"deallocation","label":"A"}]');
        expect(header).toBeNull();
        expect(events.map(e => e.idx)).toEqual([0, 1]);
    });
    it('reads { header, data }', () => {
        const { header, events } = parseTrace('{"header":{"a.cpp":"abc"},"data":[{"type":"allocation","label":"A"}]}');
        expect(header).toEqual({ 'a.cpp': 'abc' });
        expect(events).toHaveLength(1);
    });
    it('rejects other JSON', () => {
        expect(() => parseTrace('{"events":[]}')).toThrow(/Not a SkePU trace/);
        expect(() => parseTrace('3')).toThrow(/Not a SkePU trace/);
    });
});

describe('transferKind', () => {
    const kind = label => A.transferKind({ label });
    it('tells the transfers of the library from those of containers', () => {
        expect(kind('Internal (reduce-temp)')).toBe('reduce-temp');
        expect(kind('Internal (overlap-wrap)')).toBe('overlap-wrap');
        expect(kind('[Internal PRNG]')).toBe('prng');
        expect(kind('Internal something')).toBe('internal');
        expect(kind('Split train data X')).toBe('container');
    });
});

describe('queries on a small trace', () => {
    const events = fixture('map_chain');
    it('groups the time of the skeleton calls', () => {
        const r = A.timeBy(events, 'label');
        expect(r.total_us).toBe(300);
        expect(r.rows.map(x => x.key)).toEqual(['map1', 'map2', 'map3']);
        expect(r.rows[0]).toMatchObject({ count: 1, total_us: 100, mean_us: 100, share: 0.3333 });
    });
    it('rejects an unknown grouping', () => {
        expect(() => A.timeBy(events, 'colour')).toThrow(/group_by/);
    });
    it('finds events and pages them', () => {
        const all = A.findEvents(events, { type: 'skeleton_call', limit: 2 });
        expect(all).toMatchObject({ total: 3, returned: 2, offset: 0 });
        expect(all.events[0]).toMatchObject({ id: 'e4', label: 'map1', duration_us: 100 });
        expect(A.findEvents(events, { label: 'MAP', offset: 2 }).events.map(e => e.label)).toEqual(['map3']);
        expect(A.findEvents(events, { min_duration_us: 101 }).total).toBe(0);
    });
    it('counts how the containers are read and written', () => {
        const c = A.containers(events).containers.find(x => x.object_id === 1002);
        expect(c).toMatchObject({ label: 'B', allocations: 1, reads: 1, writes: 1 });
    });
});

describe('critical path', () => {
    it('is the whole chain of a chain', () => {
        const r = criticalPath(fixture('map_chain'));
        expect(r).toMatchObject({ total_us: 300, work_us: 300, parallelism: 1 });
        expect(r.path.map(n => n.label)).toEqual(['map1', 'map2', 'map3']);
    });
    it('runs the two branches of a fan-out in parallel', () => {
        const r = criticalPath(fixture('fanout'));
        expect(r).toMatchObject({ total_us: 200, work_us: 300, parallelism: 1.5 });
        expect(r.path.map(n => n.label)[0]).toBe('map1');
        expect(r.path).toHaveLength(2);
    });
});

