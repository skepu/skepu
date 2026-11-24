// test_memory_profile.js — the host memory over time from the allocation and deallocation events, and the stop-gap that makes up sizes for traces that have none.
import { describe, it, expect } from 'vitest';
import { memoryProfile, mockAllocationSizes } from '../../script/backend/memory.js';

const alloc = (id, time, elements, extra = {}) => ({ type: 'allocation', object_id: id, label: 'c' + id, time, elements, element_size: 4, element_type: 'float', ...extra });
const free = (id, time, elements) => ({ type: 'deallocation', object_id: id, label: 'c' + id, time, elements, element_size: 4, element_type: 'float' });

describe('the profile of the host memory', () => {
    it('adds the bytes of a container when it is allocated and takes them off when it is freed', () => {
        const p = memoryProfile([alloc(1, 10, 100), alloc(2, 20, 50), free(1, 30, 100), free(2, 40, 50)]);
        expect(p.points.map(([t, bytes]) => [t, bytes])).toEqual([[10, 400], [20, 600], [30, 200], [40, 0]]);
        expect(p.points.map(([, , kind, changed, label]) => [kind, changed, label])).toEqual([[1, 400, 'c1'], [1, 200, 'c2'], [-1, 400, 'c1'], [-1, 200, 'c2']]);
        expect(p.peak).toEqual({ bytes: 600, time: 20 });
        expect(p.sized).toBe(true);
        expect(p.mocked).toBe(false);
    });

    it('keeps the region that the container was allocated in', () => {
        const p = memoryProfile([alloc(1, 10, 100, { region: 'train' }), free(1, 30, 100), alloc(2, 40, 1)]);
        expect(p.containers.map(c => c.region).sort()).toEqual([null, 'train']);
    });

    it('lists the containers with when they lived, those never freed with no end', () => {
        const p = memoryProfile([alloc(1, 10, 100), alloc(2, 20, 50), free(1, 30, 100)]);
        expect(p.containers.map(c => [c.id, c.t0, c.t1, c.bytes]).sort((a, b) => a[0] - b[0])).toEqual([[1, 10, 30, 400], [2, 20, null, 200]]);
    });

    it('takes off what it added, not what the deallocation says, and ignores a container it did not see', () => {
        const p = memoryProfile([alloc(1, 10, 100), free(1, 20, 7), free(9, 25, 5)]);
        expect(p.points.map(([t, bytes, kind, changed]) => [t, bytes, kind, changed])).toEqual([[10, 400, 1, 400], [20, 0, -1, 400]]);   // the deallocation frees what the allocation gave
    });

    it('is null without allocation events, and says when no container has a size', () => {
        expect(memoryProfile([{ type: 'skeleton_call', time: 1 }])).toBeNull();
        expect(memoryProfile([alloc(1, 10, 0)]).sized).toBe(false);
    });
});

describe('the sizes made up for traces without them (TEMPORARY(mock-allocation-sizes))', () => {
    it('takes the elements from transfers, then from the calls, 4 bytes each, and marks the events', () => {
        const events = [
            { type: 'allocation', object_id: 1, label: 'a', time: 1 }, { type: 'allocation', object_id: 2, label: 'b', time: 2 }, { type: 'allocation', object_id: 3, label: 'c', time: 3 },
            { type: 'transfer', object_id: 1, elements: 100 },
            { type: 'skeleton_call', elements: [10, 20], outputs: [2], elwise_inputs: [1] },
            { type: 'deallocation', object_id: 1, label: 'a', time: 4 },
        ];
        mockAllocationSizes(events);
        expect(events.filter(e => e.type.endsWith('allocation')).map(e => [e.object_id, e.elements, e.element_size, e.mocked])).toEqual([[1, 100, 4, true], [2, 200, 4, true], [3, 0, 4, true], [1, 100, 4, true]]);
        expect(memoryProfile(events).mocked).toBe(true);
    });

    it('leaves the events that have a size alone', () => {
        const events = [alloc(1, 1, 10, { element_size: 8, element_type: 'double' })];
        mockAllocationSizes(events);
        expect(events[0]).toMatchObject({ elements: 10, element_size: 8, element_type: 'double' });
        expect(events[0].mocked).toBeUndefined();
    });
});
