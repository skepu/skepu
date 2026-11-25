// test_build_state.js — what a playback that builds the views has reached (script/build_state.js).
import { describe, it, expect } from 'vitest';
import { reachedAt, timelineShown, orderOf, placeItems } from '../../script/build_state.js';

const step = (id, order, iterIdx = 0) => ({ id, order, iterIdx });
// a, then two iterations of b around c
const entries = [step('a', 100), step('b', 200), step('c', 300), step('b', 400, 1)];

describe('what a step has reached', () => {
  it('is nothing at step 0 that has a place in the trace', () => {
    const r = reachedAt(entries, -1);
    expect(r.node('a')).toBe(false);
    expect(r.node('x', 50)).toBe(false);
    expect(r.node('y')).toBe(true);   // no place: always there
  });
  it('is a node from its first step, and an iteration from its own', () => {
    const r = reachedAt(entries, 1);
    expect([r.node('a'), r.node('b'), r.node('c')]).toEqual([true, true, false]);
    expect([r.iteration('b', 0), r.iteration('b', 1)]).toEqual([true, false]);
  });
  it('has what is no step once the playback is past its place', () => {
    expect(reachedAt(entries, 1).node('x', 250)).toBe(false);
    expect(reachedAt(entries, 2).node('x', 250)).toBe(true);
    expect(reachedAt(entries, 2).iteration('x', 1, 350)).toBe(false);
  });
  it('takes the place of an iteration from the node data', () => {
    expect(orderOf({ total_order: 1, total_orders: [1, 7] }, 1)).toBe(7);
    expect(orderOf({ total_order: 3 })).toBe(3);
  });
});

describe('the places of the timeline nodes', () => {
  it('come from the badge nodes, a node without one keeping its own', () => {
    const timeline = [{ data: { id: 'a', total_order: 1 } }, { data: { id: 'm' } }, { data: { id: 'k' } }];
    placeItems(timeline, [{ data: { id: 'a', total_order: 1, total_orders: [1, 5] } }, { data: { id: 'm', total_order: 7 } }]);
    expect(timeline.map(n => [n.data.total_order, n.data.total_orders])).toEqual([[1, [1, 5]], [7, undefined], [undefined, undefined]]);
  });
});

describe('the items of the timeline', () => {
  const item = (idx, id, t0, t1, extra = {}) => ({ idx, id, iter: 0, style: 'call', t0, t1, src: { d: {} }, ...extra });
  const items = [
    item(0, 'r', 0, 100, { style: 'region', src: { d: {} } }),
    item(1, 'a', 10, 20),
    item(2, 'b', 30, 40),
    item(3, 't', 12, 18, { style: 'transfer', src: { d: { total_orders: [250] } } }),
    item(4, 'r2', 50, 60, { style: 'region' }),
    item(5, 'thread:0', 5, 15, { style: 'thread-run', thread: 0 }),
    item(6, 'thread:0', 25, 35, { style: 'thread-run', thread: 0 }),
  ];
  const at = index => [...timelineShown(items, reachedAt(entries, index))].sort();

  it('are none at step 0', () => expect(at(-1)).toEqual([]));
  it('are those of the steps, the regions around them and the runs that started before their ends', () => {
    expect(at(0)).toEqual([0, 1, 5]);
    expect(at(1)).toEqual([0, 1, 2, 5, 6]);
  });
  it('include one without a step when the playback is past it', () => expect(at(2)).toContain(3));
});
