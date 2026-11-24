// test_legend_keys.js — the legend entry of each kind of node and edge (LegendView.keyFor): the hover and the lock mark the elements of an entry by it, so a kind
// of node that has an entry in the legend but no key shows "0 in the graph" and cannot be marked (the snapshot entry once did).
import { describe, it, expect } from 'vitest';
import { LegendView } from '../../script/LegendView.js';

const node = type => ({ isNode: () => true, data: () => ({ type }) });
const edge = data => ({ isNode: () => false, data: () => data });
const legend = new LegendView(null, {}, {});

describe('the key of a legend entry', () => {
  // the kinds of node that render() has an entry for
  const entries = { skeleton_call: 'skeleton', external: 'external', scalar: 'scalar-node', transfer: 'transfer', compile: 'compile', communication: 'communication',
    container_update: 'container_update', allocation: 'allocation', deallocation: 'deallocation', snapshot: 'snapshot', region: 'region', fusion: 'fusion' };
  for (const [type, key] of Object.entries(entries))
    it(`is ${key} for a ${type} node`, () => expect(legend.keyFor(node(type))).toBe(key));

  it('is the random stream for an allocation of one', () => {
    expect(legend.keyFor({ isNode: () => true, data: () => ({ type: 'allocation', is_prng: true }) })).toBe('prng-node');
  });
  it('is there for the edges that have an entry', () => {
    expect(legend.keyFor(edge({ type: 'anti-dep' }))).toBe('anti-dep');
    expect(legend.keyFor(edge({ type: 'setup-dep' }))).toBe('setup-dep');
    expect(legend.keyFor(edge({ type: 'prng-dep' }))).toBe('prng-dep');
    expect(legend.keyFor(edge({ type: 'virtual-alias' }))).toBe('virtual-alias');
    expect(legend.keyFor(edge({ access_mode: 'elwise' }))).toBe('elwise');
    expect(legend.keyFor(edge({ access_mode: 'scalar' }))).toBe('scalar');
    expect(legend.keyFor(edge({ type: 'forward-dep' }))).toBe('proxy');
  });
});
