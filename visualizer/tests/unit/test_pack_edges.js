// test_pack_edges.js — the dependences of a node of Circle Packing (script/pack_edges.js).
import { describe, it, expect } from 'vitest';
import { indexDependences, dependenceArc } from '../../script/pack_edges.js';

const edge = (source, target, type = 'forward-dep') => ({ data: { source, target, type } });
const numbers = d => d.match(/-?[\d.]+/g).map(Number);

describe('the dependences of the nodes', () => {
  it('are listed at both ends, once for each pair and direction', () => {
    const index = indexDependences([edge('a', 'b'), edge('a', 'b', 'prng-dep'), edge('b', 'a'), edge('b', 'c', 'setup-dep')]);
    expect(index.get('a')).toEqual([{ source: 'a', target: 'b' }, { source: 'b', target: 'a' }]);
    expect(index.get('c')).toEqual([{ source: 'b', target: 'c' }]);
  });
  it('leave out decorative edges and those from a node to itself', () => {
    expect(indexDependences([edge('a', 'b', 'virtual-alias'), edge('a', 'a'), edge('a', 'b', 'tree-edge')]).size).toBe(0);
  });
});

describe('the arc of a dependence', () => {
  const a = { x: 0, y: 0, r: 10 }, b = { x: 100, y: 0, r: 20 };
  const away = (p, c) => Math.hypot(p[0] - c.x, p[1] - c.y);

  it('goes from rim to rim, its head at the target', () => {
    const { line, head } = dependenceArc(a, b, 1);
    expect(away(numbers(line).slice(0, 2), a)).toBeCloseTo(10, 2);
    expect(away(numbers(head).slice(0, 2), b)).toBeCloseTo(20, 2);
  });
  it('reaches into neighbours, which leave it no room between their rims', () => {
    const near = { x: 32, y: 0, r: 20 };
    expect(away(numbers(dependenceArc(a, near, 1).line).slice(0, 2), a)).toBeCloseTo(4.5, 2);
    expect(away(numbers(dependenceArc(a, near, 20).line).slice(0, 2), a)).toBeCloseTo(10, 2);   // zoomed in there is room
  });
  it('bends to the right of its direction, the way back to the other side', () => {
    expect(numbers(dependenceArc(a, b, 1).line)[3]).toBeGreaterThan(0);
    expect(numbers(dependenceArc(b, a, 1).line)[3]).toBeLessThan(0);
  });
  it('has a head of the same size on the screen at any zoom', () => {
    const size = k => { const n = numbers(dependenceArc(a, b, k).head); return Math.hypot(n[2] - n[4], n[3] - n[5]) * k; };
    expect(size(4)).toBeCloseTo(size(1), 2);
  });
  it('is none for circles with one centre', () => expect(dependenceArc(a, { x: 0, y: 0, r: 5 }, 1)).toBe(null));
});
