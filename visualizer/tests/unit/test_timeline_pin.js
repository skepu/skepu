// test_timeline_pin.js — TimelineView: the item that a wheel or touch gesture started on outlives a redraw, and no longer.
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { TimelineView } from '../../script/TimelineView.js';

// the group of the plot's items, as far as the view uses it
function group() {
  const g = { children: [] };
  g.add = name => {
    const el = { name, parentNode: g, attributes: {}, setAttribute(k, v) { this.attributes[k] = v; }, removeAttribute(k) { delete this.attributes[k]; },
      get nextSibling() { return g.children[g.children.indexOf(this) + 1] ?? null; }, remove() { if (this.parentNode) g.removeChild(this); } };
    g.children.push(el);
    return el;
  };
  g.removeChild = el => { g.children.splice(g.children.indexOf(el), 1); el.parentNode = null; };
  Object.defineProperty(g, 'firstChild', { get: () => g.children[0] ?? null });
  g.insertAdjacentHTML = (where, name) => g.add(name);
  return g;
}

describe('the item that a gesture started on', () => {
  let g, v;
  const shown = () => g.children.filter(c => c.attributes.visibility !== 'hidden').map(c => c.name);
  beforeEach(() => {
    vi.useFakeTimers();
    g = group();
    v = Object.assign(Object.create(TimelineView.prototype), { _plotItems: g, _pinned: null, _outdated: null, _pinTimer: null });
  });
  afterEach(() => vi.useRealTimers());

  it('stays when the gesture brought no redraw', () => {
    v._pin(g.add('bar'));
    vi.advanceTimersByTime(5000);
    expect(shown()).toEqual(['bar']);
  });

  it('is kept hidden through a redraw, and goes when the gesture is over', () => {
    const bar = g.add('bar');
    v._pin(bar);
    v._replaceItems('bar again');
    expect(bar.parentNode).toBe(g);
    expect(shown()).toEqual(['bar again']);
    vi.advanceTimersByTime(500);
    v._pin(bar);   // the gesture goes on: its events still come to the hidden element
    vi.advanceTimersByTime(500);
    expect(bar.parentNode).toBe(g);
    vi.advanceTimersByTime(100);
    expect(g.children.map(c => c.name)).toEqual(['bar again']);
  });

  it('that was replaced goes without taking the item of the next gesture along', () => {
    v._pin(g.add('bar'));
    v._replaceItems('bar again');
    v._pin(g.children.at(-1));   // another gesture before the first is over
    vi.advanceTimersByTime(600);
    expect(shown()).toEqual(['bar again']);
    expect(g.children).toHaveLength(1);
  });
});
