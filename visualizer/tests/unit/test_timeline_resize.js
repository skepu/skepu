// test_timeline_resize.js — TimelineView: a pane of another width keeps showing the same interval of the trace when it is zoomed in.
import { describe, it, expect } from 'vitest';
import { TimelineView } from '../../script/TimelineView.js';
import { makeView } from '../../script/timeline/draw.js';
import { METRICS as M } from '../../script/timeline/style.js';

// the zoom and scroll of a view, without a page: the layout is the one of the view's own _layout
function view(width, scale) {
  const model = { range: { minT: 1000, span: 10000 } };
  const v = Object.create(TimelineView.prototype);
  Object.assign(v, { _model: model, _scale: scale, _paneOpen: true, _zoomBar: null, scales: [], _containerEl: { clientWidth: width, scrollLeft: 0 } });
  v._onScaleChange = s => v.scales.push(s);
  v._layout = anchor => {
    const c = v._containerEl;
    v._view = makeView(model, c.clientWidth * v._scale);
    if (anchor) c.scrollLeft = Math.round(Math.max(0, v._view.x(model.range.minT + anchor.t) - anchor.vx));
    v._layoutWidth = c.clientWidth;
    v._noteShown();
  };
  v._layout(null);
  return v;
}
const shown = v => {
  const c = v._containerEl;
  return [c.scrollLeft / v._view.pxPerUs, (c.scrollLeft + c.clientWidth - M.labelW) / v._view.pxPerUs];
};
const resize = (v, width) => { v._containerEl.clientWidth = width; v._resized(); };
const scrollTo = (v, left) => { v._containerEl.scrollLeft = left; v._noteShown(); };

describe('a timeline pane that changes width', () => {
  it('shows the same interval when it is zoomed in', () => {
    const v = view(800, 5);
    scrollTo(v, 1200);
    const before = shown(v);
    for (const width of [1100, 500, 900]) {
      resize(v, width);
      shown(v).forEach((t, i) => expect(Math.abs(t - before[i]) * v._view.pxPerUs).toBeLessThan(1));
    }
    expect(v.scales.length).toBe(3);   // the page is told of the zoom
  });
  it('does not drift over many small steps', () => {
    const v = view(800, 20);
    scrollTo(v, 3333);
    const before = shown(v);
    for (let width = 801; width <= 1000; width++) resize(v, width);
    for (let width = 999; width >= 800; width--) resize(v, width);
    expect(v._scale).toBeCloseTo(20, 6);
    shown(v).forEach((t, i) => expect(t).toBeCloseTo(before[i], 0));
  });
  it('takes the interval that was scrolled to last', () => {
    const v = view(800, 5);
    resize(v, 900);
    scrollTo(v, 2000);
    const before = shown(v);
    resize(v, 700);
    expect(Math.abs(shown(v)[0] - before[0]) * v._view.pxPerUs).toBeLessThan(1);
  });
  it('does not read the interval from a pane that has changed and is not laid out yet', () => {
    const v = view(800, 5);
    scrollTo(v, 1000);
    const kept = { ...v._visible };
    v._containerEl.clientWidth = 600;
    scrollTo(v, 400);   // the browser clamps the scroll position before the observer is called
    expect(v._visible).toEqual(kept);
  });
  it('keeps the zoom of the whole trace', () => {
    const v = view(800, 1);
    resize(v, 1200);
    expect(v._scale).toBe(1);
    expect(v.scales).toEqual([]);
  });
});
