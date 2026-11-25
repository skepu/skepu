// test_sim_selection.js — the arrow keys with a node selected and no simulation (SimulationEngine.stepFromSelection): the simulation starts, paused, at
// the selection and takes one step; nothing is done if the point is not unique.
import { describe, it, expect, vi } from 'vitest';
import { SimulationEngine } from '../../script/simulation.js';

function setup(nodes) {
  const listeners = {}, selects = [];
  const provider = {
    lastGraphNodes: nodes,
    on(name, f) { (listeners[name] ||= []).push(f); return this; },
    _emit(name, ev) { if (name === 'select') selects.push(ev); (listeners[name] || []).forEach(f => f(ev)); },
  };
  const engine = new SimulationEngine(provider, {});
  return { engine, provider, selects };
}
const node = (id, order, extra = {}) => ({ data: { id, type: 'skeleton_call', total_order: order, trace_index: order, ...extra } });
const three = () => [node('a', 100), node('b', 200), node('c', 300)];
const select = (provider, ev) => provider._emit('select', { source: 'graph', allIds: [ev.nodeId], ...ev });
const shown = selects => selects.filter(s => s.source === 'simulation').map(s => s.nodeId);

describe('the arrow keys from a selected node', () => {
  it('start a paused simulation one step from the selection', () => {
    const { engine, provider, selects } = setup(three());
    select(provider, { nodeId: 'b' });
    expect(engine.stepFromSelection(+1)).toBe(true);
    expect(shown(selects)).toEqual(['c']);
    expect(engine.isActive).toBe(true);
    expect(engine._running).toBe(false);   // paused, as when the arrow keys are used while it plays
    expect(engine._paused).toBe(true);
  });
  it('go back with the other key, and go on from there with the usual steps', () => {
    const { engine, provider, selects } = setup(three());
    select(provider, { nodeId: 'b' });
    expect(engine.stepFromSelection(-1)).toBe(true);
    engine.step(+1);
    engine.step(+1);
    expect(shown(selects)).toEqual(['a', 'b', 'c']);
  });
  it('do nothing after the last node, and do not start a simulation', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'c' });
    expect(engine.stepFromSelection(+1)).toBe(false);
    expect(engine.isActive).toBe(false);
  });
  it('go back from the first node to step 0, where nothing is selected, and no further', () => {
    const { engine, provider, selects } = setup(three());
    const clears = [];
    provider.on('clear', ev => clears.push(ev));
    select(provider, { nodeId: 'a' });
    expect(engine.stepFromSelection(-1)).toBe(true);
    expect(clears).toEqual([{ background: false }]);
    expect(engine.isActive).toBe(true);
    engine.step(-1);
    expect(clears.length).toBe(1);
    engine.step(+1);
    expect(shown(selects)).toEqual(['a']);
  });
  it('do nothing without a selection, or after it was cleared or the graph was drawn again', () => {
    const { engine, provider } = setup(three());
    expect(engine.stepFromSelection(+1)).toBe(false);
    select(provider, { nodeId: 'a' }); provider._emit('clear');
    expect(engine.stepFromSelection(+1)).toBe(false);
    select(provider, { nodeId: 'a' }); provider._emit('fetchstart');
    expect(engine.stepFromSelection(+1)).toBe(false);
  });
  it('need a unique point: a node of iterations selected as a whole is not, one iteration of it is', () => {
    const iterated = node('i', 100, { total_orders: [100, 300, 500], trace_indices: [1, 3, 5] });
    const { engine, provider, selects } = setup([iterated, node('x', 200), node('y', 400)]);
    select(provider, { nodeId: 'i' });
    expect(engine.stepFromSelection(+1)).toBe(false);
    select(provider, { nodeId: 'i', iterIdx: 1 });
    expect(engine.stepFromSelection(+1)).toBe(true);
    expect(shown(selects)).toEqual(['y']);
  });
  it('need a unique node: a gutter badge of several nodes is not', () => {
    const { engine, provider } = setup(three());
    provider._emit('select', { source: 'code-listing', nodeId: 'a', focusId: 'a', allIds: ['a', 'b'] });
    expect(engine.stepFromSelection(+1)).toBe(false);
  });
  it('do nothing for a node that is not drawn', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'gone' });
    expect(engine.stepFromSelection(+1)).toBe(false);
  });
  it('leave a running or paused simulation to the usual steps', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'a' });
    engine.stepFromSelection(+1);
    expect(engine.stepFromSelection(+1)).toBe(false);   // active: step() does it
  });
});

// ── The progress bar ──────────────────────────────────────────────────────────

function withBar(nodes, extra = {}) {
  const handlers = {};
  const bar = { style: {}, classList: { add() {}, remove() {}, toggle() {} }, addEventListener(t, f) { handlers[t] = f; }, getBoundingClientRect: () => ({ left: 0, width: 100 }) };
  const fill = { style: {} }, handle = { style: {} };
  const listeners = {};
  const provider = {
    lastGraphNodes: nodes,
    on(name, f) { (listeners[name] ||= []).push(f); return this; },
    _emit(name, ev) { (listeners[name] || []).forEach(f => f(ev)); },
  };
  let activated = 0;
  const engine = new SimulationEngine(provider, { progressEl: bar, fillEl: fill, handleEl: handle, onActivate: () => { activated++; }, ...extra });
  return { engine, provider, bar, fill, handle, handlers, activated: () => activated };
}

describe('the progress bar', () => {
  it('is shown when the setting says so, simulation or not', () => {
    const { engine, bar } = withBar(three());
    engine.setProgressBarEnabled(false);
    expect(bar.style.display).toBe('none');
    engine.setProgressBarEnabled(true);
    expect(bar.style.display).toBe('block');
  });
  it('says where a node that is selected is in the sequence, without a simulation', () => {
    const { engine, provider, fill } = withBar(three());
    engine.setProgressBarEnabled(true);
    select(provider, { nodeId: 'a' });
    expect(parseFloat(fill.style.width)).toBeCloseTo(100 / 3, 5);   // step 0 is at the left end
    select(provider, { nodeId: 'b' });
    expect(parseFloat(fill.style.width)).toBeCloseTo(200 / 3, 5);
    select(provider, { nodeId: 'c' });
    expect(parseFloat(fill.style.width)).toBeCloseTo(100, 5);    // the last at the right end
    expect(engine.isActive).toBe(false);
  });
  it('shows no position for a selection that is not unique, when the selection is cleared and when the graph is drawn again', () => {
    const iterated = node('i', 100, { total_orders: [100, 300], trace_indices: [1, 3] });
    const { engine, provider, fill, handle } = withBar([iterated, node('x', 200), node('y', 400)]);
    engine.setProgressBarEnabled(true);
    select(provider, { nodeId: 'x' });
    expect(parseFloat(fill.style.width)).toBeCloseTo(50, 5);   // x is the second of 4 entries
    expect(handle.style.visibility).toBe('');
    select(provider, { nodeId: 'i' });                                // the node of two iterations as a whole
    expect(handle.style.visibility).toBe('hidden');
    expect(fill.style.width).toBe('0%');
    select(provider, { nodeId: 'i', iterIdx: 1 });
    expect(parseFloat(fill.style.width)).toBeCloseTo(75, 5);
    provider._emit('clear');
    expect(handle.style.visibility).toBe('hidden');
    select(provider, { nodeId: 'x' });
    provider._emit('fetchstart');
    expect(handle.style.visibility).toBe('hidden');
  });
  it('follows a selection made in a view during a simulation, which pauses it', () => {
    const { engine, provider, fill, handle } = withBar(three());
    engine.setProgressBarEnabled(true);
    engine.start();
    select(provider, { nodeId: 'c' });
    expect(engine._running).toBe(false);
    expect(engine.isActive).toBe(true);
    expect(parseFloat(fill.style.width)).toBeCloseTo(100, 5);
    select(provider, { nodeId: 'gone' });                             // not an entry: no position
    expect(handle.style.visibility).toBe('hidden');
    engine.step(-1);                                                  // the steps go on from where the simulation was
    expect(parseFloat(fill.style.width)).toBeCloseTo(200 / 3, 5);
    expect(handle.style.visibility).toBe('');
    engine.stop();
  });
  it('tells the views when a drag reaches another entry, not for each movement', () => {
    const listeners = {};
    globalThis.document = { addEventListener(t, f) { listeners[t] = f; }, removeEventListener(t) { delete listeners[t]; } };
    const { engine, provider, handlers } = withBar(three());
    const sent = [];
    provider.on('select', ev => sent.push(ev.nodeId));
    engine.setProgressBarEnabled(true);
    handlers.mousedown({ clientX: 0, preventDefault() {} });          // the track is 100 px wide: step 0 at 0, the entries at 33, 67 and 100
    for (const x of [5, 10, 20, 30, 40, 55, 60, 70, 90, 95]) listeners.mousemove({ clientX: x });
    listeners.mouseup({ clientX: 95 });
    expect(sent).toEqual(['a', 'b', 'c']);
    delete globalThis.document;
  });
  it('follows the simulation while there is one, and the selection after it stopped', () => {
    const { engine, provider, fill } = withBar(three());
    engine.setProgressBarEnabled(true);
    select(provider, { nodeId: 'a' });
    engine.stepFromSelection(+1);
    expect(parseFloat(fill.style.width)).toBeCloseTo(200 / 3, 5);
    engine.stop();
    expect(parseFloat(fill.style.width)).toBeCloseTo(200 / 3, 5);   // the simulation showed b: the selection is b
  });
  it('tells the page when a simulation starts: the arrow keys, play, the bar itself', () => {
    const a = withBar(three());
    select(a.provider, { nodeId: 'a' });
    a.engine.stepFromSelection(+1);
    expect(a.activated()).toBe(1);
    const b = withBar(three());
    b.engine.start();
    b.engine.stop();
    expect(b.activated()).toBe(1);
    globalThis.document = { addEventListener() {}, removeEventListener() {} };
    const c = withBar(three());
    c.handlers.mousedown({ clientX: 10, preventDefault() {} });
    expect(c.engine.isActive).toBe(true);
    expect(c.engine._running).toBe(false);
    expect(c.activated()).toBe(1);
    delete globalThis.document;
  });
});

describe('Simulate from the selection, and the deselection that stops it', () => {
  it('starts from a unique selection: the next node is the first step', () => {
    const { engine, provider, selects } = setup(three());
    select(provider, { nodeId: 'a' });
    engine.start();
    expect(shown(selects)).toEqual(['b']);
    expect(engine._running).toBe(true);
    engine.stop();
  });
  it('starts from the beginning without a selection, with one that is not unique, or at the last node', () => {
    for (const make of [
      () => null,
      p => select(p, { nodeId: 'c' }),
      p => p._emit('select', { source: 'code-listing', nodeId: 'b', focusId: 'b', allIds: ['b', 'c'] }),
    ]) {
      const { engine, provider, selects } = setup(three());
      make(provider);
      engine.start();
      expect(shown(selects)).toEqual(['a']);
      engine.stop();
    }
  });
  it('is stopped by a click in the canvas outside of every item, which is also a deselection', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'a' });
    engine.start();
    expect(engine.isActive).toBe(true);
    provider._emit('clear', { background: true });
    expect(engine.isActive).toBe(false);
    expect(engine._running).toBe(false);
    expect(engine.stepFromSelection(+1)).toBe(false);   // no selection any more
  });
  it('is not stopped by the clear that a click on a node makes before its selection', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'a' });
    engine.start();
    engine.pause();
    provider._emit('clear', { background: false });
    select(provider, { nodeId: 'c' });
    expect(engine.isActive).toBe(true);
    engine.stop();
  });
  it('is stopped also when it is paused', () => {
    const { engine, provider } = setup(three());
    select(provider, { nodeId: 'a' });
    engine.stepFromSelection(+1);
    provider._emit('clear', { background: true });
    expect(engine.isActive).toBe(false);
  });
});

describe('the tick marks', () => {
  const marks = (count, width) => {
    let made = [];
    const ticks = { set innerHTML(_) { made = []; }, appendChild(f) { made = f.children; } };
    globalThis.document = {
      createElement: () => ({ style: {} }),
      createDocumentFragment: () => ({ children: [], appendChild(c) { this.children.push(c); } }),
    };
    const nodes = Array.from({ length: count }, (_, i) => node('n' + i, i + 1));
    const { handlers, bar, engine } = withBar(nodes, { ticksEl: ticks });
    bar.getBoundingClientRect = () => ({ left: 0, width });
    handlers.mouseenter();
    delete globalThis.document;
    return { at: made.map(t => parseFloat(t.style.left)), engine };
  };

  it('are drawn under the pointer, one for step 0 and one for each event', () => {
    const { at, engine } = marks(4, 100);
    expect(at).toEqual([0, 25, 50, 75, 100]);
    expect(engine.isActive).toBe(false);
  });
  it('are left out where the track is too narrow for them', () => {
    expect(marks(20, 100).at.length).toBe(21);
    expect(marks(21, 100).at).toEqual([]);
  });
});

describe('the playback speed', () => {
  it('sets the time between the steps', () => {
    vi.useFakeTimers();
    const { engine, selects } = setup(three());
    engine.setSpeed(2);
    engine.start();
    vi.advanceTimersByTime(499);
    expect(shown(selects)).toEqual(['a']);
    vi.advanceTimersByTime(1);
    expect(shown(selects)).toEqual(['a', 'b']);
    engine.stop();
    vi.useRealTimers();
  });
  it('applies to the wait under way, and not to a paused simulation until it goes on', () => {
    vi.useFakeTimers();
    const { engine, selects } = setup(three());
    engine.start();
    engine.setSpeed(0.5);
    vi.advanceTimersByTime(1999);
    expect(shown(selects)).toEqual(['a']);
    vi.advanceTimersByTime(1);
    expect(shown(selects)).toEqual(['a', 'b']);
    engine.pause();
    engine.setSpeed(3);
    vi.advanceTimersByTime(5000);
    expect(shown(selects)).toEqual(['a', 'b']);
    engine.stop();
    vi.useRealTimers();
  });
});

describe('step 0 and building the graph', () => {
  const frames = provider => { const out = []; provider.on('simframe', ev => out.push([ev.index, ev.step])); return out; };

  it('is where a click on the left end of the track goes, the handle shown there', () => {
    const listeners = {};
    globalThis.document = { addEventListener(t, f) { listeners[t] = f; }, removeEventListener() {} };
    const { engine, handlers, fill, handle } = withBar(three());
    engine.setProgressBarEnabled(true);
    handlers.mousedown({ clientX: 0, preventDefault() {} });
    listeners.mouseup({ clientX: 0 });
    expect(engine.isActive).toBe(true);
    expect(fill.style.width).toBe('0%');
    expect(handle.style.visibility).toBe('');
    delete globalThis.document;
  });
  it('is passed when play starts from the beginning', () => {
    const { engine, provider, selects } = setup(three());
    const clears = [];
    provider.on('clear', ev => clears.push(ev));
    engine.start();
    expect(clears.length).toBe(1);
    expect(shown(selects)).toEqual(['a']);
    engine.stop();
  });
  it('says how far the graph is built only while that is on', () => {
    const { engine, provider } = setup(three());
    const sent = frames(provider);
    engine.start();
    engine.stop();
    expect(sent).toEqual([]);
    engine.setBuildUp(true);
    provider._emit('clear');
    engine.start();
    expect(sent).toEqual([[-1, false], [0, true]]);
    expect(engine.isActive).toBe(true);
    engine.stop();
  });
  it('shows the selection that a simulation starts from, then draws the step after it', () => {
    const { engine, provider } = setup(three());
    const sent = frames(provider);
    engine.setBuildUp(true);
    select(provider, { nodeId: 'a' });
    engine.stepFromSelection(+1);
    expect(sent).toEqual([[0, false], [1, true]]);
  });
  it('rebuilds to a selection made in a view, and shows all when it is turned off', () => {
    const { engine, provider } = setup(three());
    const sent = frames(provider);
    let ended = 0;
    provider.on('simend', () => ended++);
    engine.setBuildUp(true);
    engine.start();
    select(provider, { nodeId: 'c' });
    expect(sent.at(-1)).toEqual([2, false]);
    engine.setBuildUp(false);
    expect(ended).toBe(1);
    expect(engine.isActive).toBe(true);
    engine.stop();
  });
  it('ends a simulation that builds when the graph is fetched again', () => {
    const { engine, provider } = setup(three());
    engine.setBuildUp(true);
    engine.start();
    provider._emit('fetchstart');
    expect(engine.isActive).toBe(false);
  });
});
