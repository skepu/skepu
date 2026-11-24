// test_thread_strips.js — the runs of the threads (SKEPU_TRACE_THREADS) as rows of the timeline: a row for each thread or each CPU, colours, migration ticks.
import { describe, it, expect } from 'vitest';
import { buildTimeline, stackRows, tooltip } from '../../script/timeline/model.js';
import { METRICS, CORE_COLORS } from '../../script/timeline/style.js';

const call = { data: { id: 'n1', type: 'skeleton_call', label: 'work', backend: 'OpenMP', start: 0, end: 1000, intervals: [[0, 1000]], elements: [10] } };
const info = { threads: [{ index: 0, tid: 10, main: true }, { index: 1, tid: 11, main: false }],
  cpus: [{ cpu: 0, core: 0, type: 'P' }, { cpu: 1, core: 0, type: 'P' }, { cpu: 16, core: 8, type: 'E' }], sampling: { period_us: 200 } };
// the main thread on CPU 0; thread 1 on CPU 1, then (without a pause) on CPU 16, then after a pause of 1300 µs back on CPU 1
const runs = [[0, 0, 900, 0], [1, 100, 400, 1], [1, 400, 700, 16], [1, 2000, 2100, 1]];
const model = mode => buildTimeline([call], { threads: { runs, info, mode, open: true } });

describe('the rows of the threads', () => {
  it('names a core by its place among the cores of its kind, not by the id of the system', () => {
    const big = { threads: [{ index: 0, tid: 1, main: true }], sampling: { period_us: 200 },
      cpus: [{ cpu: 0, core: 0, type: 'P' }, { cpu: 1, core: 0, type: 'P' }, { cpu: 2, core: 4, type: 'P' }, { cpu: 3, core: 4, type: 'P' },
             { cpu: 4, core: 32, type: 'E' }, { cpu: 5, core: 33, type: 'E' }, { cpu: 6, core: 34, type: 'E' }] };
    const m = buildTimeline([call], { threads: { runs: [[0, 0, 100, 1], [0, 200, 300, 6]], info: big, mode: 'by-thread', open: true } });
    const [first, second] = m.items.filter(i => i.style === 'thread-run');
    expect(tooltip(first, m)).toContain('on CPU 1 (performance core 1 of 2, thread 2 of 2)');     // the two threads of a core share it
    expect(tooltip(second, m)).toContain('on CPU 6 (efficiency core 3 of 3)');       // the id of the system is 34
    expect(tooltip(second, m)).not.toContain('34');
  });
  it('has the rows of the threads, with no CPU in the tooltips, for runs without a CPU (macOS), also when the rows by core are asked for', () => {
    const noCpu = { threads: [{ index: 0, tid: 1, main: true }, { index: 1, tid: 2, main: false }], cpus: [], sampling: { period_us: 200 } };
    for (const mode of ['by-thread', 'by-core']) {
      const m = buildTimeline([call], { threads: { runs: [[0, 0, 500, -1], [1, 100, 300, -1]], info: noCpu, mode, open: true } });
      expect(m.rows.find(r => r.kind === 'threads').label).toBe('Threads');
      expect(m.rows.filter(r => r.kind === 'strip').length).toBe(2);
      const run = m.items.find(i => i.style === 'thread-run');
      expect(tooltip(run, m)).toContain('ran ');
      expect(tooltip(run, m)).not.toContain('CPU');
    }
  });
  it('has no rows without runs, and none when it is off', () => {
    expect(buildTimeline([call], {}).rows.some(r => r.kind === 'strip')).toBe(false);
    expect(buildTimeline([call], { threads: { runs, info, mode: 'off' } }).rows.some(r => r.kind === 'strip')).toBe(false);
  });
  it('has a header, then a thin row for each thread', () => {
    const m = model('by-thread');
    expect(m.rows.filter(r => r.kind === 'threads').length).toBe(1);
    const strips = m.rows.filter(r => r.kind === 'strip');
    expect(strips.length).toBe(2);
    expect(strips[0].label).toBe('main');
    expect(strips[0].h).toBe(METRICS.stripH);
    expect(m.rowsHeight).toBeGreaterThan(m.rows.find(r => r.kind === 'backend').y + METRICS.rowH);
  });
  it('colours a run by the kind of core, and puts a tick where the thread moved', () => {
    const m = model('by-thread');
    const runItems = m.items.filter(i => i.style === 'thread-run');
    expect(runItems.length).toBe(4);
    expect(runItems.find(i => i.src.run.cpu === 16).fill).toBe(CORE_COLORS.E);
    expect(runItems.find(i => i.src.run.cpu === 0).fill).toBe(CORE_COLORS.P);
    const ticks = m.items.filter(i => i.style === 'migration');
    expect(ticks.length).toBe(2);
    expect(ticks[0].moved).toBe(true);     // from CPU 1 to CPU 16 without a pause
    expect(ticks[1].moved).toBe(false);    // back after not running for 1300 µs: a wake-up, not a move
    expect(tooltip(ticks[0], m)).toContain('moved from CPU 1 to CPU 16, P-core to E-core');
    expect(tooltip(ticks[1], m)).toContain('resumed from CPU 16 to CPU 1');
  });
  it('puts the threads of a core next to each other, with one shade, whatever the numbers of the CPUs are', () => {
    // the siblings are numbered as many Intel systems do: CPU 0 and CPU 2 share core 0, CPU 1 and CPU 3 share core 1
    const apart = { threads: [{ index: 0, tid: 1, main: true }], sampling: { period_us: 200 },
      cpus: [{ cpu: 0, core: 0, type: 'P' }, { cpu: 1, core: 1, type: 'P' }, { cpu: 2, core: 0, type: 'P' }, { cpu: 3, core: 1, type: 'P' }, { cpu: 4, core: 8, type: 'E' }] };
    const m = buildTimeline([call], { threads: { runs: [0, 1, 2, 3, 4].map(c => [0, c * 100, c * 100 + 50, c]), info: apart, mode: 'by-core', open: true } });
    const strips = m.rows.filter(r => r.kind === 'strip');
    expect(strips.map(r => r.cpu)).toEqual([0, 2, 1, 3, 4]);
    expect(strips.map(r => r.label)).toEqual(['P1', '', 'P2', '', 'E1']);      // a label for each core, on its first row
    expect(strips[0].shade).toBe(strips[1].shade);
    expect(strips[2].shade).toBe(strips[3].shade);
    expect(strips[0].shade === strips[2].shade).toBe(false);
  });
  it('labels only some of the thin rows: every other thread, and the cores with a label that is centred on their rows', () => {
    const many = { threads: Array.from({ length: 6 }, (_, i) => ({ index: i, tid: 10 + i, main: i === 0 })), sampling: { period_us: 200 },
      cpus: Array.from({ length: 6 }, (_, c) => ({ cpu: c, core: 32 + c, type: 'E' })) };
    const byThread = buildTimeline([call], { threads: { runs: [0, 1, 2, 3, 4, 5].map(t => [t, 0, 100, t]), info: many, mode: 'by-thread', open: true } });
    expect(byThread.rows.filter(r => r.kind === 'strip').map(r => r.label)).toEqual(['main', '', 'T2', '', 'T4', '']);
    const byCore = buildTimeline([call], { threads: { runs: [0, 1, 2, 3, 4, 5].map(t => [t, 0, 100, t]), info: many, mode: 'by-core', open: true } });
    expect(byCore.rows.filter(r => r.kind === 'strip').map(r => r.label)).toEqual(['E1', '', 'E3', '', 'E5', '']);
    const pairs = buildTimeline([call], { threads: { runs: [[0, 0, 100, 0], [0, 0, 100, 1]], info, mode: 'by-core', open: true } });
    expect(pairs.rows.filter(r => r.kind === 'strip')[0].labelSpan).toBe(2);
  });
  it('has a row for each CPU that was used, the performance cores first, and only the moves as ticks', () => {
    const m = model('by-core');
    const labels = m.rows.filter(r => r.kind === 'strip').map(r => r.label);
    expect(labels).toEqual(['P1', '', 'E1']);       // the two threads of the performance core have one label; the efficiency core has one thread and a label
    expect(m.items.filter(i => i.style === 'migration').length).toBe(1);
  });
  it('is only the header when it is folded, and stays out of the way of the other rows', () => {
    const m = buildTimeline([call], { threads: { runs, info, mode: 'by-thread', open: false } });
    expect(m.rows.filter(r => r.kind === 'strip').length).toBe(0);
    expect(m.rows.filter(r => r.kind === 'threads')[0].toggle).toBe('closed');
    stackRows(m, 30);
    expect(m.rows.find(r => r.kind === 'backend').h).toBe(30);
    expect(m.rows.find(r => r.kind === 'threads').h).toBe(METRICS.headerH);
  });
  it('is part of the time of the trace after the first event, not before it', () => {
    const m = buildTimeline([call], { threads: { runs: [[0, -500, 2500, 0]], info, mode: 'by-thread' } });
    expect(m.range.minT).toBe(0);
    expect(m.range.maxT).toBe(2500);
  });
});

describe('the start of the trace', () => {
  // the sampler of the threads runs from the start of the process: the trace starts at its first event
  const late = { data: { id: 'n2', type: 'skeleton_call', label: 'late', backend: 'OpenMP', start: 500, end: 1000, intervals: [[500, 1000]], elements: [10] } };
  const withRuns = rs => buildTimeline([late], { threads: { runs: rs, info, mode: 'by-thread', open: true } });

  it('is the first event: the runs before it are left out, the one across it starts there', () => {
    const m = withRuns([[0, 0, 300, 0], [0, 300, 700, 0], [1, 800, 900, 1]]);
    expect(m.range.minT).toBe(500);
    const spans = m.items.filter(i => i.style === 'thread-run').map(i => [i.t0, i.t1]);
    expect(spans).toEqual([[500, 700], [800, 900]]);
  });

  it('is not moved by runs that are before it, and nothing changes for runs inside the trace', () => {
    expect(withRuns([[0, 0, 300, 0]]).range.minT).toBe(500);
    const inside = withRuns([[0, 600, 700, 0]]);
    expect(inside.items.filter(i => i.style === 'thread-run').map(i => [i.t0, i.t1])).toEqual([[600, 700]]);
  });
});

