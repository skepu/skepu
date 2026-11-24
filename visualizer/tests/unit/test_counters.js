// test_counters.js — the counters of a call (SKEPU_TRACE_COUNTERS): the mean of the iterations of a repeated call, and the rows of the info pane.
import { describe, it, expect } from 'vitest';
import { meanCounters, counterMetrics } from '../../script/backend/node.js';
import { buildMinmax, COUNTER_MODES, TraceDataProvider, NORM_MISSING } from '../../script/TraceDataProvider.js';
import { counterRows } from '../../script/InfoView.js';

const call = (cpu, instructions, cycles) => ({ cpu_time_us: cpu, busy_threads: 4, instructions, cycles, ipc: instructions / cycles, minor_faults: 2, major_faults: 0 });

describe('meanCounters', () => {
  it('is the mean of each value, and the IPC of the sums', () => {
    const mean = meanCounters([call(1000, 300, 100), call(3000, 100, 100)]);
    expect(mean.cpu_time_us).toBe(2000);
    expect(mean.instructions).toBe(200);
    expect(mean.ipc).toBe(2);      // 400 instructions over 200 cycles, not the mean of 3 and 1
  });
  it('has no IPC without hardware counters', () => {
    const mean = meanCounters([{ cpu_time_us: 10, busy_threads: 1 }]);
    expect('ipc' in mean).toBe(false);
  });
});

describe('counterRows', () => {
  const source = { calls: 'host backends', cpu_time_us: 'clock_gettime', hardware: 'perf_event_open' };
  it('says nothing without counters', () => {
    expect(counterRows(null, 0, null)).toBe('');
  });
  it('has a row for each value that the trace has, with where it comes from as the tooltip', () => {
    const html = counterRows(meanCounters([call(18400, 280e6, 70e6)]), 1, source);
    expect(html).toContain('Host counters');
    expect(html).toContain('Busy threads');
    expect(html).toContain('IPC');
    expect(html).toContain('4.00');
    expect(html).toContain('title="perf_event_open"');
    expect(html).toContain('280.00 M');
  });
  it('leaves out the hardware rows if the trace has none, and says so', () => {
    const html = counterRows({ cpu_time_us: 100, busy_threads: 2 }, 1, { hardware: 'not available: perf_event_open failed (Permission denied)' });
    expect(html).not.toContain('Instructions');
    expect(html).toContain('not available');
  });
});

describe('counterMetrics and the colour and size modes', () => {
  it('has the ratios per 1000 instructions, and nothing without counters', () => {
    const m = counterMetrics([{ cpu_time_us: 100, busy_threads: 2, instructions: 2000, cycles: 1000, cache_misses: 20, branch_misses: 4 }]);
    expect(m.ctr_ipc).toBe(2);
    expect(m.ctr_cache_mpki).toBe(10);
    expect(m.ctr_branch_mpki).toBe(2);
    expect(Object.keys(counterMetrics([])).length).toBe(0);
  });
  it('has a range for each mode over the calls that have the counters', () => {
    const node = (ipc) => ({ data: { type: 'skeleton_call', duration: 10, ctr_ipc: ipc, ctr_cache_mpki: ipc * 2 } });
    const mm = buildMinmax([node(1), node(3), { data: { type: 'skeleton_call', duration: 10 } }], []);
    expect(mm['ctr-ipc'].min).toBe(1);
    expect(mm['ctr-ipc'].max).toBe(3);
    expect(mm['ctr-cache-mpki'].max).toBe(6);
    expect('ctr-cycles' in mm).toBe(false);
    expect(Object.keys(COUNTER_MODES).length).toBe(9);
  });
});

describe('a call without the measure', () => {
  const provider = () => new TraceDataProvider({ fetchGraph: () => Promise.reject(new Error('none')), settings: { 'node-color-call': 'ctr-ipc' } });
  const mm = { 'ctr-ipc': { min: 1, max: 3 } };
  it('is below the spectrum, and gray', () => {
    const p = provider();
    expect(p.normFromData('node-color-call', { ctr_ipc: 3 }, mm)).toBe(1);
    expect(p.normFromData('node-color-call', {}, mm)).toBe(NORM_MISSING);
    expect(p.spectrumColor(NORM_MISSING)).toBe(p.spectrumColor(-0.5));
    expect(p.spectrumColor(NORM_MISSING)).not.toBe(p.spectrumColor(0));
    expect(p.spectrumColorDark(NORM_MISSING)).not.toBe(p.spectrumColorDark(0));
  });
  it('has the colour of the spectrum when the data is all the same', () => {
    const p = provider();
    expect(p.normFromData('node-color-call', { ctr_ipc: 2 }, { 'ctr-ipc': { min: 2, max: 2 } })).toBe(0.5);
  });
});

describe('the core types of a hybrid CPU', () => {
  const hybrid = { cpu_time_us: 100, busy_threads: 4, instructions: 3e6, cycles: 1e6, ipc: 3, p_core_share: 0.7, ipc_p_core: 3.5, ipc_e_core: 2.2 };
  it('has the share on the P-cores as a measure to colour by', () => {
    expect(counterMetrics([hybrid]).ctr_p_share).toBe(0.7);
    expect('ctr_p_share' in counterMetrics([{ cpu_time_us: 1 }])).toBe(false);
  });
  it('shows the share and the IPC of each kind of core, and says when the counts are short', () => {
    const html = counterRows(hybrid, 1, {});
    expect(html).toContain('Time on P-cores');
    expect(html).toContain('70 %, the rest on E-cores');
    expect(html).toContain('P-cores 3.50, E-cores 2.20');
    expect(html).not.toContain('Counter coverage');
    expect(counterRows({ ...hybrid, coverage: 0.8 }, 1, {})).toContain('Counter coverage');
  });
});
