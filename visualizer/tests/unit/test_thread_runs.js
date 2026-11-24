// test_thread_runs.js — the runs of the threads of a trace, in the forms that the tracer writes (a `thread_runs` event for each flush, and the older `thread_run`).
import { describe, it, expect } from 'vitest';
import { threadRunsOf } from '../../script/backend/trace.js';

describe('threadRunsOf', () => {
  it('has the runs of a thread_runs event: starts by the differences, ends by the durations', () => {
    const runs = threadRunsOf([{ type: 'thread_runs', start: 1000, thread: [3, 5, 3], after: [0, 40, 200], duration: [860, 300, 540], cpu: [12, 4, 13] }]);
    expect(runs).toEqual([[3, 1000, 1860, 12], [5, 1040, 1340, 4], [3, 1240, 1780, 13]]);
  });
  it('has the runs of several flushes, and of the older event for each run', () => {
    const runs = threadRunsOf([
      { type: 'thread_run', thread: 0, start: 10, end: 20, cpu: 1 },
      { type: 'skeleton_call', start: 0, end: 5 },
      { type: 'thread_runs', start: 100, thread: [1], after: [0], duration: [50], cpu: [2] },
      { type: 'thread_runs', start: 300, thread: [1, 1], after: [0, 100], duration: [10, 10], cpu: [2, 3] },
    ]);
    expect(runs.length).toBe(4);
    expect(runs[0]).toEqual([0, 10, 20, 1]);
    expect(runs[3]).toEqual([1, 400, 410, 3]);
  });
  it('has none for a trace without them, or with an event that is not what it says', () => {
    expect(threadRunsOf([{ type: 'skeleton_call' }, { type: 'thread_runs' }]).length).toBe(0);
  });
});
