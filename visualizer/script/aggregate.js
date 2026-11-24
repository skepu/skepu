// aggregate.js — the values of a node that stands for several iterations (Aggregate): `duration` and `elements` are the first iteration's, `durations` has all. No DOM.
'use strict';

/** The time of a node over its iterations. */
export const totalTime = d => d.durations && d.durations.length ? d.durations.reduce((s, x) => s + x, 0) : (d.duration > 0 ? d.duration : (d.end - d.start) || 0);

/** The time of a region over its iterations: the intervals that it ran, not the span from the first start to the last end. */
export const regionTime = d => d.region_intervals && d.region_intervals.length ? d.region_intervals.reduce((s, [a, b]) => s + (b - a), 0) : d.region_end - d.region_start;

// What adds up over the iterations: the time, the work (elements), what the host spent. Rates (time per element, IPC, MPKI, busy threads, performance-core share) are the mean.
const SUMMED = ['elements', 'ctr-cpu-time', 'ctr-instructions', 'ctr-cycles', 'ctr-cache-misses'];

/**
 * The value of the colour or size mode `mode` for `d` over its iterations; `value` is one iteration's. A non-number is kept.
 * @param {string} mode
 * @param {object} d  node data
 * @param {number|null|undefined} value
 */
export function aggregateValue(mode, d, value) {
    if (typeof value !== 'number') return value;
    const n = d.iteration_count || 1;
    if (mode === 'duration-total') return totalTime(d);
    if (mode === 'duration-per-element') return totalTime(d) / (n * ((d.elements || [1]).reduce((p, x) => p * x, 1) || 1));
    return SUMMED.includes(mode) ? value * n : value;
}
