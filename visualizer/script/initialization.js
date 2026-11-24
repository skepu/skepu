// initialization.js — the backend start-up events ("OpenCL initialization"), which Trace > Include Initialization Events can leave out. No DOM.
'use strict';

/** An event of the start of a backend. */
export const isInitialization = d => d.type === 'external' && /initiali[sz]ation$/i.test(d.label ?? '');

// An evicted event keeps its position (trace line ranges and node trace indices are positions) as an event of a type that nothing reads.
const EVICTED = Object.freeze({ type: 'evicted' });

/** The events without those that `drop` selects; the same array if there are none. */
export function evictEvents(events, drop) {
  return events.some(drop) ? events.map(e => drop(e) ? EVICTED : e) : events;
}

export const evictInitialization = events => evictEvents(events, isInitialization);
export const isKernelCompile = d => d.type === 'kernel_compile';
