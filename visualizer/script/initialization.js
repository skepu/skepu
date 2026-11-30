// initialization.js — the events that the Trace menu can leave out: the backend start-up events ("OpenCL initialization"), the kernel builds and, on
// index-beta.html, the temporaries of SkePU. No DOM.
'use strict';

import { isTemporary } from './backend/memory.js';

/** An event of the start of a backend: "OpenCL initialization", "CUDA initialization" and the measurement of the bandwidth that CUDA makes after it. */
export const isInitialization = d => d.type === 'external' && /(initiali[sz]ation|bandwidth measurement)$/i.test(d.label ?? '');

// An evicted event keeps its position (trace line ranges and node trace indices are positions) as an event of a type that nothing reads.
const EVICTED = Object.freeze({ type: 'evicted' });

/** The events without those that `drop` selects; the same array if there are none. */
export function evictEvents(events, drop) {
  return events.some(drop) ? events.map(e => drop(e) ? EVICTED : e) : events;
}

export const evictInitialization = events => evictEvents(events, isInitialization);
export const isKernelCompile = d => d.type === 'kernel_compile';

const DATA_EVENTS = new Set(['allocation', 'deallocation', 'transfer', 'copy', 'device_allocation', 'device_deallocation', 'device_state']);

/** An event of a temporary of SkePU (its memory, its transfers and their states), or a wait of the host within a skeleton. */
export const isInternalData = d => (DATA_EVENTS.has(d.type) && isTemporary(d.label)) || (d.type === 'synchronization' && d.internal === true);
