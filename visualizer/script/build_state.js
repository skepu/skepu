// build_state.js — what a simulation that builds the views has reached at a step (simulation.js: 'simframe'), for each view that shows or hides its items
// by it. Pure: no DOM.
'use strict';

const stepsCache = new WeakMap();   // entries -> node id -> { first, at: iteration -> entry index }

function stepsOf(entries) {
  let steps = stepsCache.get(entries);
  if (steps) return steps;
  steps = new Map();
  entries.forEach((e, i) => {
    if (!steps.has(e.id)) steps.set(e.id, { first: i, at: new Map() });
    steps.get(e.id).at.set(e.iterIdx, i);
  });
  stepsCache.set(entries, steps);
  return steps;
}

/** The place in the trace of the iteration `iter` of node data `d` (of a node as a whole: the first). */
export const orderOf = (d, iter = 0) => d.total_orders?.[iter] ?? d.total_order;

/** Gives the timeline nodes the places in the trace of all their iterations, which the badge nodes of a fetch have. */
export function placeItems(timelineNodes, badgeNodes) {
  const places = new Map(badgeNodes.map(b => [b.data.id, b.data]));
  for (const { data } of timelineNodes) {
    const place = places.get(data.id);
    if (!place) continue;
    if (place.total_orders) data.total_orders = place.total_orders;
    if (data.total_order == null) data.total_order = place.total_order;
  }
}

/**
 * `entries`: the steps, { id, iterIdx, order }; `index`: the one reached, -1 for none. A node with steps is there from them. One without (its kind is not
 * in the graph, or it is in a collapsed region) is there once the playback is past its place in the trace; without a place it is always there.
 */
export function reachedAt(entries, index) {
  const steps = stepsOf(entries);
  const upTo = index >= 0 ? entries[index].order : -Infinity;
  const past = order => order == null || order <= upTo;
  return {
    /** The index of the first step of a node, or undefined. */
    firstStep: id => steps.get(id)?.first,
    node(id, order) { const s = steps.get(id); return s ? s.first <= index : past(order); },
    iteration(id, iter, order) { const at = steps.get(id)?.at.get(iter); return at !== undefined ? at <= index : past(order); },
    /** Whether the iteration has a step of its own that is reached. */
    stepped(id, iter) { const at = steps.get(id)?.at.get(iter); return at !== undefined && at <= index; },
  };
}

/**
 * The `idx` of the items of a timeline model (timeline/model.js) that are shown. A region is there with the first item inside it. A run of a thread and a
 * coherency state are no events of the graph: they are there once they have started before the end of an event that is shown.
 */
export function timelineShown(items, reached) {
  const shown = new Set(), starts = [];
  let end = -Infinity;
  const regions = [], runs = [];
  for (const it of items) {
    if (it.style === 'region') regions.push(it);
    else if (it.thread != null || it.style === 'coherency') runs.push(it);
    else if (reached.iteration(it.id, it.iter, orderOf(it.src.d, it.iter))) {
      shown.add(it.idx);
      starts.push(it.t0);
      end = Math.max(end, it.t1);
    }
  }
  starts.sort((a, b) => a - b);
  const startsIn = (from, to) => {
    let lo = 0, hi = starts.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (starts[mid] < from) lo = mid + 1; else hi = mid; }
    return lo < starts.length && starts[lo] <= to;
  };
  for (const it of regions) if (reached.stepped(it.id, it.iter) || startsIn(it.t0, it.t1)) shown.add(it.idx);
  for (const it of runs) if (it.t0 < end) shown.add(it.idx);
  return shown;
}
