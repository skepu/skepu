// categories.js — the categories of Color by pattern: the skeleton patterns and the other kinds of node, of a graph node or a trace event. No DOM.
'use strict';
import { isInitialization } from './initialization.js';

export const PATTERN_ORDER = ['Map', 'MapReduce', 'Reduce', 'Scan', 'MapOverlap', 'MapPool', 'MapPairs', 'MapPairsReduce'];

/** The categories of the nodes that are not skeleton calls, in legend order. */
export const OTHER_CATEGORIES = ['External', 'Initialization', 'Snapshot', 'Transfer', 'Communication'];

/** All categories: the patterns first, then the other kinds. */
export const CATEGORY_ORDER = PATTERN_ORDER.concat(OTHER_CATEGORIES);

/** The skeleton of a pattern name: 'MapOverlap 2D' -> 'MapOverlap', 'Reduce 1D-Full' -> 'Reduce'. */
export function basePattern(pattern) { return (pattern || '').split(' ')[0]; }

/** The category of a node or event: its pattern, one of OTHER_CATEGORIES, or '' for any other. */
export function callCategory(d) {
  if (d.type === 'skeleton_call') return basePattern(d.pattern);
  if (d.type === 'external' || d.type === 'copy') return isInitialization(d) ? 'Initialization' : 'External';
  if (d.type === 'snapshot') return 'Snapshot';
  if (d.type === 'transfer') return 'Transfer';
  if (d.type === 'communication') return 'Communication';
  return '';
}

/** The categories that the items have, in CATEGORY_ORDER. */
export function presentCategories(items) {
  const seen = new Set(items.map(callCategory));
  return CATEGORY_ORDER.filter(c => seen.has(c));
}
