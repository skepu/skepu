// test_trace_history.js — which loads make an entry in the browser's history.
import { describe, it, expect } from 'vitest';
import { START, sameEntry, isNewEntry } from '../../script/trace_history.js';

const example = (slug, backend = 'openmp') => ({ view: 'example', slug, backend });
const files = id => ({ view: 'files', id });

describe('an entry of the history', () => {
  it('is new for another trace than the one of the current entry', () => {
    expect(isNewEntry(START, example('horner'))).toBe(true);
    expect(isNewEntry(START, files('a'))).toBe(true);
    expect(isNewEntry(example('horner'), example('horner', 'opencl'))).toBe(true);
    expect(isNewEntry(example('horner'), files('a'))).toBe(true);
    expect(isNewEntry(files('a'), example('horner'))).toBe(true);
  });
  it('is not new for the trace that the entry is of', () => {
    expect(isNewEntry(example('horner'), example('horner'))).toBe(false);
    expect(sameEntry(files('a'), files('a'))).toBe(true);
    expect(sameEntry(null, null)).toBe(false);
  });
  it('is not new in a page that was just opened', () => {
    expect(isNewEntry(null, example('horner'))).toBe(false);
    expect(isNewEntry({ other: 1 }, files('a'))).toBe(false);
  });
  it('takes the place of that of another upload', () => {
    expect(isNewEntry(files('a'), files('b'))).toBe(false);
  });
});
