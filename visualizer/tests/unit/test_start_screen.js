// test_start_screen.js — what the start screen of the beta page makes of the files that it is given.
import { describe, it, expect } from 'vitest';
import { sortFiles, collect, ready, fit } from '../../script/start_screen.js';

const files = (...names) => names.map(name => ({ name }));
const names = list => list.map(f => f.name);

describe('a start screen that is too small', () => {
  // the parts that are left out where the screen has room once `needed` of them are
  const leftOut = (needed, before = []) => {
    const out = new Set(before);
    fit((name, on) => (on ? out.add(name) : out.delete(name)), () => out.size >= needed);
    return [...out];
  };

  it('leaves out the logo first, then the examples', () => {
    expect(leftOut(0)).toEqual([]);
    expect(leftOut(1)).toEqual(['no-logo']);
    expect(leftOut(2)).toEqual(['no-logo', 'no-examples']);
    expect(leftOut(3)).toEqual(['no-logo', 'no-examples']);
  });
  it('brings them back when there is room again', () => {
    expect(leftOut(0, ['no-logo', 'no-examples'])).toEqual([]);
  });
});

describe('files given to the start screen', () => {
  const none = { traces: [], cpp: [], zip: null };
  it('are told apart by their names', () => {
    const sorted = sortFiles(files('a.CPP', 'b.hpp', 'c.py', 't.json', 'u.skevu', 's.zip', 'notes.txt'));
    expect(names(sorted.cpp)).toEqual(['a.CPP', 'b.hpp', 'c.py']);
    expect(names(sorted.traces)).toEqual(['t.json', 'u.skevu']);
    expect(sorted.zip.name).toBe('s.zip');
    expect(names(sorted.other)).toEqual(['notes.txt']);
  });
  it('wait: a later source replaces the one of its name, a later archive the one before', () => {
    const first = collect(none, sortFiles([{ name: 'a.cpp', v: 1 }, { name: 'old.zip' }]));
    const then = collect(first, sortFiles([{ name: 'a.cpp', v: 2 }, { name: 'b.cpp' }, { name: 'new.zip' }]));
    expect(then.cpp.map(f => [f.name, f.v])).toEqual([['a.cpp', 2], ['b.cpp', undefined]]);
    expect(then.zip.name).toBe('new.zip');
    expect(collect(then, sortFiles([])).zip.name).toBe('new.zip');
  });
  it('keep a trace until other traces replace it', () => {
    const first = collect(none, sortFiles(files('a.json')));
    expect(names(collect(first, sortFiles(files('a.cpp'))).traces)).toEqual(['a.json']);
    expect(names(collect(first, sortFiles(files('b.json', 'c.json'))).traces)).toEqual(['b.json', 'c.json']);
  });

  // gives batches of names in turn, each with how it was given, and says after which they are loaded
  const loads = (...batches) => {
    let waiting = none;
    return batches.map(([given, byTraceButton = false]) => {
      const added = sortFiles(files(...given));
      waiting = collect(waiting, added);
      return ready(waiting, added, byTraceButton);
    });
  };
  it('are loaded as soon as a dropped trace is among them', () => {
    expect(loads([['a.cpp', 's.zip']], [['t.json']])).toEqual([false, true]);
    expect(loads([['t.json']])).toEqual([true]);
  });
  it('hold a trace of the traces button until there are sources', () => {
    expect(loads([['t.json'], true], [['s.zip']], [['a.cpp']])).toEqual([false, false, true]);
    expect(loads([['a.cpp']], [['t.json'], true])).toEqual([false, true]);
  });
});
