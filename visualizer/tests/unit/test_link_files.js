import { describe, it, expect } from 'vitest';
import { decodeFileLinks, encodeFileLinks } from '../../script/link_files.js';

describe('link of files', () => {
  it('names no trace: null', () => {
    expect(decodeFileLinks('')).toBe(null);
    expect(decodeFileLinks('#example=horner')).toBe(null);
    expect(decodeFileLinks('#source=/a.cpp')).toBe(null);
  });
  it('takes any number of traces and sources, in order', () => {
    const links = decodeFileLinks('#trace=/t/rank0.json&trace=/t/rank1.json&source=/s/main.cpp&source=/s/b.hpp&source=/s/c.hpp');
    expect(links.traces).toEqual([{ url: '/t/rank0.json', name: 'rank0.json' }, { url: '/t/rank1.json', name: 'rank1.json' }]);
    expect(links.sources.map(s => s.name)).toEqual(['main.cpp', 'b.hpp', 'c.hpp']);
  });
  it('names a source by what the trace calls it', () => {
    const links = decodeFileLinks('#trace=/t.json&source=dir/util.hpp|/src/util.hpp%3Fv%3D1');
    expect(links.sources).toEqual([{ url: '/src/util.hpp?v=1', name: 'dir/util.hpp' }]);
  });
  it('takes the name from the path of the URL, not its query', () => {
    expect(decodeFileLinks('#trace=/a/b%2520c.json%3Fx%3D1').traces[0].name).toBe('b c.json');
  });
  it('encodes what it decodes', () => {
    const state = { traces: ['/t/0.json', '/t/1.json'], sources: [{ name: 'a/b.cpp', url: '/s/a%2Fb.cpp' }, '/s/c.cpp'] };
    const links = decodeFileLinks(encodeFileLinks(state));
    expect(links.traces.map(t => t.url)).toEqual(['/t/0.json', '/t/1.json']);
    expect(links.sources).toEqual([{ name: 'a/b.cpp', url: '/s/a%2Fb.cpp' }, { name: 'c.cpp', url: '/s/c.cpp' }]);
  });
  it('has no hash without a trace', () => {
    expect(encodeFileLinks({ sources: ['/a.cpp'] })).toBe('');
    expect(encodeFileLinks()).toBe('');
  });
});
