// test_guide_links.js — the links to the user guide (script/guide_links.js, view_menu.js): every one is to a section that the guide has.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';

globalThis.window = globalThis;
const { nodeLinks, nodeGuideItems, setGuideOpener, guidePage } = await import('../../script/guide_links.js');

const guide = name => readFileSync(new URL('../../../user-guide/' + name, import.meta.url), 'utf8');
/** A page's source with what it includes. */
const source = page => { const text = guide(`src/${page}.qmd`); return text + [...text.matchAll(/\{\{< include (\S+) >\}\}/g)].map(m => guide('src/' + m[1])).join(''); };
const exists = link => {
  const [, page, anchor] = /^src\/([a-z]+)\.html#([a-z0-9-]+)$/.exec(link);
  return source(page).includes(`{#${anchor}}`);
};

const PATTERNS = ['Map', 'MapReduce', 'Reduce', 'Reduce 1D-Full', 'Reduce 2D', 'Scan', 'MapOverlap', 'MapOverlap 1D', 'MapOverlap 2D', 'MapOverlap 3D', 'MapOverlap 4D',
  'MapOverlap RowWise', 'MapOverlap ColWise', 'MapPool 2D', 'MapPool 3D', 'MapPool 4D', 'MapPool 1D', 'MapPairs', 'MapPairsReduce', 'Unknown', undefined];
const TYPES = ['external', 'transfer', 'region', 'tree-region', 'fusion', 'snapshot', 'allocation', 'deallocation', 'container_update', 'communication', 'compile', 'sync', 'forward'];

describe('the links of the nodes', () => {
  it('are to sections of the guide', () => {
    const nodes = [...PATTERNS.map(pattern => ({ type: 'skeleton_call', pattern })), ...TYPES.map(type => ({ type })), { type: 'scalar', label: 'scalar' }, { type: 'scalar', label: 'v[0]' }];
    for (const d of nodes) {
      const links = nodeLinks(d);
      expect(links.length, JSON.stringify(d)).toBeGreaterThan(0);
      for (const link of links) expect(exists(link.page), `${link.label}: ${link.page}`).toBe(true);
    }
  });
  it('are the skeleton and the reference of its form for a call', () => {
    expect(nodeLinks({ type: 'skeleton_call', pattern: 'MapOverlap 2D' }).map(l => l.label)).toEqual(['Guide: MapOverlap', 'API: MapOverlap 2D']);
    expect(nodeLinks({ type: 'skeleton_call', pattern: 'MapOverlap RowWise' })[1].label).toBe('API: MapOverlap 1D');
    expect(nodeLinks({ type: 'skeleton_call', pattern: 'Reduce 1D-Full' })[1].label).toBe('API: Reduce');
    expect(nodeLinks({ type: 'skeleton_call', pattern: 'MapPool 1D' }).map(l => l.label)).toEqual(['Guide: MapPool', 'API: MapPool 1D']);
    expect(nodeLinks({ type: 'skeleton_call', pattern: 'MapPool' }).map(l => l.label)).toEqual(['Guide: MapPool']);
  });
  it('are none for what is no node', () => {
    expect(nodeLinks(undefined)).toEqual([]);
    expect(nodeLinks({ type: 'float' })).toEqual([]);   // a container of the memory diagram
  });
  it('make no menu items where no guide is shown', () => {
    expect(nodeGuideItems({ type: 'external' })).toEqual([]);
    const opened = [];
    setGuideOpener(page => opened.push(page));
    globalThis.document = { createElement: () => ({}) };
    nodeGuideItems({ type: 'external' })[1].onClick();
    expect(opened).toEqual([guidePage('architecture', 'sec-external')]);
    setGuideOpener(null);
    delete globalThis.document;
  });
});

describe('the Help items of the views', () => {
  it('are to sections of the guide', () => {
    const text = readFileSync(new URL('../../script/view_menu.js', import.meta.url), 'utf8');
    const anchors = [...text.matchAll(/'(sec-[a-z-]+)'/g)].map(m => m[1]);
    expect(anchors.length).toBeGreaterThan(8);
    for (const a of anchors) expect(exists(guidePage('skevu', a)), a).toBe(true);
  });
});
