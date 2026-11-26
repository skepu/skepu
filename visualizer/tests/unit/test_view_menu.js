import { readFileSync } from 'node:fs';
import { describe, it, expect } from 'vitest';

globalThis.window = globalThis;
const { VIEWS, inRects } = await import('../../script/view_menu.js');

const page = readFileSync(new URL('../../index-beta.html', import.meta.url), 'utf8');

describe('the menu of a view', () => {
  it('names elements and View menu items of the page', () => {
    for (const view of VIEWS) {
      for (const id of view.entry) expect(page).toContain(`id="${id}"`);
      for (const selector of view.within.split(', ')) expect(page).toContain(`id="${selector.slice(1)}"`);
    }
  });

  it('knows a point on a rectangle', () => {
    const rects = [{ left: 10, right: 20, top: 10, bottom: 20 }];
    expect(inRects(15, 15, rects)).toBe(true);
    expect(inRects(25, 15, rects)).toBe(false);
  });
});
